# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
import gc
import os
import sys
import weakref

import numpy as np
from numpy.testing import assert_allclose
import pytest

import jax
from jax import device_get, jit, lax, pmap, random, vmap
import jax.numpy as jnp
from jax.scipy.special import logit

import numpyro
import numpyro.distributions as dist
from numpyro.distributions.transforms import AffineTransform
from numpyro.infer import AIES, ESS, HMC, MCMC, NUTS, SA, BarkerMH, init_to_value
from numpyro.infer.hmc import hmc
from numpyro.infer.hmc_util import euclidean_kinetic_energy
from numpyro.infer.reparam import TransformReparam
from numpyro.infer.sa import _get_proposal_loc_and_scale, _numpy_delete
from numpyro.infer.util import init_params_from_values, initialize_model
from numpyro.util import fori_collect, is_prng_key


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS, SA, BarkerMH, AIES, ESS])
@pytest.mark.parametrize("dense_mass", [False, True])
def test_unnormalized_normal_x64(kernel_cls, dense_mass):
    true_mean, true_std = 1.0, 0.5
    num_warmup, num_samples = (100000, 100000) if kernel_cls is SA else (1000, 8000)

    def potential_fn(z):
        return 0.5 * jnp.sum(((z - true_mean) / true_std) ** 2)

    if kernel_cls in [AIES, ESS]:
        num_chains = 10
        kernel = kernel_cls(potential_fn=potential_fn)

        init_params = random.normal(random.key(1), (num_chains,))
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            progress_bar=False,
            num_chains=num_chains,
            chain_method="vectorized",
        )
    elif kernel_cls in [SA, BarkerMH]:
        kernel = kernel_cls(potential_fn=potential_fn, dense_mass=dense_mass)
        init_params = jnp.array(0.0)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    else:
        kernel = kernel_cls(
            potential_fn=potential_fn, trajectory_length=8, dense_mass=dense_mass
        )
        init_params = jnp.array(0.0)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )

    mcmc.run(random.key(0), init_params=init_params)
    mcmc.print_summary()
    hmc_states = mcmc.get_samples()
    assert_allclose(jnp.mean(hmc_states), true_mean, rtol=0.07)
    assert_allclose(jnp.std(hmc_states), true_std, rtol=0.07)

    if "JAX_ENABLE_X64" in os.environ:
        assert hmc_states.dtype == jnp.float64


@pytest.mark.parametrize("regularize", [True, False])
def test_correlated_mvn(regularize):
    # This requires dense mass matrix estimation.
    D = 5

    num_warmup, num_samples = 5000, 8000

    true_mean = 0.0
    a = jnp.tril(
        0.5 * jnp.fliplr(jnp.eye(D))
        + 0.1 * jnp.exp(random.normal(random.key(0), shape=(D, D)))
    )
    true_cov = jnp.dot(a, a.T)
    true_prec = jnp.linalg.inv(true_cov)

    def potential_fn(z):
        return 0.5 * jnp.dot(z.T, jnp.dot(true_prec, z))

    init_params = jnp.zeros(D)
    kernel = NUTS(
        potential_fn=potential_fn, dense_mass=True, regularize_mass_matrix=regularize
    )
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.run(random.key(0), init_params=init_params)
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples), true_mean, atol=0.02)
    assert np.sum(np.abs(np.cov(samples.T) - true_cov)) / D**2 < 0.02


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS, SA, BarkerMH, AIES, ESS])
def test_logistic_regression_x64(kernel_cls):
    if kernel_cls in [AIES, ESS] and "CI" in os.environ:
        pytest.skip("reduce time for CI.")

    N, dim = 3000, 3

    key1, key2, key3 = random.split(random.key(0), 3)

    data = random.normal(key1, (N, dim))
    true_coefs = jnp.arange(1.0, dim + 1.0)
    logits = jnp.sum(true_coefs * data, axis=-1)
    labels = dist.Bernoulli(logits=logits).sample(key2)

    def model(labels):
        coefs = numpyro.sample("coefs", dist.Normal(jnp.zeros(dim), jnp.ones(dim)))
        logits = numpyro.deterministic("logits", jnp.sum(coefs * data, axis=-1))
        return numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=labels)

    if kernel_cls in [AIES, ESS]:
        if kernel_cls is AIES:
            num_chains = 16
        else:
            num_chains = 10
        samples_each_chain = 8000
        num_warmup, num_samples = (10_000, samples_each_chain * num_chains)
        kernel = kernel_cls(model)

        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=samples_each_chain,
            progress_bar=False,
            num_chains=num_chains,
            chain_method="vectorized",
        )
    elif kernel_cls is SA:
        num_warmup, num_samples = (100000, 100000)
        kernel = SA(model=model, adapt_state_size=9)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    elif kernel_cls is BarkerMH:
        num_warmup, num_samples = (2000, 12000)
        kernel = BarkerMH(model=model)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    else:
        num_warmup, num_samples = (1000, 8000)
        kernel = kernel_cls(
            model=model, trajectory_length=8, find_heuristic_step_size=True
        )
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )

    mcmc.run(key3, labels)
    mcmc.print_summary()
    samples = mcmc.get_samples()
    assert samples["logits"].shape == (num_samples, N)
    assert_allclose(jnp.mean(samples["coefs"], 0), true_coefs, atol=0.4)

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["coefs"].dtype == jnp.float64


@pytest.mark.parametrize("forward_mode_differentiation", [True, False])
def test_uniform_normal(forward_mode_differentiation):
    true_coef = 0.9
    num_warmup, num_samples = 1000, 1000

    def model(data):
        alpha = numpyro.sample("alpha", dist.Uniform(0, 1))
        with numpyro.handlers.reparam(config={"loc": TransformReparam()}):
            loc = numpyro.sample(
                "loc",
                dist.TransformedDistribution(
                    dist.Uniform(0, 1), AffineTransform(0, alpha)
                ),
            )
        numpyro.sample("obs", dist.Normal(loc, 0.1), obs=data)

    data = true_coef + random.normal(random.key(0), (1000,))
    kernel = NUTS(
        model=model, forward_mode_differentiation=forward_mode_differentiation
    )
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.warmup(random.key(2), data, collect_warmup=True)
    assert mcmc.post_warmup_state is not None
    warmup_samples = mcmc.get_samples()
    mcmc.run(random.key(3), data)
    samples = mcmc.get_samples()
    assert len(warmup_samples["loc"]) == num_warmup
    assert len(samples["loc"]) == num_samples
    assert_allclose(jnp.mean(samples["loc"], 0), true_coef, atol=0.05)

    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(3), data)
    samples = mcmc.get_samples()
    assert len(samples["loc"]) == num_samples
    assert_allclose(jnp.mean(samples["loc"], 0), true_coef, atol=0.05)


@pytest.mark.parametrize("max_tree_depth", [10, (5, 10)])
def test_improper_normal(max_tree_depth):
    true_coef = 0.9

    def model(data):
        alpha = numpyro.sample("alpha", dist.Uniform(0, 1))
        with numpyro.handlers.reparam(config={"loc": TransformReparam()}):
            loc = numpyro.sample(
                "loc",
                dist.TransformedDistribution(
                    dist.Uniform(0, 1).mask(False), AffineTransform(0, alpha)
                ),
            )
        numpyro.sample("obs", dist.Normal(loc, 0.1), obs=data)

    data = true_coef + random.normal(random.key(0), (1000,))
    kernel = NUTS(model=model, max_tree_depth=max_tree_depth)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000)
    mcmc.run(random.key(0), data)
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples["loc"], 0), true_coef, atol=0.007)


def test_kinetic_fn_must_be_euclidean():
    # the momentum is drawn from N(0, M), which is exp(-K) only for the euclidean K
    with pytest.raises(ValueError, match="euclidean kinetic energy"):
        NUTS(potential_fn=lambda z: z, kinetic_fn=lambda m_inv, r: r)
    NUTS(potential_fn=lambda z: z, kinetic_fn=euclidean_kinetic_energy)


@pytest.mark.parametrize(
    "kernel_cls,chain_method,num_chains",
    [
        (AIES, "vectorized", 8),
        (ESS, "vectorized", 8),
        (BarkerMH, "sequential", 8),
        (BarkerMH, "parallel", 2),
        (BarkerMH, "sequential", 1),
    ],
)
@pytest.mark.parametrize("jit_model_args", [False, True])
@pytest.mark.parametrize("argument_kind", ["positional", "keyword", "array"])
def test_sampler_changed_model_args(
    kernel_cls, chain_method, num_chains, jit_model_args, argument_kind
):
    if chain_method == "parallel" and jax.local_device_count() < num_chains:
        pytest.skip("parallel chains require multiple devices")

    def model(mean):
        numpyro.sample("x", dist.Normal(mean, 1))

    mcmc = MCMC(
        kernel_cls(model),
        num_warmup=300,
        num_samples=300,
        num_chains=num_chains,
        chain_method=chain_method,
        jit_model_args=jit_model_args,
        progress_bar=False,
    )
    for mean in [0.0, -10, 10.0]:
        value = jnp.array([mean]) if argument_kind == "array" else mean
        if argument_kind == "keyword":
            mcmc.run(random.key(0), mean=value)
        else:
            mcmc.run(random.key(0), value)
        assert_allclose(jnp.mean(mcmc.get_samples()["x"]), mean, atol=1)


def test_barker_changed_args_jit_oracle():
    def model(mean):
        numpyro.sample("x", dist.Normal(mean, 1))

    kernel = BarkerMH(model, adapt_step_size=False, adapt_mass_matrix=False)
    state = kernel.init(random.key(0), 0, {"x": jnp.array(0.0)}, (0.0,), {})
    reference = BarkerMH(model, adapt_step_size=False, adapt_mass_matrix=False)
    reference.init(random.key(0), 0, {"x": jnp.array(0.0)}, (10.0,), {})
    step = jit(lambda state, mean: kernel.sample(state, (mean,), {}))
    with jax.check_tracer_leaks():
        first = step(state, 0.0)
        actual = step(state, 10.0)
        expected = reference.sample(state, (10.0,), {})
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        if hasattr(left, "dtype") and jax.dtypes.issubdtype(
            left.dtype, jax.dtypes.prng_key
        ):
            left, right = random.key_data(left), random.key_data(right)
        assert_allclose(left, right, rtol=1e-5, atol=1e-6)
    # This fixed proposal is accepted under the shifted target, distinguishing
    # a correctly reused compiled step from one still targeting zero.
    assert not jnp.allclose(first.z["x"], expected.z["x"])


def test_barker_current_potential():
    def model(mean=0.0):
        numpyro.sample("x", dist.Normal(mean, 1))

    kernel = BarkerMH(model)
    kernel.init(random.key(0), 0, {"x": jnp.array(2.0)}, (), {})
    zero = kernel._get_potential_fn(None, None)
    shifted = kernel._get_potential_fn((), {"mean": 10.0})
    point = {"x": jnp.array(2.0)}
    assert_allclose(shifted(point) - zero(point), 30.0)
    assert_allclose(jax.grad(shifted)(point)["x"], -8.0)


def test_barker_nan_proposal_is_rejected():
    # The potential is finite at the init point and NaN everywhere else, so the
    # acceptance probability of any proposal is NaN. It must count as a
    # rejection; otherwise the NaN reaches the step size adaptation.
    kernel = BarkerMH(potential_fn=lambda z: jnp.where(z == 0.0, 0.0, jnp.nan))
    state = kernel.init(random.key(0), 10, jnp.array(0.0), None, None)
    state = kernel.sample(state, (), {})
    assert state.accept_prob == 0.0
    assert state.z == 0.0
    assert jnp.isfinite(state.adapt_state.step_size)


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS, SA, BarkerMH, AIES, ESS])
def test_beta_bernoulli_x64(kernel_cls):
    if kernel_cls is SA and "CI" in os.environ and "JAX_ENABLE_X64" in os.environ:
        pytest.skip("The test is flaky on CI x64.")
    if kernel_cls is ESS and "CI" in os.environ:
        pytest.skip("reduce time for CI.")
    num_warmup, num_samples = (100000, 100000) if kernel_cls is SA else (500, 20000)

    def model(data):
        alpha = jnp.array([1.1, 1.1])
        beta = jnp.array([1.1, 1.1])
        p_latent = numpyro.sample("p_latent", dist.Beta(alpha, beta))
        numpyro.sample("obs", dist.Bernoulli(p_latent), obs=data)
        return p_latent

    true_probs = jnp.array([0.9, 0.1])
    data = dist.Bernoulli(true_probs).sample(random.key(1), (1000,))

    if kernel_cls in [AIES, ESS]:
        num_chains = 10
        kernel = kernel_cls(model=model)
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            progress_bar=False,
            num_chains=num_chains,
            chain_method="vectorized",
        )
    elif kernel_cls is SA:
        kernel = SA(model=model)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    elif kernel_cls is BarkerMH:
        kernel = BarkerMH(model=model)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    else:
        kernel = kernel_cls(model=model, trajectory_length=0.1)
        mcmc = MCMC(
            kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
        )
    mcmc.run(random.key(2), data)
    mcmc.print_summary()
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples["p_latent"], 0), true_probs, atol=0.05)

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["p_latent"].dtype == jnp.float64


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS, BarkerMH])
@pytest.mark.parametrize("dense_mass", [False, True])
def test_dirichlet_categorical_x64(kernel_cls, dense_mass):
    num_warmup, num_samples = 100, 20000

    def model(data):
        concentration = jnp.array([1.0, 1.0, 1.0])
        p_latent = numpyro.sample("p_latent", dist.Dirichlet(concentration))
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)
        return p_latent

    true_probs = jnp.array([0.1, 0.6, 0.3])
    data = dist.Categorical(true_probs).sample(random.key(1), (2000,))
    if kernel_cls is BarkerMH:
        kernel = BarkerMH(model=model, dense_mass=dense_mass)
    else:
        kernel = kernel_cls(model, trajectory_length=1.0, dense_mass=dense_mass)
    mcmc = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
    )
    mcmc.run(random.key(2), data)
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples["p_latent"], 0), true_probs, atol=0.02)

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["p_latent"].dtype == jnp.float64


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS, BarkerMH])
@pytest.mark.parametrize("rho", [-0.7, 0.8])
def test_dense_mass(kernel_cls, rho):
    num_warmup, num_samples = 20000, 10000

    true_cov = jnp.array([[10.0, rho], [rho, 0.1]])

    def model():
        numpyro.sample(
            "x", dist.MultivariateNormal(jnp.zeros(2), covariance_matrix=true_cov)
        )

    if kernel_cls is HMC or kernel_cls is NUTS:
        kernel = kernel_cls(model, trajectory_length=2.0, dense_mass=True)
    elif kernel_cls is BarkerMH:
        kernel = BarkerMH(model, dense_mass=True)

    mcmc = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
    )
    mcmc.run(random.key(0))

    mass_matrix_sqrt = mcmc.last_state.adapt_state.mass_matrix_sqrt
    if kernel_cls is HMC or kernel_cls is NUTS:
        mass_matrix_sqrt = mass_matrix_sqrt[("x",)]
    mass_matrix = jnp.matmul(mass_matrix_sqrt, jnp.transpose(mass_matrix_sqrt))
    estimated_cov = jnp.linalg.inv(mass_matrix)
    assert_allclose(estimated_cov, true_cov, rtol=0.10)

    samples = mcmc.get_samples()["x"]
    assert_allclose(jnp.mean(samples[:, 0]), jnp.array(0.0), atol=0.50)
    assert_allclose(jnp.mean(samples[:, 1]), jnp.array(0.0), atol=0.05)
    assert_allclose(jnp.mean(samples[:, 0] * samples[:, 1]), jnp.array(rho), atol=0.20)
    assert_allclose(jnp.var(samples, axis=0), jnp.array([10.0, 0.1]), rtol=0.20)


def test_change_point_x64():
    # Ref: https://forum.pyro.ai/t/i-dont-understand-why-nuts-code-is-not-working-bayesian-hackers-mail/696
    if sys.version_info.minor == 9:
        pytest.skip("Skip test on Python 3.9")
    num_warmup, num_samples = 1000, 3000

    def model(data):
        alpha = 1 / jnp.mean(data.astype(np.float32))
        lambda1 = numpyro.sample("lambda1", dist.Exponential(alpha))
        lambda2 = numpyro.sample("lambda2", dist.Exponential(alpha))
        tau = numpyro.sample("tau", dist.Uniform(0, 1))
        lambda12 = jnp.where(jnp.arange(len(data)) < tau * len(data), lambda1, lambda2)
        numpyro.sample("obs", dist.Poisson(lambda12), obs=data)

    # fmt: off
    count_data = jnp.array([
        13, 24, 8, 24, 7, 35, 14, 11, 15, 11, 22, 22, 11, 57, 11, 19, 29, 6, 19, 12, 22,
        12, 18, 72, 32, 9, 7, 13, 19, 23, 27, 20, 6, 17, 13, 10, 14, 6, 16, 15, 7, 2,
        15, 15, 19, 70, 49, 7, 53, 22, 21, 31, 19, 11, 1, 20, 12, 35, 17, 23, 17, 4, 2,
        31, 30, 13, 27, 0, 39, 37, 5, 14, 13, 22])
    # fmt: on

    kernel = NUTS(
        model=model, init_strategy=init_to_value(values={"lambda1": 1, "lambda2": 72})
    )
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.run(random.key(4), count_data)
    samples = mcmc.get_samples()
    tau_posterior = (samples["tau"] * len(count_data)).astype(jnp.int32)
    tau_values, counts = np.unique(tau_posterior, return_counts=True)
    mode_ind = jnp.argmax(counts)
    mode = tau_values[mode_ind]
    assert mode == 44

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["lambda1"].dtype == jnp.float64
        assert samples["lambda2"].dtype == jnp.float64
        assert samples["tau"].dtype == jnp.float64


@pytest.mark.parametrize("with_logits", ["True", "False"])
def test_binomial_stable_x64(with_logits):
    if "CI" in os.environ and "JAX_ENABLE_X64" in os.environ:
        pytest.skip("The test is flaky on CI x64.")
    # Ref: https://github.com/pyro-ppl/pyro/issues/1706
    num_warmup, num_samples = 200, 200

    def model(data):
        p = numpyro.sample("p", dist.Beta(1.0, 1.0))
        if with_logits:
            logits = logit(p)
            numpyro.sample(
                "obs", dist.Binomial(data["n"], logits=logits), obs=data["x"]
            )
        else:
            numpyro.sample("obs", dist.Binomial(data["n"], probs=p), obs=data["x"])

    data = {"n": 5000000, "x": 3849}
    kernel = NUTS(model=model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.run(random.key(2), data)
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples["p"], 0), data["x"] / data["n"], rtol=0.05)

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["p"].dtype == jnp.float64


def test_improper_prior():
    true_mean, true_std = 1.0, 2.0
    num_warmup, num_samples = 1000, 8000

    def model(data):
        mean = numpyro.sample("mean", dist.Normal(0, 1).mask(False))
        std = numpyro.sample(
            "std", dist.ImproperUniform(dist.constraints.positive, (), ())
        )
        return numpyro.sample("obs", dist.Normal(mean, std), obs=data)

    data = dist.Normal(true_mean, true_std).sample(random.key(1), (2000,))
    kernel = NUTS(model=model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.warmup(random.key(2), data)
    mcmc.run(random.key(2), data)
    samples = mcmc.get_samples()
    assert_allclose(jnp.mean(samples["mean"]), true_mean, rtol=0.05)
    assert_allclose(jnp.mean(samples["std"]), true_std, rtol=0.05)


def test_mcmc_progbar():
    true_mean, true_std = 1.0, 2.0
    num_warmup, num_samples = 10, 10

    def model(data):
        mean = numpyro.sample("mean", dist.Normal(0, 1).mask(False))
        std = numpyro.sample("std", dist.LogNormal(0, 1).mask(False))
        return numpyro.sample("obs", dist.Normal(mean, std), obs=data)

    data = dist.Normal(true_mean, true_std).sample(random.key(1), (2000,))
    kernel = NUTS(model=model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.warmup(random.key(2), data)
    mcmc.run(random.key(3), data)
    mcmc1 = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False
    )
    mcmc1.run(random.key(2), data)

    with pytest.raises(AssertionError):
        jax.tree.all(
            jax.tree.map(
                partial(assert_allclose, atol=1e-4, rtol=1e-4),
                mcmc1.get_samples(),
                mcmc.get_samples(),
            )
        )
    mcmc1.warmup(random.key(2), data)
    mcmc1.run(random.key(3), data)
    jax.tree.all(
        jax.tree.map(
            partial(assert_allclose, atol=1e-4, rtol=1e-4),
            mcmc1.get_samples(),
            mcmc.get_samples(),
        )
    )
    jax.tree.all(
        jax.tree.map(
            partial(assert_allclose, atol=1e-4, rtol=1e-4),
            jax.tree.map(
                lambda x: random.key_data(x) if is_prng_key(x) else x,
                mcmc1.post_warmup_state,
            ),
            jax.tree.map(
                lambda x: random.key_data(x) if is_prng_key(x) else x,
                mcmc.post_warmup_state,
            ),
        )
    )


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS])
@pytest.mark.parametrize("adapt_step_size", [True, False])
def test_diverging(kernel_cls, adapt_step_size):
    data = random.normal(random.key(0), (1000,))

    def model(data):
        loc = numpyro.sample("loc", dist.Normal(0.0, 1.0))
        numpyro.sample("obs", dist.Normal(loc, 1), obs=data)

    kernel = kernel_cls(
        model, step_size=10.0, adapt_step_size=adapt_step_size, adapt_mass_matrix=False
    )
    num_warmup = num_samples = 1000
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.warmup(random.key(1), data, extra_fields=["diverging"], collect_warmup=True)
    warmup_divergences = mcmc.get_extra_fields()["diverging"].sum()
    mcmc.run(random.key(2), data, extra_fields=["diverging"])
    num_divergences = warmup_divergences + mcmc.get_extra_fields()["diverging"].sum()
    if adapt_step_size:
        assert num_divergences <= num_warmup
    else:
        assert_allclose(num_divergences, num_warmup + num_samples)


def test_prior_with_sample_shape():
    data = {
        "J": 8,
        "y": jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]),
        "sigma": jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]),
    }

    def schools_model():
        mu = numpyro.sample("mu", dist.Normal(0, 5))
        tau = numpyro.sample("tau", dist.HalfCauchy(5))
        theta = numpyro.sample("theta", dist.Normal(mu, tau), sample_shape=(data["J"],))
        numpyro.sample("obs", dist.Normal(theta, data["sigma"]), obs=data["y"])

    num_samples = 500
    mcmc = MCMC(NUTS(schools_model), num_warmup=500, num_samples=num_samples)
    mcmc.run(random.key(0))
    assert mcmc.get_samples()["theta"].shape == (num_samples, data["J"])


@pytest.mark.parametrize("num_chains", [1, 2])
@pytest.mark.parametrize("chain_method", ["parallel", "sequential", "vectorized"])
@pytest.mark.parametrize("progress_bar", [True, False])
@pytest.mark.filterwarnings("ignore:There are not enough devices:UserWarning")
def test_empty_model(num_chains, chain_method, progress_bar):
    if progress_bar and "CI" in os.environ:
        pytest.skip("duplicated test: MCMC disables the progress bar in CI")

    def model():
        pass

    mcmc = MCMC(
        NUTS(model),
        num_warmup=10,
        num_samples=10,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
    )
    mcmc.run(random.key(0))
    assert mcmc.get_samples() == {}


@pytest.mark.parametrize("use_init_params", [False, True])
@pytest.mark.parametrize("chain_method", ["parallel", "sequential", "vectorized"])
@pytest.mark.skipif(
    "XLA_FLAGS" not in os.environ,
    reason="without this mark, we have duplicated tests in Travis",
)
def test_chain(use_init_params, chain_method):
    N, dim = 3000, 3
    num_chains = 2
    num_warmup, num_samples = 5000, 5000
    data = random.normal(random.key(0), (N, dim))
    true_coefs = jnp.arange(1.0, dim + 1.0)
    logits = jnp.sum(true_coefs * data, axis=-1)
    labels = dist.Bernoulli(logits=logits).sample(random.key(1))

    def model(labels):
        coefs = numpyro.sample("coefs", dist.Normal(jnp.zeros(dim), jnp.ones(dim)))
        logits = jnp.sum(coefs * data, axis=-1)
        numpyro.deterministic("logits", logits)
        return numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=labels)

    kernel = NUTS(model=model)
    mcmc = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains
    )
    mcmc.chain_method = chain_method
    init_params = (
        None
        if not use_init_params
        else {"coefs": jnp.tile(jnp.ones(dim), num_chains).reshape(num_chains, dim)}
    )
    mcmc.run(random.key(2), labels, init_params=init_params)
    samples_flat = mcmc.get_samples()
    assert samples_flat["coefs"].shape[0] == num_chains * num_samples
    samples = mcmc.get_samples(group_by_chain=True)
    assert samples["coefs"].shape[:2] == (num_chains, num_samples)
    assert_allclose(jnp.mean(samples_flat["coefs"], 0), true_coefs, atol=0.21)

    # test if reshape works
    device_get(samples_flat["coefs"].reshape(-1))


@pytest.mark.parametrize("kernel_cls", [HMC, NUTS])
@pytest.mark.parametrize(
    "chain_method",
    [
        pytest.param(
            "parallel",
            marks=pytest.mark.xfail(reason="jit+pmap does not work in CPU yet"),
        ),
        "sequential",
        "vectorized",
    ],
)
@pytest.mark.skipif(
    "CI" in os.environ, reason="Compiling time the whole sampling process is slow."
)
def test_chain_inside_jit(kernel_cls, chain_method):
    # NB: this feature is useful for consensus MC.
    # Caution: compiling time will be slow (~ 90s)
    if chain_method == "parallel" and jax.device_count() == 1:
        pytest.skip("parallel method requires device_count greater than 1.")
    num_warmup, num_samples = 100, 2000
    # Here are settings which is currently supported.
    rng_key = random.key(2)
    step_size = 1.0
    target_accept_prob = 0.8
    trajectory_length = 1.0
    # Not supported yet:
    #   + adapt_step_size
    #   + adapt_mass_matrix
    #   + max_tree_depth
    #   + num_warmup
    #   + num_samples

    def model(data):
        concentration = jnp.array([1.0, 1.0, 1.0])
        p_latent = numpyro.sample("p_latent", dist.Dirichlet(concentration))
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)
        return p_latent

    @jit
    def get_samples(rng_key, data, step_size, trajectory_length, target_accept_prob):
        kernel = kernel_cls(
            model,
            step_size=step_size,
            trajectory_length=trajectory_length,
            target_accept_prob=target_accept_prob,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=2,
            chain_method=chain_method,
            progress_bar=False,
        )
        mcmc.run(rng_key, data)
        return mcmc.get_samples()

    true_probs = jnp.array([0.1, 0.6, 0.3])
    data = dist.Categorical(true_probs).sample(random.key(1), (2000,))
    samples = get_samples(
        rng_key, data, step_size, trajectory_length, target_accept_prob
    )
    assert_allclose(jnp.mean(samples["p_latent"], 0), true_probs, atol=0.02)


@pytest.mark.parametrize("chain_method", ["sequential", "parallel", "vectorized"])
@pytest.mark.parametrize("compile_args", [False, True])
@pytest.mark.skipif(
    "CI" in os.environ, reason="Compiling time the whole sampling process is slow."
)
def test_chain_jit_args_smoke(chain_method, compile_args):
    def model(data):
        concentration = jnp.array([1.0, 1.0, 1.0])
        p_latent = numpyro.sample("p_latent", dist.Dirichlet(concentration))
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)
        return p_latent

    data1 = dist.Categorical(jnp.array([0.1, 0.6, 0.3])).sample(random.key(1), (50,))
    data2 = dist.Categorical(jnp.array([0.2, 0.4, 0.4])).sample(random.key(1), (50,))
    kernel = NUTS(model)
    mcmc = MCMC(
        kernel,
        num_warmup=2,
        num_samples=5,
        num_chains=2,
        chain_method=chain_method,
        jit_model_args=compile_args,
    )
    mcmc.warmup(random.key(0), data1)
    mcmc.run(random.key(1), data1)
    # this should be fast if jit_model_args=True
    mcmc.run(random.key(2), data2)


@pytest.mark.parametrize("num_chains", [1, 2])
def test_transfer_states_to_host(num_chains):
    def model():
        numpyro.sample("x", dist.Normal(0, 1).expand([3]))

    mcmc = MCMC(
        NUTS(model),
        num_warmup=10,
        num_samples=20,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.key(0))
    samples_flat = mcmc.get_samples()
    samples = mcmc.get_samples(group_by_chain=True)
    assert samples["x"].shape == (num_chains, 20, 3)
    assert_allclose(samples["x"].reshape(-1, 3), samples_flat["x"])
    # downstream code reads the private attribute directly, so it must keep
    # serving the chain-grouped layout for any number of chains
    assert_allclose(mcmc._states["z"]["x"], samples["x"])
    # the pattern documented in examples/annotation.py for merging extra samples
    # into the mcmc instance: update both layouts in place
    mcmc.get_samples().update({"y": samples_flat["x"] + 1})
    mcmc.get_samples(group_by_chain=True).update({"y": samples["x"] + 1})
    assert_allclose(mcmc.get_samples()["y"], samples_flat["x"] + 1)
    assert_allclose(mcmc.get_samples(group_by_chain=True)["y"], samples["x"] + 1)

    mcmc.transfer_states_to_host()
    # both layouts are served from the host without going back to the device
    for group_by_chain, shape in [
        (False, (num_chains * 20,)),
        (True, (num_chains, 20)),
    ]:
        x = mcmc.get_samples(group_by_chain=group_by_chain)["x"]
        assert isinstance(x, np.ndarray) and x.shape == shape + (3,)
        diverging = mcmc.get_extra_fields(group_by_chain=group_by_chain)["diverging"]
        assert isinstance(diverging, np.ndarray) and diverging.shape == shape
    assert isinstance(mcmc._states["z"]["x"], np.ndarray)
    assert_allclose(mcmc.get_samples()["x"], samples_flat["x"])


def test_extra_fields():
    def model():
        numpyro.sample("x", dist.Normal(0, 1), sample_shape=(5,))

    mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=1000)
    mcmc.run(random.key(0), extra_fields=("num_steps", "adapt_state.step_size"))
    samples = mcmc.get_samples(group_by_chain=True)
    assert samples["x"].shape == (1, 1000, 5)
    stats = mcmc.get_extra_fields(group_by_chain=True)
    assert "num_steps" in stats
    assert stats["num_steps"].shape == (1, 1000)
    assert "adapt_state.step_size" in stats
    assert stats["adapt_state.step_size"].shape == (1, 1000)


@pytest.mark.parametrize("algo", ["HMC", "NUTS"])
def test_functional_beta_bernoulli_x64(algo):
    num_warmup, num_samples = 410, 100

    def model(data):
        alpha = jnp.array([1.1, 1.1])
        beta = jnp.array([1.1, 1.1])
        p_latent = numpyro.sample("p_latent", dist.Beta(alpha, beta))
        numpyro.sample("obs", dist.Bernoulli(p_latent), obs=data)
        return p_latent

    true_probs = jnp.array([0.9, 0.1])
    data = dist.Bernoulli(true_probs).sample(random.key(1), (1000, 2))
    init_params, potential_fn, constrain_fn, _ = initialize_model(
        random.key(2), model, model_args=(data,)
    )
    init_kernel, sample_kernel = hmc(potential_fn, algo=algo)
    hmc_state = init_kernel(init_params, trajectory_length=1.0, num_warmup=num_warmup)
    samples = fori_collect(
        0, num_samples, sample_kernel, hmc_state, transform=lambda x: constrain_fn(x.z)
    )
    assert_allclose(jnp.mean(samples["p_latent"], 0), true_probs, atol=0.05)

    if "JAX_ENABLE_X64" in os.environ:
        assert samples["p_latent"].dtype == jnp.float64


@pytest.mark.parametrize("algo", ["HMC", "NUTS"])
@pytest.mark.parametrize("map_fn", [vmap, pmap])
@pytest.mark.skipif(
    "XLA_FLAGS" not in os.environ,
    reason="without this mark, we have duplicated tests in Travis",
)
def test_functional_map(algo, map_fn):
    if map_fn is pmap and jax.device_count() == 1:
        pytest.skip("pmap test requires device_count greater than 1.")

    true_mean, true_std = 1.0, 2.0
    # enough samples so the Monte Carlo error on the mean stays within tolerance
    # for every map_fn (pmap and vmap accumulate floats differently).
    num_warmup, num_samples = 2000, 15_000

    def potential_fn(z):
        return 0.5 * jnp.sum(((z - true_mean) / true_std) ** 2)

    init_kernel, sample_kernel = hmc(potential_fn, algo=algo)
    init_params = jnp.array([0.0, -1.0])
    rng_keys = random.split(random.key(0), 2)

    init_kernel_map = map_fn(
        lambda init_param, rng_key: init_kernel(
            init_param, trajectory_length=9, num_warmup=num_warmup, rng_key=rng_key
        )
    )
    init_states = init_kernel_map(init_params, rng_keys)

    fori_collect_map = map_fn(
        lambda hmc_state: fori_collect(
            0,
            num_samples,
            sample_kernel,
            hmc_state,
            transform=lambda x: x.z,
            progbar=False,
        )
    )
    chain_samples = fori_collect_map(init_states)

    assert_allclose(
        jnp.mean(chain_samples, axis=1), jnp.repeat(true_mean, 2), rtol=0.06
    )
    assert_allclose(jnp.std(chain_samples, axis=1), jnp.repeat(true_std, 2), rtol=0.06)


@pytest.mark.parametrize("jit_args", [False, True])
@pytest.mark.parametrize("shape", [50, 100])
def test_reuse_mcmc_run(jit_args, shape):
    y1 = np.random.normal(3, 0.1, (100,))
    y2 = np.random.normal(-3, 0.1, (shape,))

    def model(y_obs):
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        sigma = numpyro.sample("sigma", dist.HalfCauchy(3.0))
        numpyro.sample("y", dist.Normal(mu, sigma), obs=y_obs)

    # Run MCMC on zero observations.
    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=300, num_samples=500, jit_model_args=jit_args)
    mcmc.run(random.key(32), y1)

    # Re-run on new data - should be much faster.
    mcmc.run(random.key(32), y2)
    assert_allclose(mcmc.get_samples()["mu"].mean(), -3.0, atol=0.1)


@pytest.mark.parametrize("jit_args", [False, True])
def test_model_with_multiple_exec_paths(jit_args):
    def model(a=None, b=None, z=None):
        int_term = numpyro.sample("a", dist.Normal(0.0, 0.2))
        x_term, y_term = 0.0, 0.0
        if a is not None:
            x = numpyro.sample("x", dist.HalfNormal(0.5))
            x_term = a * x
        if b is not None:
            y = numpyro.sample("y", dist.HalfNormal(0.5))
            y_term = b * y
        sigma = numpyro.sample("sigma", dist.Exponential(1.0))
        mu = int_term + x_term + y_term
        numpyro.sample("obs", dist.Normal(mu, sigma), obs=z)

    a = jnp.exp(np.random.randn(10))
    b = jnp.exp(np.random.randn(10))
    z = np.random.randn(10)

    # Run MCMC on zero observations.
    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=20, num_samples=10, jit_model_args=jit_args)
    mcmc.run(random.key(1), a, b=None, z=z)
    assert set(mcmc.get_samples()) == {"a", "x", "sigma"}
    mcmc.run(random.key(2), a=None, b=b, z=z)
    assert set(mcmc.get_samples()) == {"a", "y", "sigma"}
    mcmc.run(random.key(3), a=a, b=b, z=z)
    assert set(mcmc.get_samples()) == {"a", "x", "y", "sigma"}


def test_mcmc_inside_jit_no_tracer_leak():
    """Regression test for https://github.com/pyro-ppl/numpyro/issues/2000"""
    mcmcs, cached_by_owners = [], []

    def model(data):
        concentration = jnp.array([1.0, 1.0, 1.0])
        p_latent = numpyro.sample("p_latent", dist.Dirichlet(concentration))
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)

    @jit
    def get_samples(rng_key, data):
        kernel = HMC(
            model, step_size=1.0, trajectory_length=1.0, target_accept_prob=0.8
        )
        mcmc = MCMC(
            kernel,
            num_warmup=5,
            num_samples=10,
            num_chains=1,
            chain_method="sequential",
            progress_bar=False,
        )
        get_cached_fns = mcmc._get_cached_fns

        def spy():
            fns = get_cached_fns()
            cached_by_owners.extend(fns)
            return fns

        mcmc._get_cached_fns = spy
        mcmc.run(rng_key, data)
        mcmcs.append(mcmc)
        return mcmc.get_samples()

    data = dist.Categorical(jnp.array([0.1, 0.6, 0.3])).sample(random.key(1), (100,))
    samples = get_samples(random.key(2), data)
    assert "p_latent" in samples

    # Functions that close over traced values must not be cached
    (mcmc,) = mcmcs
    assert not mcmc._cache
    assert cached_by_owners
    for fn in cached_by_owners:
        assert not hasattr(fn, "_numpyro_cache")


@pytest.mark.parametrize("num_chains", [1, 2])
@pytest.mark.parametrize("chain_method", ["parallel", "sequential", "vectorized"])
@pytest.mark.parametrize("progress_bar", [True, False])
def test_compile_warmup_run(num_chains, chain_method, progress_bar):
    def model():
        numpyro.sample("x", dist.Normal(0, 1))

    if num_chains == 1 and chain_method in ["sequential", "vectorized"]:
        pytest.skip("duplicated test")
    if num_chains > 1 and chain_method == "parallel":
        pytest.skip("duplicated test")
    if progress_bar and "CI" in os.environ:
        pytest.skip("duplicated test: MCMC disables the progress bar in CI")

    rng_key = random.key(0)
    num_samples = 10
    mcmc = MCMC(
        NUTS(model),
        num_warmup=10,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
    )

    mcmc.run(rng_key)
    expected_samples = mcmc.get_samples()["x"]

    mcmc._compile(rng_key)
    # no delay after compiling
    mcmc.warmup(rng_key)
    mcmc.run(mcmc.last_state.rng_key)
    actual_samples = mcmc.get_samples()["x"]

    assert_allclose(actual_samples, expected_samples)

    # test for reproducible
    if num_chains > 1:
        mcmc = MCMC(
            NUTS(model),
            num_warmup=10,
            num_samples=num_samples,
            num_chains=1,
            progress_bar=progress_bar,
        )
        rng_key = random.split(rng_key)[0]
        mcmc.run(rng_key)
        first_chain_samples = mcmc.get_samples()["x"]
        assert_allclose(actual_samples[:num_samples], first_chain_samples, atol=1e-5)


@pytest.mark.parametrize("dense_mass", [True, False])
def test_get_proposal_loc_and_scale(dense_mass):
    N = 10
    dim = 3
    samples = random.normal(random.key(0), (N, dim))
    loc = jnp.mean(samples[:-1], 0)
    if dense_mass:
        scale = jnp.linalg.cholesky(jnp.cov(samples[:-1], rowvar=False, bias=True))
    else:
        scale = jnp.std(samples[:-1], 0)
    actual_loc, actual_scale = _get_proposal_loc_and_scale(
        samples[:-1], loc, scale, samples[-1]
    )
    expected_loc, expected_scale = [], []
    for i in range(N - 1):
        samples_i = np.delete(samples, i, axis=0)
        expected_loc.append(jnp.mean(samples_i, 0))
        if dense_mass:
            expected_scale.append(
                jnp.linalg.cholesky(jnp.cov(samples_i, rowvar=False, bias=True))
            )
        else:
            expected_scale.append(jnp.std(samples_i, 0))
    expected_loc = jnp.stack(expected_loc)
    expected_scale = jnp.stack(expected_scale)
    assert_allclose(actual_loc, expected_loc, rtol=1e-4)
    assert_allclose(actual_scale, expected_scale, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("shape", [(4,), (3, 2)])
@pytest.mark.parametrize("idx", [0, 1, 2])
def test_numpy_delete(shape, idx):
    x = random.normal(random.key(0), shape)
    expected = np.delete(x, idx, axis=0)
    actual = _numpy_delete(x, idx)
    assert_allclose(actual, expected)


@pytest.mark.parametrize("batch_shape", [(), (4,)])
def test_trivial_dirichlet(batch_shape):
    def model():
        x = numpyro.sample("x", dist.Dirichlet(jnp.ones(1)).expand(batch_shape))
        return numpyro.sample("y", dist.Normal(x, 1), obs=2)

    num_samples = 10
    mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=num_samples)
    mcmc.run(random.key(0))
    # because event_shape of x is (1,), x should only take value 1
    assert_allclose(
        mcmc.get_samples()["x"], jnp.ones((num_samples,) + batch_shape + (1,))
    )


def test_forward_mode_differentiation():
    def model():
        x = numpyro.sample("x", dist.Normal(0, 1))
        y = lax.while_loop(lambda x: x < 10, lambda x: x + 1, x)
        numpyro.sample("obs", dist.Normal(y, 1), obs=1.0)

    # this fails in reverse mode
    mcmc = MCMC(
        NUTS(model, forward_mode_differentiation=True), num_warmup=10, num_samples=10
    )
    mcmc.run(random.key(0))


@pytest.mark.parametrize("num_chains", [1, 2])
@pytest.mark.filterwarnings("ignore:There are not enough devices:UserWarning")
def test_SA_chain_gradient_free(num_chains):
    def model():
        x = numpyro.sample("x", dist.Normal(0, 1))
        y = lax.while_loop(lambda x: x < 10, lambda x: x + 1, x)
        numpyro.sample("obs", dist.Normal(y, 1), obs=1.0)

    mcmc = MCMC(SA(model), num_warmup=10, num_samples=10, num_chains=num_chains)
    mcmc.run(random.key(0))


def test_non_integer_mcmc_arguments():
    def model():
        numpyro.sample("x", dist.Normal())

    with pytest.raises(TypeError):
        MCMC(NUTS(model), num_warmup=5, num_samples=10.0)


@pytest.mark.parametrize("event_shape", [(), (2,)])
def test_SA_vectorized_chains(event_shape):
    def model(mean):
        numpyro.sample("x", dist.Normal(mean, 1.0).expand(event_shape))

    def make(kernel, num_warmup):
        return MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=10,
            num_chains=2,
            chain_method="vectorized",
            progress_bar=False,
        )

    def run(mcmc, rng_key, mean, **kwargs):
        mcmc.run(rng_key, mean, extra_fields=("mean_accept_prob",), **kwargs)
        return (
            mcmc.get_samples(group_by_chain=True)["x"],
            mcmc.get_extra_fields(group_by_chain=True)["mean_accept_prob"],
        )

    kernel = SA(model)
    mcmc = make(kernel, 10)
    x, _ = run(mcmc, random.key(0), 0.0)
    assert x.shape == (2, 10, *event_shape)  # gh-2391; (2,) was silently (2, 10)
    run(mcmc, random.key(1), 10.0)  # gh-2392: rerun must not vmap twice
    # kernel reused with another num_warmup must match a fresh kernel
    actual = run(make(kernel, 20), random.key(1), 10.0)
    expected = run(make(SA(model), 20), random.key(1), 10.0)
    jax.tree.map(assert_allclose, actual, expected)
    # explicit init_params are honored
    init = {"x": jnp.full((2, *event_shape), 100.0)}
    x, _ = run(make(SA(model), 0), random.key(2), 0.0, init_params=init)
    assert_allclose(x, 100.0, atol=10)


def test_model_with_lift_handler():
    def model(data):
        c = numpyro.param("c", jnp.array(1.0), constraint=dist.constraints.positive)
        x = numpyro.sample("x", dist.LogNormal(c, 1.0), obs=data)
        return x

    nuts_kernel = NUTS(
        numpyro.handlers.lift(model, prior={"c": dist.Gamma(0.01, 0.01)})
    )
    mcmc = MCMC(nuts_kernel, num_warmup=10, num_samples=10)
    mcmc.run(random.key(1), jnp.exp(random.normal(random.key(0), (1000,))))


def test_structured_mass():
    def model(cov):
        w = numpyro.sample("w", dist.Normal(0, 1000).expand([2]).to_event(1))
        x = numpyro.sample("x", dist.Normal(0, 1000).expand([1]).to_event(1))
        y = numpyro.sample("y", dist.Normal(0, 1000).expand([1]).to_event(1))
        z = numpyro.sample("z", dist.Normal(0, 1000).expand([1]).to_event(1))
        wxyz = jnp.concatenate([w, x, y, z])
        numpyro.sample("obs", dist.MultivariateNormal(jnp.zeros(5), cov), obs=wxyz)

    w_cov = np.array([[1.5, 0.5], [0.5, 1.5]])
    xy_cov = np.array([[2.0, 1.0], [1.0, 3.0]])
    z_var = np.array([2.5])
    cov = np.zeros((5, 5))
    cov[:2, :2] = w_cov
    cov[2:4, 2:4] = xy_cov
    cov[4, 4] = z_var[0]

    kernel = NUTS(model, dense_mass=[("w",), ("x", "y")])
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1)
    mcmc.run(random.key(1), cov)
    inverse_mass_matrix = mcmc.last_state.adapt_state.inverse_mass_matrix
    assert_allclose(inverse_mass_matrix[("w",)], w_cov, atol=0.5, rtol=0.5)
    assert_allclose(inverse_mass_matrix[("x", "y")], xy_cov, atol=0.5, rtol=0.5)
    assert_allclose(inverse_mass_matrix[("z",)], z_var, atol=0.5, rtol=0.5)

    kernel = NUTS(model, dense_mass=[("w",), ("y", "x")])
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1)
    mcmc.run(random.key(1), cov)
    inverse_mass_matrix = mcmc.last_state.adapt_state.inverse_mass_matrix
    assert_allclose(inverse_mass_matrix[("w",)], w_cov, atol=0.5, rtol=0.5)
    assert_allclose(
        inverse_mass_matrix[("y", "x")], xy_cov[::-1, ::-1], atol=0.5, rtol=0.5
    )
    assert_allclose(inverse_mass_matrix[("z",)], z_var, atol=0.5, rtol=0.5)


@pytest.mark.parametrize(
    "dense_mass, expected_shapes",
    [
        (False, {("w", "x", "y", "z"): (16,)}),
        (True, {("w", "x", "y", "z"): (16, 16)}),
        ([("y", "w", "z", "x")], {("y", "w", "z", "x"): (16, 16)}),
        ([("x", "w"), ("y",)], {("x", "w"): (11, 11), ("y",): (4, 4), ("z",): (1,)}),
        ([("y",)], {("w", "x", "z"): (12,), ("y",): (4, 4)}),
        (
            [("z",), ("w",), ("y",)],
            {("w",): (10, 10), ("x",): (1,), ("y",): (4, 4), ("z",): (1, 1)},
        ),
    ],
)
def test_structured_mass_smoke(dense_mass, expected_shapes):
    def model():
        numpyro.sample("x", dist.Normal(0, 1))
        numpyro.sample("y", dist.Normal(0, 1).expand([4]))
        numpyro.sample("w", dist.Normal(0, 1).expand([2, 5]))
        numpyro.sample("z", dist.Normal(0, 1).expand([1]))

    kernel = NUTS(model, dense_mass=dense_mass)
    mcmc = MCMC(kernel, num_warmup=0, num_samples=1)
    mcmc.run(random.key(0))
    inverse_mm = mcmc.last_state.adapt_state.inverse_mass_matrix
    actual_shapes = {k: v.shape for k, v in inverse_mm.items()}
    assert expected_shapes == actual_shapes


@pytest.mark.parametrize("dense_mass", [[("x",)], False])
def test_initial_inverse_mass_matrix(dense_mass):
    def model():
        numpyro.sample("x", dist.Normal(0, 1).expand([3]))
        numpyro.sample("z", dist.Normal(0, 1).expand([2]))

    expected_mm = jnp.arange(1, 4.0)
    kernel = NUTS(
        model,
        dense_mass=dense_mass,
        inverse_mass_matrix={("x",): expected_mm},
        adapt_mass_matrix=False,
    )
    mcmc = MCMC(kernel, num_warmup=1, num_samples=1)
    mcmc.run(random.key(0))
    inverse_mass_matrix = mcmc.last_state.adapt_state.inverse_mass_matrix
    assert set(inverse_mass_matrix.keys()) == {("x",), ("z",)}
    expected_mm = jnp.diag(expected_mm) if dense_mass else expected_mm
    assert_allclose(inverse_mass_matrix[("x",)], expected_mm)
    assert_allclose(inverse_mass_matrix[("z",)], jnp.ones(2))


@pytest.mark.parametrize("dense_mass", [True, False])
def test_initial_inverse_mass_matrix_ndarray(dense_mass):
    def model():
        numpyro.sample("z", dist.Normal(0, 1).expand([2]))
        numpyro.sample("x", dist.Normal(0, 1).expand([3]))

    expected_mm = jnp.arange(1, 6.0)
    kernel = NUTS(
        model,
        dense_mass=dense_mass,
        inverse_mass_matrix=expected_mm,
        adapt_mass_matrix=False,
    )
    mcmc = MCMC(kernel, num_warmup=1, num_samples=1)
    mcmc.run(random.key(0))
    inverse_mass_matrix = mcmc.last_state.adapt_state.inverse_mass_matrix
    assert set(inverse_mass_matrix.keys()) == {("x", "z")}
    expected_mm = jnp.diag(expected_mm) if dense_mass else expected_mm
    assert_allclose(inverse_mass_matrix[("x", "z")], expected_mm)


def test_loose_warning_for_missing_plate():
    def model():
        x = numpyro.sample("x", dist.Normal(0, 1))
        with numpyro.plate("N", 10):
            numpyro.sample("obs", dist.Normal(x, 1), obs=jnp.ones((5, 10)))

    mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=10)
    with pytest.warns(UserWarning, match="Missing a plate statement"):
        mcmc.run(random.key(1))


def test_init_strategy_substituted_model():
    def model():
        numpyro.sample("x", dist.Normal(0, 1))
        numpyro.sample("y", dist.Normal(0, 1))

    subs_model = numpyro.handlers.substitute(model, data={"x": 10.0})
    mcmc = MCMC(NUTS(subs_model), num_warmup=10, num_samples=10)
    with pytest.warns(UserWarning, match="skipping initialization"):
        mcmc.run(random.key(1))


def test_discrete_site_without_infer_enumerate():
    def model():
        numpyro.sample("x", dist.Bernoulli(0.5))

    mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=10)
    with pytest.warns(FutureWarning, match="enumerated sites"):
        mcmc.run(random.key(0))


def test_vectorized_sampling_zero_sized():
    J = 8
    n = 0
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    # Modified Eight Schools example
    def eight_schools(J, sigma):
        mu = numpyro.sample("mu", dist.Normal(0, 5))
        tau = numpyro.sample("tau", dist.HalfCauchy(5))
        with numpyro.plate("J", J):
            theta = numpyro.sample("theta", dist.Normal(mu, tau))
            numpyro.sample("scores", dist.Normal(theta, sigma), sample_shape=(n,))

    nuts_kernel = NUTS(eight_schools)
    mcmc = MCMC(
        nuts_kernel,
        num_warmup=50,
        num_samples=100,
        num_chains=2,
        chain_method="vectorized",
    )
    rng_key = random.key(0)
    mcmc.run(rng_key, J, sigma, extra_fields=("potential_energy",))
    assert mcmc.get_samples()["scores"].shape == (200, 0, 8)


def test_fixed_num_steps():
    data = dict()
    data["x"] = np.random.rand(10)
    data["y"] = data["x"] + np.random.rand(10) * 0.1

    def model(data):
        w = numpyro.sample("w", dist.Normal(10, 1))
        b = numpyro.sample("b", dist.Normal(1, 1))
        sigma = numpyro.sample("sigma", dist.Gamma(1, 2))
        with numpyro.plate("size", np.size(data["y"])):
            numpyro.sample("obs", dist.Normal(w * data["x"] + b, sigma), obs=data["y"])

    with pytest.warns(UserWarning, match="If both"):
        hmc_kernel = HMC(model, num_steps=5)
    mcmc = MCMC(
        hmc_kernel,
        num_samples=1000,
        num_warmup=1000,
        num_chains=1,
    )
    rng_key = random.key(0)
    mcmc.run(rng_key, data, extra_fields=("num_steps",))
    num_steps_list = np.array(mcmc.get_extra_fields()["num_steps"])
    assert all(step == 5 for step in num_steps_list)


def test_short_trajectory_length():
    # The step size is adapted beyond the trajectory length here, which must not
    # leave HMC with zero leapfrog steps (a chain that never moves).
    def model():
        numpyro.sample("x", dist.Normal(0.0, 1.0))

    mcmc = MCMC(
        HMC(model, trajectory_length=1.0),
        num_warmup=500,
        num_samples=1000,
        progress_bar=False,
    )
    mcmc.run(random.key(0), extra_fields=("num_steps",))
    assert (mcmc.get_extra_fields()["num_steps"] >= 1).all()
    samples = mcmc.get_samples()["x"]
    assert_allclose(jnp.mean(samples), 0.0, atol=0.15)
    assert_allclose(jnp.std(samples), 1.0, atol=0.15)


@pytest.mark.parametrize("num_steps", [None, 10])
def test_none_trajectory_length(num_steps):
    data = dict()
    data["x"] = np.random.rand(10)
    data["y"] = data["x"] + np.random.rand(10) * 0.1

    def model(data):
        w = numpyro.sample("w", dist.Normal(10, 1))
        b = numpyro.sample("b", dist.Normal(1, 1))
        sigma = numpyro.sample("sigma", dist.Gamma(1, 2))
        with numpyro.plate("size", np.size(data["y"])):
            numpyro.sample("obs", dist.Normal(w * data["x"] + b, sigma), obs=data["y"])

    if num_steps is None:
        with pytest.raises(ValueError, match="At least one of"):
            hmc_kernel = HMC(model, num_steps=num_steps, trajectory_length=None)
    else:
        hmc_kernel = HMC(model, num_steps=num_steps, trajectory_length=None)

        mcmc = MCMC(
            hmc_kernel,
            num_samples=1000,
            num_warmup=1000,
            num_chains=1,
        )
        rng_key = random.key(0)
        mcmc.run(rng_key, data)
        mcmc.run(rng_key, data, extra_fields=("num_steps",))
        num_steps_list = np.array(mcmc.get_extra_fields()["num_steps"])
        assert all(step == num_steps for step in num_steps_list)


@pytest.mark.parametrize("kernel_cls", [NUTS, BarkerMH])
@pytest.mark.parametrize("remove_sites", [("~z.a", "~z.b"), ("~z.a", "~z.a")])
def test_remove_sites(kernel_cls, remove_sites):
    def model():
        numpyro.sample("a", dist.Normal())
        numpyro.sample("b", dist.Normal())

    mcmc = MCMC(kernel_cls(model), num_warmup=10, num_samples=10)
    mcmc.run(random.key(0), extra_fields=remove_sites)
    samps = mcmc.get_samples()

    assert all([site[3:] not in samps for site in remove_sites])


def test_extra_fields_include_unconstrained_samples():
    def model():
        numpyro.sample("x", dist.HalfNormal(1))

    mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=10)
    mcmc.run(random.key(0), extra_fields=("z.x",))
    assert_allclose(mcmc.get_samples()["x"], jnp.exp(mcmc.get_extra_fields()["z.x"]))


def test_all_deterministic():
    def model1():
        numpyro.deterministic("x", 1.0)

    def model2():
        numpyro.deterministic("x", jnp.array([1.0, 2.0]))

    num_samples = 10
    shapes = {model1: (), model2: (2,)}

    for model, shape in shapes.items():
        mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=num_samples)
        mcmc.run(random.key(0))
        assert mcmc.get_samples()["x"].shape == (num_samples,) + shape


def test_empty_summary():
    def model():
        pass

    mcmc = MCMC(NUTS(model), num_warmup=10, num_samples=10)
    mcmc.run(random.key(0))

    mcmc.print_summary()


def test_barker_chains_start_at_init_params():
    def model():
        numpyro.sample("x", dist.HalfNormal(1.0))

    x = np.array([0.5, 2.0])
    init_params = init_params_from_values(random.key(0), model, {"x": x}, num_chains=2)
    mcmc = MCMC(
        BarkerMH(model, step_size=1e-6, adapt_step_size=False),
        num_warmup=0,
        num_samples=1,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.key(1), init_params=init_params)
    samples = mcmc.get_samples(group_by_chain=True)["x"]
    assert_allclose(samples[:, 0], x, rtol=1e-2)


@pytest.mark.parametrize("progress_bar, num_chains", [(False, 1), (True, 2)])
def test_numpy_arg_edited_in_place(progress_bar, num_chains):
    def model(y):
        x = numpyro.sample("x", dist.Normal(0, 100))
        numpyro.sample("y", dist.Normal(x, 1), obs=y)

    mcmc = MCMC(
        NUTS(model),
        num_warmup=100,
        num_samples=100,
        num_chains=num_chains,
        chain_method="vectorized",
    )
    mcmc.progress_bar = progress_bar  # the constructor disables it on CI

    def posterior_mean(y):
        mcmc.run(random.key(0), y)
        return mcmc.get_samples()["x"].mean()

    y = np.zeros(50, dtype=np.float32)
    assert_allclose(posterior_mean(y), 0.0, atol=0.2)
    y[:] = 50.0
    assert_allclose(posterior_mean(y), 50.0, atol=0.2)
    # Same content as the first run, whose array has been edited since.
    assert_allclose(posterior_mean(np.zeros_like(y)), 0.0, atol=0.2)


def test_numpy_object_arg_edited_in_place():
    def model(groups):
        x = numpyro.sample("x", dist.Normal(0, 100))
        for i, y in enumerate(groups):
            numpyro.sample(f"y{i}", dist.Normal(x, 1), obs=y)

    mcmc = MCMC(NUTS(model), num_warmup=100, num_samples=100)
    mcmc.progress_bar = True  # the constructor disables it on CI

    groups = np.empty(2, dtype=object)
    groups[:] = [np.zeros(20, dtype=np.float32), np.zeros(30, dtype=np.float32)]
    mcmc.run(random.key(0), groups)
    assert mcmc._args[0] is groups  # a copy per run could not be shared or freed
    for y in groups:
        y[:] = 50.0
    mcmc.run(random.key(0), groups)
    assert_allclose(mcmc.get_samples()["x"].mean(), 50.0, atol=0.2)


def test_numpy_arg_copy_is_shared_and_read_only():
    def model(y):
        numpyro.sample("x", dist.Normal(0, 1))

    mcmc = MCMC(NUTS(model), num_warmup=1, num_samples=1)
    y = np.zeros(3)
    mcmc.run(random.key(0), y)
    copy = mcmc._args[0]
    assert copy is not y
    # equal content gets the same copy, also in other `MCMC` objects
    mcmc.run(random.key(0), y.copy())
    assert mcmc._args[0] is copy
    with pytest.raises(ValueError, match="read-only"):
        copy[:] = 1.0


@pytest.mark.parametrize("jit_model_args", [False, True])
def test_numpy_arg_edited_right_after_run(jit_model_args):
    def model(data):
        x = numpyro.sample("x", dist.Normal(0, 100))
        numpyro.sample("y", dist.Normal(x, 1), obs=data["y"])

    # 64-byte aligned, so that JAX can share the memory on CPU instead of copying it
    buf = np.zeros(400_064, dtype=np.uint8)
    start = -buf.ctypes.data % 64
    y = buf[start : start + 400_000].view(np.float32)
    mcmc = MCMC(
        NUTS(model),
        num_warmup=300,
        num_samples=300,
        progress_bar=False,
        jit_model_args=jit_model_args,
    )
    # a dict is unhashable, so these functions are not cached
    mcmc.run(random.key(0), {"y": y})
    y[:] = 50.0  # `run` may return before the computation is finished
    assert_allclose(mcmc.get_samples()["x"].mean(), 0.0, atol=0.2)


def test_numpy_masked_args_with_different_masks():
    def model(y):
        p = numpyro.sample("p", dist.Beta(1, 1))
        observed = ~np.ma.getmaskarray(y)
        obs = np.ma.getdata(y).astype(int)
        numpyro.sample("y", dist.Bernoulli(p).expand([100]).mask(observed), obs=obs)

    values = np.array([True] * 50 + [False] * 50)
    mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
    mcmc.run(random.key(0), np.ma.masked_array(values, mask=np.zeros(100, bool)))
    # `tobytes` fills the masked entries with `True`, the same bytes as in the first run
    mcmc.run(random.key(0), np.ma.masked_array(values, mask=values))
    # 50 failures observed: the posterior is Beta(1, 51)
    assert_allclose(mcmc.get_samples()["p"].mean(), 1 / 52, atol=0.02)


@pytest.mark.parametrize("kernel_cls", [NUTS, SA])
def test_dict_arg_keeps_key_order(kernel_cls):
    orders = set()

    def model(data):
        orders.add(tuple(data))
        numpyro.sample("x", dist.Normal(0, 1))

    mcmc = MCMC(
        kernel_cls(model),
        num_warmup=1,
        num_samples=1,
        num_chains=2,
        chain_method="vectorized",
    )
    mcmc.run(random.key(0), {"b": np.zeros(2), "a": np.ones(2)})
    assert orders == {("b", "a")}


def test_pytree_object_arg_is_not_copied():
    priors = []

    def model(prior):
        priors.append(prior)
        numpyro.sample("x", prior)

    prior = dist.Normal(0.0, 1.0)
    mcmc = MCMC(NUTS(model), num_warmup=1, num_samples=1)
    mcmc.run(random.key(0), prior)
    assert priors[0] is prior


@pytest.mark.parametrize("progress_bar", [False, True])
@pytest.mark.parametrize("to_array", [np.array, jnp.array])
def test_args_are_freed(progress_bar, to_array):
    def model(y):
        x = numpyro.sample("x", dist.Normal(0, 100))
        numpyro.sample("y", dist.Normal(x, 1), obs=y)

    mcmc = MCMC(SA(model), num_warmup=1, num_samples=1)
    mcmc.progress_bar = progress_bar  # the constructor disables it on CI
    refs = []
    for i in range(10):
        mcmc.run(random.key(0), to_array([i, i], dtype=np.float32))
        refs.append(weakref.ref(mcmc._args[0]))

    def num_alive():
        gc.collect()
        return sum(ref() is not None for ref in refs)

    assert num_alive() == 8  # the compiled functions of the last 8 runs
    del mcmc
    assert num_alive() == 0


def test_recently_used_args_stay_cached():
    def model(y):
        x = numpyro.sample("x", dist.Normal(0, 100))
        numpyro.sample("y", dist.Normal(x, 1), obs=y)

    mcmc = MCMC(SA(model), num_warmup=1, num_samples=1, progress_bar=False)
    ys = [np.full(2, i, dtype=np.float32) for i in range(9)]
    for y in ys[:8]:
        mcmc._compile(random.key(0), y)
    first = next(iter(mcmc._cache))
    mcmc.run(random.key(0), ys[0])  # now the most recently used
    mcmc.run(random.key(0), ys[8])  # evicts `ys[1]`
    assert first in mcmc._cache
    assert len(mcmc._cache) == 8
    assert not mcmc._init_state_cache  # its keys may be reused after an eviction


@pytest.mark.parametrize("progress_bar", [False, True])
def test_parallel_chain_args_are_freed(progress_bar):
    if jax.device_count() == 1:
        pytest.skip("parallel chains require device_count greater than 1.")

    def model(y):
        x = numpyro.sample("x", dist.Normal(0, 100))
        numpyro.sample("y", dist.Normal(x, 1), obs=y)

    mcmc = MCMC(NUTS(model), num_warmup=1, num_samples=1, num_chains=2)
    mcmc.progress_bar = progress_bar  # the constructor disables it on CI
    mcmc.run(random.key(0), np.zeros(2, dtype=np.float32))
    ref = weakref.ref(mcmc._args[0])
    del mcmc
    gc.collect()
    assert ref() is None


def test_parallel_chain_mismatched_init_params():
    if jax.device_count() == 1:
        pytest.skip("parallel chains require device_count greater than 1.")

    def model():
        numpyro.sample("a", dist.Normal(0, 1))
        numpyro.sample("b", dist.Normal(0, 1))

    mcmc = MCMC(NUTS(model), num_warmup=1, num_samples=1, num_chains=2)
    init_params = {"a": np.zeros(2), "b": np.arange(4.0)}
    with pytest.raises(ValueError, match="squeeze"):
        mcmc.run(random.key(0), init_params=init_params)


def test_parallel_chain_under_vmap():
    if jax.device_count() == 1:
        pytest.skip("parallel chains require device_count greater than 1.")

    def run(key):
        kernel = NUTS(lambda: numpyro.sample("x", dist.Normal(0, 1)))
        mcmc = MCMC(
            kernel, num_warmup=5, num_samples=5, num_chains=2, progress_bar=False
        )
        mcmc.run(key)
        return mcmc.get_samples()["x"]

    # The batch size must not be a multiple of the number of chains.
    keys = random.split(random.key(1), 3)
    assert_allclose(vmap(run)(keys), jnp.stack([run(k) for k in keys]), rtol=1e-4)
