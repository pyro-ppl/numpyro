# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
import sys
import typing

import numpy as np
from numpy.testing import assert_allclose
import pytest

import jax
from jax import random
import jax.numpy as jnp

import numpyro
from numpyro import handlers
from numpyro.contrib.control_flow import scan
import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.distributions.transforms import AffineTransform, biject_to
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.initialization import (
    init_to_feasible,
    init_to_mean,
    init_to_median,
    init_to_sample,
    init_to_uniform,
    init_to_value,
)
from numpyro.infer.reparam import TransformReparam
from numpyro.infer.util import (
    Predictive,
    compute_log_probs,
    constrain_fn,
    find_valid_initial_params,
    get_transforms,
    init_params_from_values,
    initialize_model,
    log_density,
    log_likelihood,
    potential_energy,
    transform_fn,
    unconstrain_fn,
)
import numpyro.optim as optim


@pytest.fixture(params=["old", "new", "rbg"])
def rng_key(request):
    rng_type = request.param
    if rng_type == "old":
        return random.PRNGKey(0)
    elif rng_type == "rbg":
        return random.key(0, impl="rbg")
    else:
        return random.key(0)


def beta_bernoulli():
    N = 800
    true_probs = jnp.array([0.2, 0.7])
    data = dist.Bernoulli(true_probs).sample(random.key(0), (N,))

    def model(data=None):
        with numpyro.plate("dim", 2):
            beta = numpyro.sample("beta", dist.Beta(1.0, 1.0))
        with numpyro.plate("plate", N, dim=-2):
            numpyro.deterministic("beta_sq", beta**2)
            with numpyro.plate("dim", 2):
                numpyro.sample("obs", dist.Bernoulli(beta), obs=data)

    return model, data, true_probs


def linear_regression():
    N = 800
    X = dist.Normal(0, 1).sample(random.key(0), (N,))
    y = 1.5 + X * 0.7

    def model(X, y=None):
        alpha = numpyro.sample("alpha", dist.Normal(0.0, 5))
        beta = numpyro.sample("beta", dist.Normal(0.0, 1.0))
        sigma = numpyro.sample("sigma", dist.Exponential(1.0))
        with numpyro.plate("plate", len(X)):
            mu = numpyro.deterministic("mu", alpha + X * beta)
            numpyro.sample("obs", dist.Normal(mu, sigma), obs=y)

    return model, X, y


def categorical_probs():
    nbatch0, nbatch1 = 2, 1
    probs = jnp.ones((nbatch0, nbatch1, 3)) / 3

    def model(probs):
        probs = numpyro.deterministic("probs", probs)

        plate = numpyro.plate("plate", size=probs.shape[-1], dim=-1)

        with plate:
            numpyro.sample(
                "counts_categorical",
                dist.Categorical(probs=probs),
                infer={"enumerate": "parallel"},
            )

    return model, probs


@pytest.mark.parametrize("parallel", [True, False])
def test_predictive(parallel, rng_key):
    model, data, true_probs = beta_bernoulli()
    mcmc = MCMC(NUTS(model), num_warmup=100, num_samples=100)

    rng_key = rng_key
    rng_key, rng_subkey = random.split(rng_key)
    mcmc.run(rng_subkey, data)
    samples = mcmc.get_samples()
    predictive = Predictive(model, samples, parallel=parallel)
    rng_key, rng_subkey = random.split(rng_key)
    predictive_samples = predictive(rng_subkey)
    assert predictive_samples.keys() == {"beta_sq", "obs"}

    predictive.return_sites = ["beta", "beta_sq", "obs"]
    rng_key, rng_subkey = random.split(rng_key)
    predictive_samples = predictive(rng_subkey)
    # check shapes
    assert predictive_samples["beta"].shape == (100,) + true_probs.shape
    assert predictive_samples["beta_sq"].shape == (100,) + true_probs.shape
    assert predictive_samples["obs"].shape == (100,) + data.shape
    # check sample mean
    obs = predictive_samples["obs"].reshape((-1,) + true_probs.shape).astype(np.float32)
    assert_allclose(obs.mean(0), true_probs, rtol=0.1)


@pytest.mark.parametrize("parallel", [True, False])
def test_predictive_with_deterministic(parallel):
    """Tests that the default behavior when predicting from models with
    deterministic sites doesn't lead to static deterministic sites in the predictive.
    """
    n_preds = 400
    model, X, y = linear_regression()
    mcmc = MCMC(NUTS(model), num_warmup=100, num_samples=100)
    mcmc.run(random.key(0), X=X, y=y)
    samples = mcmc.get_samples()
    predictive = Predictive(model, samples, parallel=parallel)
    # change the input (X) shape to make sure the deterministic shape changes
    predictive_samples = predictive(random.key(1), X=X[:n_preds])
    assert predictive_samples.keys() == {"mu", "obs"}

    predictive.return_sites = ["beta", "mu", "obs"]
    # change the input (X) shape to make sure the deterministic shape changes
    predictive_samples = predictive(random.key(1), X=X[:n_preds])
    # check shapes
    assert predictive_samples["mu"].shape == (100,) + X[:n_preds].shape
    assert predictive_samples["obs"].shape == (100,) + X[:n_preds].shape


@pytest.mark.parametrize(
    argnames="parallel", argvalues=[True, False], ids=["parallel", "sequential"]
)
def test_discrete_predictive_with_deterministic(parallel):
    """Tests that the predictive samples include deterministic sites for discrete models."""
    model, probs = categorical_probs()

    predictive = Predictive(
        model=model,
        posterior_samples=dict(probs=probs),
        infer_discrete=True,
        batch_ndims=2,
        parallel=parallel,
        condition_deterministic=True,
    )

    predictive_samples = predictive(random.key(1), probs=probs)
    assert predictive_samples.keys() == {"counts_categorical"}
    assert predictive_samples["counts_categorical"].shape == probs.shape


def test_predictive_exclude_deterministic_deprecated():
    """`exclude_deterministic` still works but warns; `condition_deterministic`
    is the new name (see #2086)."""
    model, probs = categorical_probs()

    with pytest.warns(FutureWarning, match="exclude_deterministic"):
        predictive = Predictive(
            model=model,
            posterior_samples=dict(probs=probs),
            batch_ndims=2,
            exclude_deterministic=False,
        )
    assert predictive.condition_deterministic is True

    with pytest.warns(FutureWarning, match="exclude_deterministic"):
        predictive = Predictive(
            model=model,
            posterior_samples=dict(probs=probs),
            batch_ndims=2,
            exclude_deterministic=True,
        )
    assert predictive.condition_deterministic is False

    # attribute access keeps working, with a warning
    with pytest.warns(FutureWarning, match="exclude_deterministic"):
        assert predictive.exclude_deterministic is True
    with pytest.warns(FutureWarning, match="exclude_deterministic"):
        predictive.exclude_deterministic = False
    assert predictive.condition_deterministic is True

    # passing both raises
    with pytest.raises(ValueError, match="Only one of"):
        Predictive(
            model=model,
            posterior_samples=dict(probs=probs),
            batch_ndims=2,
            condition_deterministic=True,
            exclude_deterministic=False,
        )


def test_predictive_condition_deterministic_default():
    """By default deterministic sites are re-computed, not conditioned on."""
    model, probs = categorical_probs()

    predictive = Predictive(
        model=model,
        posterior_samples=dict(probs=probs),
        batch_ndims=2,
    )
    assert predictive.condition_deterministic is False


def test_predictive_with_guide():
    data = jnp.array([1] * 8 + [0] * 2)

    def model(data):
        f = numpyro.sample("beta", dist.Beta(1.0, 1.0))
        with numpyro.plate("plate", 10):
            numpyro.deterministic("beta_sq", f**2)
            numpyro.sample("obs", dist.Bernoulli(f), obs=data)

    def guide(data):
        alpha_q = numpyro.param("alpha_q", 1.0, constraint=constraints.positive)
        beta_q = numpyro.param("beta_q", 1.0, constraint=constraints.positive)
        numpyro.sample("beta", dist.Beta(alpha_q, beta_q))

    svi = SVI(model, guide, optim.Adam(0.1), Trace_ELBO())
    svi_result = svi.run(random.key(1), 5000, data)
    params = svi_result.params
    predictive = Predictive(model, guide=guide, params=params, num_samples=1000)(
        random.key(2), data=None
    )
    assert predictive["beta_sq"].shape == (1000,)
    obs_pred = predictive["obs"].astype(np.float32)
    assert_allclose(jnp.mean(obs_pred), 0.8, atol=0.05)


def test_predictive_with_particles():
    num_particles = 5
    num_samples = 2
    fdim = 3
    num_data = 10

    def model(x, y=None):
        latent = numpyro.sample("latent", dist.Normal(0.0, jnp.ones(fdim)).to_event(1))
        with numpyro.plate("data", x.shape[0]):
            numpyro.sample("y", dist.Normal(jnp.matmul(x, latent), 1.0), obs=y)

    def guide(x, y=None):
        latent_loc = numpyro.param(
            "latent_loc", jnp.ones(fdim), constraint=constraints.real
        )
        assert latent_loc.ndim == 1
        numpyro.sample("latent", dist.Normal(latent_loc, 1.0).to_event(1))

    params = {"latent_loc": jnp.zeros((num_particles, fdim))}
    x = dist.Normal(jnp.full(3, 0.2), 1.0).sample(random.key(0), (num_data,))
    predictions = Predictive(
        model,
        guide=guide,
        params=params,
        num_samples=num_samples,
        batch_ndims=1,
    )(random.key(0), x)
    assert predictions["y"].shape == (num_samples, num_particles, num_data)


@pytest.mark.parametrize("parallel", [True, False])
def test_predictive_with_batched_model_params(parallel):
    def model():
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        offset = numpyro.param("offset", 0.0)
        numpyro.deterministic("prediction", z + offset)

    def guide():
        loc = numpyro.param("loc", 0.0)
        numpyro.sample("z", dist.Delta(loc))

    params = {"loc": jnp.array([1.0, 2.0]), "offset": jnp.array([10.0, 20.0])}
    predictions = Predictive(
        model,
        guide=guide,
        params=params,
        num_samples=3,
        batch_ndims=1,
        parallel=parallel,
        return_sites=["prediction"],
    )(random.key(0))

    expected = np.broadcast_to(np.array([11.0, 22.0]), (3, 2))
    assert_allclose(predictions["prediction"], expected)


def test_predictive_with_improper():
    true_coef = 0.9

    def model(data):
        alpha = numpyro.sample("alpha", dist.Uniform(0, 1))
        with handlers.reparam(config={"loc": TransformReparam()}):
            loc = numpyro.sample(
                "loc",
                dist.TransformedDistribution(
                    dist.Uniform(0, 1).mask(False), AffineTransform(0, alpha)
                ),
            )
        numpyro.sample("obs", dist.Normal(loc, 0.1), obs=data)

    data = true_coef + random.normal(random.key(0), (1000,))
    kernel = NUTS(model=model)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000)
    mcmc.run(random.key(0), data)
    samples = mcmc.get_samples()
    obs_pred = Predictive(model, samples)(random.key(1), data=None)["obs"]
    assert_allclose(jnp.mean(obs_pred), true_coef, atol=0.05)


@pytest.mark.parametrize("batch_ndims", [0, 1, 2])
def test_prior_predictive(batch_ndims):
    model, data, true_probs = beta_bernoulli()
    predictive = Predictive(model, num_samples=100, batch_ndims=batch_ndims)
    predictive_samples = predictive(random.key(1))
    assert predictive_samples.keys() == {"beta", "beta_sq", "obs"}

    # check shapes
    batch_shape = (1,) * (batch_ndims - 1) + (100,)
    assert predictive_samples["beta"].shape == batch_shape + true_probs.shape
    assert predictive_samples["obs"].shape == batch_shape + data.shape


@pytest.mark.parametrize("batch_shape", [(), (100,), (2, 50)])
def test_log_likelihood(batch_shape):
    model, data, _ = beta_bernoulli()
    samples = Predictive(model, return_sites=["beta"], num_samples=200)(random.key(1))
    batch_size = int(np.prod(batch_shape))
    samples = {"beta": samples["beta"][:batch_size].reshape(batch_shape + (1, -1))}

    preds = Predictive(model, samples, batch_ndims=len(batch_shape))(random.key(2))
    loglik = log_likelihood(model, samples, data, batch_ndims=len(batch_shape))
    assert preds.keys() == {"beta_sq", "obs"}
    assert loglik.keys() == {"obs"}
    # check shapes
    assert preds["obs"].shape == batch_shape + data.shape
    assert loglik["obs"].shape == batch_shape + data.shape
    assert_allclose(
        loglik["obs"], dist.Bernoulli(samples["beta"]).log_prob(data), rtol=1e-6
    )


def test_compute_log_probs():
    model, data, _ = beta_bernoulli()
    samples = Predictive(model, return_sites=["beta"], num_samples=1)(random.key(7))
    samples = {key: value[0] for key, value in samples.items()}

    logden, _ = log_density(model, (data,), {}, samples)
    assert logden.shape == ()

    logdens, _ = compute_log_probs(model, (data,), {}, samples)
    assert set(logdens) == {"beta", "obs"}
    assert all(x.shape == () for x in logdens.values())

    logdens, _ = compute_log_probs(model, (data,), {}, samples, False)
    assert logdens["beta"].shape == (2,)
    assert logdens["obs"].shape == (800, 2)


def test_model_with_transformed_distribution():
    x_prior = dist.HalfNormal(2)
    y_prior = dist.LogNormal(scale=3.0)  # transformed distribution

    def model():
        numpyro.sample("x", x_prior)
        numpyro.sample("y", y_prior)

    params = {"x": jnp.array(-5.0), "y": jnp.array(7.0)}
    model = handlers.seed(model, random.key(0))
    inv_transforms = {"x": biject_to(x_prior.support), "y": biject_to(y_prior.support)}
    expected_samples = partial(transform_fn, inv_transforms)(params)
    expected_potential_energy = (
        -x_prior.log_prob(expected_samples["x"])
        - y_prior.log_prob(expected_samples["y"])
        - inv_transforms["x"].log_abs_det_jacobian(params["x"], expected_samples["x"])
        - inv_transforms["y"].log_abs_det_jacobian(params["y"], expected_samples["y"])
    )

    reparam_model = handlers.reparam(model, {"y": TransformReparam()})
    base_params = {"x": params["x"], "y_base": params["y"]}
    actual_samples = constrain_fn(
        handlers.seed(reparam_model, random.key(0)),
        (),
        {},
        base_params,
        return_deterministic=True,
    )
    actual_potential_energy = potential_energy(reparam_model, (), {}, base_params)

    assert_allclose(expected_samples["x"], actual_samples["x"])
    assert_allclose(expected_samples["y"], actual_samples["y"])
    assert_allclose(actual_potential_energy, expected_potential_energy)


def test_constrain_unconstrain():
    x_prior = dist.HalfNormal(2)
    y_prior = dist.LogNormal(scale=3.0)  # transformed distribution
    z_constraint = constraints.positive

    def model():
        numpyro.sample("x", x_prior)
        numpyro.sample("y", y_prior)
        numpyro.param("z", init_value=2.0, constraint=z_constraint)

    params = {"x": jnp.array(-5.0), "y": jnp.array(7.0), "z": jnp.array(3.0)}
    model = handlers.seed(model, random.key(0))
    inv_transforms = {
        "x": biject_to(x_prior.support),
        "y": biject_to(y_prior.support),
        "z": biject_to(z_constraint),
    }
    expected_constrained_samples = partial(transform_fn, inv_transforms)(params)
    transforms = {
        "x": biject_to(x_prior.support).inv,
        "y": biject_to(y_prior.support).inv,
        "z": biject_to(z_constraint).inv,
    }
    expected_unconstrained_samples = partial(transform_fn, transforms)(
        expected_constrained_samples
    )

    actual_constrained_samples = constrain_fn(model, (), {}, params)
    assert get_transforms(model, (), {}, actual_constrained_samples) == inv_transforms
    actual_unconstrained_samples = unconstrain_fn(
        model, (), {}, actual_constrained_samples
    )

    assert_allclose(expected_constrained_samples["x"], actual_constrained_samples["x"])
    assert_allclose(expected_constrained_samples["y"], actual_constrained_samples["y"])
    assert_allclose(expected_constrained_samples["z"], actual_constrained_samples["z"])
    assert_allclose(
        expected_unconstrained_samples["x"], actual_unconstrained_samples["x"]
    )
    assert_allclose(
        expected_unconstrained_samples["y"], actual_unconstrained_samples["y"]
    )
    assert_allclose(
        expected_unconstrained_samples["z"], actual_unconstrained_samples["z"]
    )


def test_unconstrain_fn_uses_handled_values():
    def model():
        numpyro.sample("x", dist.HalfNormal(2.0))

    # an enclosing handler changes the value of "x", as log_density and constrain_fn see
    with handlers.substitute(data={"x": 3.0}):
        actual = unconstrain_fn(model, (), {}, {"x": jnp.array(7.0), "extra": 1.0})

    assert_allclose(actual["x"], jnp.log(3.0))
    assert actual["extra"] == 1.0


def test_unconstrain_fn_scan():
    def submodel():
        def step(carry, _):
            return carry, numpyro.sample("x", dist.HalfNormal(2.0))

        scan(step, None, None, length=3)

    def model():
        submodel()
        handlers.scope(submodel, prefix="a")()

    params = {"x": jnp.array(9.0), "a/x": jnp.array([1.0, 2.0, 3.0])}
    actual = unconstrain_fn(handlers.seed(model, 0), (), {}, params)

    assert actual["x"].shape == (3,)  # repeated for every step
    assert_allclose(actual["x"], jnp.log(params["x"]))
    # the scoped site is not mixed up with "x" and not sampled from the prior
    assert_allclose(actual["a/x"], jnp.log(params["a/x"]))


def test_model_with_mask_false():
    def model():
        x = numpyro.sample("x", dist.Normal())
        with numpyro.handlers.mask(mask=False):
            numpyro.sample("y", dist.Normal(x), obs=1)

    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=500, num_samples=500, num_chains=1)
    mcmc.run(random.key(1))
    assert_allclose(mcmc.get_samples()["x"].mean(), 0.0, atol=0.15)


@pytest.mark.parametrize(
    "init_strategy",
    [
        init_to_feasible(),
        init_to_median(num_samples=2),
        init_to_sample(),
        init_to_uniform(radius=3),
        init_to_value(values={"tau": 0.7}),
        init_to_feasible,
        init_to_mean,
        init_to_median,
        init_to_sample,
        init_to_uniform,
        init_to_value,
    ],
)
def test_init_to_valid(init_strategy):
    with handlers.trace() as trace, handlers.seed(rng_seed=3):
        numpyro.sample("x", dist.ZeroSumNormal(1, (3,)))
    site = trace["x"]
    site["value"] = None
    init = init_strategy(site)
    assert site["fn"].support(init)


@pytest.mark.parametrize(
    "dist_cls, params",
    [
        (dist.Cauchy, (0.0, 1.0)),
        (dist.HalfCauchy, (5.0,)),
        (dist.StudentT, (0.5,)),
        (dist.Pareto, (1.0, np.array([0.5, 2.0]))),
    ],
)
def test_init_to_mean_without_finite_mean(dist_cls, params):
    fn = dist_cls(*params)
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        numpyro.sample("x", fn)
    site = trace["x"]
    site["value"] = None
    init = init_to_mean(site)
    assert jnp.isfinite(init).all()
    assert fn.support(init).all()


def test_init_to_mean_eight_schools():
    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
        tau = numpyro.sample("tau", dist.HalfCauchy(5.0))
        with numpyro.plate("J", 8):
            numpyro.sample("theta", dist.Normal(mu, tau))

    # Two keys run the initialization under lax.map, where the mean is traced.
    for rng_key in [random.key(0), random.split(random.key(0))]:
        initialize_model(rng_key, model, init_strategy=init_to_mean)


class _LocMean(dist.Normal):
    @property
    def mean(self):
        return self.loc  # omits the batch axes of scale


@pytest.mark.parametrize("sample_shape", [(), (4,)])
def test_init_to_mean_has_site_shape(sample_shape):
    fn = _LocMean(0.0, np.array([1.0, 100.0]))

    def model():
        numpyro.sample("x", fn, sample_shape=sample_shape)

    params = initialize_model(random.key(0), model, init_strategy=init_to_mean)[0]
    assert params.z["x"].shape == fn.shape(sample_shape)


def test_init_to_value_has_site_shape():
    def model():
        x = numpyro.sample("x", dist.Normal(0.0, np.ones(2)))
        numpyro.sample("y", dist.Normal(x, 1.0))
        numpyro.sample("p", dist.Dirichlet(np.ones(3)))

        def step(carry, _):
            return numpyro.sample("series", dist.Normal(carry, 1.0)), None

        scan(step, jnp.zeros(2), None, length=5)

    values = {"x": 0.0, "p": 1 / 3, "series": jnp.zeros((3, 2))}
    init_strategy = init_to_value(values=values)
    rng_keys = random.split(random.key(0))
    z = initialize_model(rng_keys, model, init_strategy=init_strategy)[0].z
    shapes = {name: value.shape for name, value in z.items()}
    assert shapes == {"x": (2, 2), "y": (2, 2), "p": (2, 2), "series": (2, 5, 2)}
    for value in (z["x"], z["p"], z["series"][:, :3]):
        assert_allclose(value, 0.0, atol=1e-6)
    # `scan` samples the steps after a short series, separately for each chain
    assert (z["series"][0, 3:] != z["series"][1, 3:]).all()


@pytest.mark.parametrize(
    "init_strategy",
    [
        init_to_uniform,
        init_to_value(values={"x": 1.0, "x_repeat": 1.0, "x_batch": 1.0}),
        init_to_value(
            values={
                "x": np.ones(3),
                "x_repeat": np.ones((2, 3)),
                "x_batch": np.ones((4, 3)),
            }
        ),
    ],
    ids=["init_to_uniform", "scalar", "full"],
)
def test_init_value_shape_with_array_bounds(init_strategy):
    def model():
        # the bounds add elements to the values, but not to `fn.shape()`
        support = constraints.greater_than(np.zeros(3))
        numpyro.sample("x", dist.ImproperUniform(support, (), ()))
        numpyro.sample(
            "x_repeat", dist.ImproperUniform(support, (), ()), sample_shape=(2,)
        )
        numpyro.sample("x_batch", dist.ImproperUniform(support, (4, 1), ()))

    info = initialize_model(random.key(0), model, init_strategy=init_strategy)
    shapes = {k: info.model_trace[k]["value"].shape for k in info.param_info.z}
    assert shapes == {"x": (3,), "x_repeat": (2, 3), "x_batch": (4, 3)}


def test_init_shape_check_skips_other_sites():
    def model():
        w = numpyro.param("w", 1.0)
        numpyro.sample("x", dist.Normal(w, np.ones(2)), sample_shape=(3,))
        numpyro.sample("y", dist.Normal(0.0, np.ones(2)))
        numpyro.sample("obs", dist.Normal(0.0, np.ones(4)), obs=np.zeros(4))

    # only unobserved samples are checked, and `None` leaves "y" unchanged
    values = {"w": 2.0, "obs": 0.0, "x": np.zeros((3, 2))}
    z = initialize_model(
        random.key(0), model, init_strategy=lambda site: values.get(site["name"])
    )[0].z
    assert {k: v.shape for k, v in z.items()} == {"x": (3, 2), "y": (2,)}


@pytest.mark.parametrize("value", [np.zeros(5), [0.0] * 5], ids=["numpy", "list"])
def test_init_to_value_full_scan_series(value):
    def model():
        def step(carry, _):
            numpyro.sample("x", dist.Normal(0.0, 1.0))
            return carry, None

        scan(step, None, None, length=5)

    init_strategy = init_to_value(values={"x": value})
    z = initialize_model(random.key(0), model, init_strategy=init_strategy)[0].z
    assert_allclose(z["x"], np.zeros(5))


def test_init_value_larger_than_plate_of_size_one():
    def model():
        with numpyro.plate("N", 1):
            numpyro.sample("x", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="Init value for site 'x'"):
        initialize_model(
            random.key(0), model, init_strategy=init_to_value(values={"x": np.zeros(3)})
        )


@pytest.mark.parametrize("initializer", [find_valid_initial_params, initialize_model])
@pytest.mark.parametrize("in_scan", [False, True])
@pytest.mark.parametrize(
    "init_strategy",
    [
        init_to_value(values={"x": np.zeros(3)}),
        lambda site: 0.0,
        lambda site: np.zeros(1),
        lambda site: np.zeros((2, 1)),
    ],
    ids=["init_to_value", "scalar", "(1,)", "(2, 1)"],
)
def test_wrong_init_shape(initializer, in_scan, init_strategy):
    def model():
        def step(carry, _):
            x = numpyro.sample("x", dist.Normal(0.0, np.ones(2)))
            # a wrong shape can fail here first, without the name of the site
            numpyro.sample("y", dist.Normal(np.ones((5, 2)) @ x, 1.0))
            return carry, None

        scan(step, None, None, length=5) if in_scan else step(None, None)

    with pytest.raises(ValueError, match="Init value for site 'x'"):
        initializer(random.key(0), model, init_strategy=init_strategy)


@pytest.mark.parametrize(
    "init_strategy",
    [
        init_to_feasible(),
        init_to_median(num_samples=2),
        init_to_sample(),
        init_to_uniform(radius=3),
        init_to_value(values={"tau": 0.7}),
        init_to_feasible,
        init_to_mean,
        init_to_median,
        init_to_sample,
        init_to_uniform,
        init_to_value,
    ],
)
def test_initialize_model_change_point(init_strategy):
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

    rng_keys = random.split(random.key(1), 2)
    init_params, _, _, _ = initialize_model(
        rng_keys, model, init_strategy=init_strategy, model_args=(count_data,)
    )
    if isinstance(init_strategy, partial) and init_strategy.func is init_to_value:
        expected = biject_to(constraints.unit_interval).inv(
            init_strategy.keywords.get("values")["tau"]
        )
        assert_allclose(init_params[0]["tau"], jnp.repeat(expected, 2))
    for i in range(2):
        init_params_i, _, _, _ = initialize_model(
            rng_keys[i], model, init_strategy=init_strategy, model_args=(count_data,)
        )
        for name, p in init_params[0].items():
            # Note: the result is equal if we disable fast-math-mode
            assert_allclose(p[i], init_params_i[0][name], atol=1e-6)


@pytest.mark.parametrize(
    "init_strategy",
    [
        init_to_feasible(),
        init_to_median(num_samples=2),
        init_to_sample(),
        init_to_uniform(),
    ],
)
def test_initialize_model_dirichlet_categorical(init_strategy):
    def model(data):
        concentration = jnp.array([1.0, 1.0, 1.0])
        p_latent = numpyro.sample("p_latent", dist.Dirichlet(concentration))
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)
        return p_latent

    true_probs = jnp.array([0.1, 0.6, 0.3])
    data = dist.Categorical(true_probs).sample(random.key(1), (2000,))

    rng_keys = random.split(random.key(1), 2)
    init_params, _, _, _ = initialize_model(
        rng_keys, model, init_strategy=init_strategy, model_args=(data,)
    )
    for i in range(2):
        init_params_i, _, _, _ = initialize_model(
            rng_keys[i], model, init_strategy=init_strategy, model_args=(data,)
        )
        for name, p in init_params[0].items():
            # Note: the result is equal if we disable fast-math-mode
            assert_allclose(p[i], init_params_i[0][name], atol=1e-6)


@pytest.mark.parametrize("event_shape", [(3,), ()])
def test_improper_expand(event_shape):
    def model():
        population = jnp.array([1000.0, 2000.0, 3000.0])
        with numpyro.plate("region", 3):
            d = dist.ImproperUniform(
                support=constraints.interval(0, population),
                batch_shape=(3,),
                event_shape=event_shape,
            )
            incidence = numpyro.sample("incidence", d)
            assert d.log_prob(incidence).shape == (3,)

    model_info = initialize_model(random.key(0), model)
    assert model_info.param_info.z["incidence"].shape == (3,) + event_shape


def test_get_mask_optimization():
    def model():
        with numpyro.handlers.seed(rng_seed=0):
            x = numpyro.sample("x", dist.Normal(0, 1))
            numpyro.sample("y", dist.Normal(x, 1), obs=0.0)
            called.add("model-always")
            if numpyro.get_mask() is not False:
                called.add("model-sometimes")
                numpyro.factor("f", x + 1)

    def guide():
        with numpyro.handlers.seed(rng_seed=1):
            x = numpyro.sample("x", dist.Normal(0, 1))
            called.add("guide-always")
            if numpyro.get_mask() is not False:
                called.add("guide-sometimes")
                numpyro.factor("g", 2 - x)

    called = set()
    trace = handlers.trace(guide).get_trace()
    handlers.replay(model, trace)()
    assert "model-always" in called
    assert "guide-always" in called
    assert "model-sometimes" in called
    assert "guide-sometimes" in called

    called = set()
    with handlers.mask(mask=False):
        trace = handlers.trace(guide).get_trace()
        handlers.replay(model, trace)()
    assert "model-always" in called
    assert "guide-always" in called
    assert "model-sometimes" not in called
    assert "guide-sometimes" not in called

    called = set()
    Predictive(model, guide=guide, num_samples=2, parallel=True)(random.key(2))
    assert "model-always" in called
    assert "guide-always" in called
    assert "model-sometimes" not in called
    assert "guide-sometimes" not in called


def test_predictive_mask_with_infer_discrete_true():
    called = set()

    def model():
        probs = numpyro.sample("probs", dist.Dirichlet(jnp.ones(3)))
        numpyro.sample(
            "z",
            dist.Categorical(probs=probs),
            infer={"enumerate": "parallel"},
        )
        if numpyro.get_mask() is not False:
            called.add("mask-true")
            numpyro.sample("f", dist.Normal(0.0, 1.0), obs=0.0)

    num_samples = 2
    posterior_samples = {
        "probs": jnp.tile(jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3]), (num_samples, 1))
    }
    Predictive(
        model,
        posterior_samples=posterior_samples,
        infer_discrete=True,
        batch_ndims=1,
    )(random.key(0))
    assert "mask-true" in called


def test_predictive_mask_with_infer_discrete_false():
    called = set()

    def model():
        probs = numpyro.sample("probs", dist.Dirichlet(jnp.ones(3)))
        numpyro.sample("z", dist.Categorical(probs=probs))
        if numpyro.get_mask() is not False:
            called.add("mask-true")
            numpyro.sample("f", dist.Normal(0.0, 1.0))

    Predictive(model, num_samples=2, infer_discrete=False)(random.key(0))
    assert "mask-true" not in called


def test_log_likelihood_flax_nn():
    import numpy as np

    import flax.linen as nn
    from jax import random

    from numpyro.contrib.module import random_flax_module

    # Simulate
    rng = np.random.default_rng(99)
    N = 1000

    X = rng.normal(0, 1, size=(N, 1))
    mu = 1 + X @ np.array([0.5])
    y = rng.normal(mu, 0.5)

    # Simple linear layer
    class Linear(nn.Module):
        @nn.compact
        def __call__(self, x):
            return nn.Dense(1, use_bias=True, name="Dense")(x)

    def model(X, y=None):
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))
        priors = {"Dense.bias": dist.Normal(0, 2.5), "Dense.kernel": dist.Normal(0, 1)}
        mlp = random_flax_module(
            "mlp", Linear(), prior=priors, input_shape=(X.shape[1],)
        )
        with numpyro.plate("data", X.shape[0]):
            mu = numpyro.deterministic("mu", mlp(X).squeeze(-1))
            y = numpyro.sample("y", dist.Normal(mu, sigma), obs=y)

    # Fit model
    kernel = NUTS(model, target_accept_prob=0.95)
    mcmc = MCMC(kernel, num_warmup=100, num_samples=100, num_chains=1)
    mcmc.run(random.key(0), X=X, y=y)

    # run log likelihood
    numpyro.infer.util.log_likelihood(model, mcmc.get_samples(), X=X, y=y)


@pytest.mark.parametrize("initializer", [find_valid_initial_params, initialize_model])
@pytest.mark.parametrize("kind", ["function", "callable"])
def test_per_site_init_strategy(initializer, kind):
    def model():
        numpyro.sample("x", dist.Normal())
        numpyro.sample("y", dist.Normal())

    def strategy(site):
        return 3.0 if site["name"] == "x" else 7.0

    class Strategy:
        def __call__(self, site):
            return strategy(site)

    strategies = {
        "function": strategy,
        "callable": Strategy(),
    }
    info = initializer(random.key(9), model, init_strategy=strategies[kind])[0]
    assert_allclose(info[0]["x"], 3.0)
    assert_allclose(info[0]["y"], 7.0)


def test_init_strategy_zero_argument_factory():
    def model():
        numpyro.sample("x", dist.Normal())

    info = initialize_model(
        random.key(0), model, init_strategy=lambda: lambda site: 0.0
    )
    assert_allclose(info[0][0]["x"], 0.0)


def test_init_strategy_factory_must_return_callable():
    def model():
        numpyro.sample("x", dist.Normal())

    with pytest.raises(TypeError, match=r"per-site function f\(site\)"):
        initialize_model(random.key(0), model, init_strategy=lambda: 3.0)


def test_init_strategy_body_type_error():
    calls = []

    def model():
        numpyro.sample("x", dist.Normal())

    def strategy(site):
        calls.append(site["name"])
        raise TypeError("initialization body error")

    with pytest.raises(TypeError, match="^initialization body error$"):
        initialize_model(random.key(0), model, init_strategy=strategy)
    assert calls == ["x"]


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649 lazy annotations")
@pytest.mark.parametrize("kind", ["factory", "per_site"])
def test_init_strategy_unresolved_annotation(kind):
    def model():
        numpyro.sample("x", dist.Normal())

    def factory(site: UndefinedSite = None):  # noqa: F821
        if site is None:
            return partial(factory)
        return 0.0

    def per_site(site: typing.Nope):
        return 0.0

    strategy = factory if kind == "factory" else per_site
    info = initialize_model(random.key(0), model, init_strategy=strategy)
    assert_allclose(info[0][0]["x"], 0.0)


def test_init_to_value_without_values():
    def model():
        numpyro.sample("x", dist.Normal())

    info = initialize_model(random.key(0), model, init_strategy=partial(init_to_value))
    # no values given: defers to init_to_uniform(radius=2) in unconstrained space
    assert jnp.abs(info.param_info.z["x"]) < 2


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("batch_shape", [(0,), (0, 3)])
def test_predictive_empty_batch(parallel, batch_shape):
    def model():
        m = numpyro.sample("m", dist.Normal())
        numpyro.sample("y", dist.Normal(m))

    samples = {"m": jnp.zeros(batch_shape)}
    pred = Predictive(model, samples, parallel=parallel)(random.key(0))
    assert pred["y"].shape == batch_shape


def _multi_chain_init_model(y=None):
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    # the support of this site depends on another site
    upper = numpyro.sample("upper", dist.Uniform(0.0, scale))
    with numpyro.plate("N", 2):
        x = numpyro.sample("x", dist.Normal(upper, scale))
    numpyro.deterministic("total", x.sum())
    numpyro.sample("obs", dist.Normal(x.sum(), 1.0), obs=y)


@pytest.mark.parametrize("num_chains", [1, 3])
def test_init_params_from_values(num_chains):
    batch = () if num_chains == 1 else (num_chains,)
    rng = np.random.default_rng(0)
    scale = rng.uniform(1.0, 2.0, size=batch)
    values = {"scale": scale, "x": rng.normal(size=batch + (2,))}
    z = init_params_from_values(
        random.key(0),
        _multi_chain_init_model,
        values,
        num_chains=num_chains,
        model_args=(1.0,),
    )
    assert {k: v.shape for k, v in z.items()} == {
        "scale": batch,
        "upper": batch,
        "x": batch + (2,),
    }

    constrain = partial(constrain_fn, _multi_chain_init_model, (1.0,), {})
    actual = constrain(z) if num_chains == 1 else jax.vmap(constrain)(z)
    assert_allclose(actual["scale"], values["scale"], rtol=1e-5)
    assert_allclose(actual["x"], values["x"], rtol=1e-5)
    assert np.all((actual["upper"] > 0) & (actual["upper"] < scale))
    if num_chains > 1:
        # the site without a value has an independent draw for each chain
        assert len(np.unique(z["upper"])) == num_chains


@pytest.mark.parametrize(
    "values, match",
    [
        ({"scale": np.ones(2)}, "leading dimension must be `num_chains` = 3"),
        ({"scale": np.ones((3, 1))}, r"'scale' has shape \(1,\) per chain"),
        ({"scael": np.ones(3)}, "scael.*not continuous latent sites"),
    ],
)
def test_init_params_from_values_errors(values, match):
    with pytest.raises(ValueError, match=match):
        init_params_from_values(
            random.key(0),
            _multi_chain_init_model,
            values,
            num_chains=3,
            model_args=(1.0,),
        )


def test_init_params_from_values_invalid_chain():
    # the invalid value is an invalid parameter of another site
    values = {"scale": np.array([1.0, -1.0, 2.0])}
    with pytest.raises(RuntimeError, match="for chain 1.*invalid scale parameter"):
        init_params_from_values(
            random.key(0),
            _multi_chain_init_model,
            values,
            num_chains=3,
            model_args=(1.0,),
        )

    # the potential energy is finite at x = 0, but its gradient is NaN
    def model():
        x = numpyro.sample("x", dist.Normal(0.0, 1.0))
        numpyro.factor("f", -jnp.sqrt(x**2))

    values = {"x": np.array([1.0, 0.0])}
    with pytest.raises(RuntimeError, match="for chain 1"):
        init_params_from_values(random.key(0), model, values, num_chains=2)
