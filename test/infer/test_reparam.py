# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.stats import ks_2samp, t as student_t

from jax import jacobian, jit, lax, random
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.distributions.hmm import GaussianHMM, IndependentHMM, LinearHMM
from numpyro.distributions.transforms import AffineTransform, ExpTransform
import numpyro.handlers as handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDiagonalNormal, AutoIAFNormal, AutoNormal
from numpyro.infer.reparam import (
    CircularReparam,
    DiscreteCosineReparam,
    ExplicitReparam,
    HaarReparam,
    LatentStableReparam,
    LinearHMMReparam,
    LocScaleReparam,
    NeuTraReparam,
    ProjectedNormalReparam,
    StableReparam,
    StudentTReparam,
    SymmetricStableReparam,
    TransformReparam,
)
from numpyro.infer.util import initialize_model, log_density
from numpyro.optim import Adam


# Test helper to extract a few central moments from samples.
def get_moments(x):
    m1 = jnp.mean(x, axis=0)
    x = x - m1
    xx = x * x
    xxx = x * xx
    xxxx = xx * xx
    m2 = jnp.mean(xx, axis=0)
    m3 = jnp.mean(xxx, axis=0) / m2**1.5
    m4 = jnp.mean(xxxx, axis=0) / m2**2
    return jnp.stack([m1, m2, m3, m4])


# Helper functions to get central circular moments
def mean_vector(x, m, n):
    s = jnp.mean(jnp.sin(n * (x - m)), axis=0)
    c = jnp.mean(jnp.cos(n * (x - m)), axis=0)
    return s, c


def circular_moment(x, n):
    m = jnp.arctan2(*mean_vector(x, 0.0, n))  # circular mean
    s, c = mean_vector(x, m, n)
    # direction = jnp.arctan2(s, c)
    length = jnp.hypot(s, c)
    return length
    # return jnp.array([direction, length])


def get_circular_moments(x):
    return jnp.stack([circular_moment(x, i) for i in range(1, 3)])


def test_syntax():
    loc = np.random.uniform(-1.0, 1.0, ())
    scale = np.random.uniform(0.5, 1.5, ())
    data = np.random.uniform(-1.0, 1.0, ())
    config = {"x": LocScaleReparam(), "y": LocScaleReparam()}

    def model():
        x = numpyro.sample("x", dist.Normal(loc, scale))
        y = numpyro.sample("y", dist.Normal(x, scale))
        numpyro.sample("z", dist.Normal(y, scale), obs=data)

    # Context manager syntax.
    seed = numpyro.handlers.seed(rng_seed=0)
    trace = numpyro.handlers.trace()
    reparam = numpyro.handlers.reparam(config=config)
    with reparam, trace, seed:
        model()
    tr1 = trace.trace

    # Eager function syntax.
    seed = numpyro.handlers.seed(model, rng_seed=0)
    trace = numpyro.handlers.trace(seed)
    reparam = numpyro.handlers.reparam(trace, config=config)
    reparam()
    tr2 = trace.trace

    # Partial function syntax.
    seed = numpyro.handlers.seed(rng_seed=0)
    trace = numpyro.handlers.trace()
    reparam = numpyro.handlers.reparam(config=config)
    m = model
    m = seed(m)
    m = trace(m)
    m = reparam(m)
    m()
    tr3 = trace.trace

    # Decorator syntax.
    seed = numpyro.handlers.seed(rng_seed=0)
    trace = numpyro.handlers.trace()
    reparam = numpyro.handlers.reparam(config=config)

    @reparam
    @trace
    @seed
    def m():
        return model()

    m()
    tr4 = trace.trace

    assert tr1.keys() == tr2.keys() == tr3.keys() == tr4.keys()


@pytest.mark.parametrize(
    "batch_shape,base_batch_shape",
    [((), ()), ((4,), (4,)), ((2, 3), (2, 3)), ((2, 3), ())],
    ids=str,
)
@pytest.mark.parametrize("event_shape", [(), (5,)], ids=str)
def test_log_normal(batch_shape, base_batch_shape, event_shape):
    shape = batch_shape + event_shape
    base_shape = base_batch_shape + event_shape
    loc = np.random.rand(*base_shape) * 2 - 1
    scale = np.random.rand(*base_shape) + 0.5

    def model():
        fn = dist.TransformedDistribution(
            dist.Normal(jnp.zeros_like(loc), jnp.ones_like(scale)),
            [AffineTransform(loc, scale), ExpTransform()],
        ).expand(shape)
        if event_shape:
            fn = fn.to_event(len(event_shape)).expand_by([100000])
        with numpyro.plate_stack("plates", batch_shape):
            with numpyro.plate("particles", 100000):
                return numpyro.sample("x", fn)

    with handlers.trace() as tr:
        value = handlers.seed(model, 0)()
    expected_moments = get_moments(jnp.log(value))

    with numpyro.handlers.reparam(config={"x": TransformReparam()}):
        with handlers.trace() as tr:
            value = handlers.seed(model, 0)()
    assert tr["x"]["type"] == "deterministic"
    actual_moments = get_moments(jnp.log(value))
    assert_allclose(actual_moments, expected_moments, atol=0.05, rtol=0.01)


def neals_funnel(dim):
    y = numpyro.sample("y", dist.Normal(0, 3))
    with numpyro.plate("D", dim):
        numpyro.sample("x", dist.Normal(0, jnp.exp(y / 2)))


def dirichlet_categorical(data):
    concentration = jnp.array([1.0, 1.0, 1.0])
    p_latent = numpyro.sample("p", dist.Dirichlet(concentration))
    with numpyro.plate("N", data.shape[0] if data is not None else 10):
        numpyro.sample("obs", dist.Categorical(p_latent), obs=data)
    return p_latent


def plated_first_site(dim):
    # the first latent site is inside a plate
    with numpyro.plate("D", dim):
        x = numpyro.sample("x", dist.Gamma(2.0, 1.0))
    numpyro.sample("y", dist.Normal(x.sum(), 1.0))


def test_neals_funnel_smoke():
    dim = 10

    guide = AutoIAFNormal(neals_funnel)
    svi = SVI(neals_funnel, guide, Adam(1e-10), Trace_ELBO())
    svi_state = svi.init(random.key(0), dim)

    def body_fn(i, val):
        svi_state, loss = svi.update(val, dim)
        return svi_state

    svi_state = lax.fori_loop(0, 1000, body_fn, svi_state)
    params = svi.get_params(svi_state)

    neutra = NeuTraReparam(guide, params)
    model = neutra.reparam(neals_funnel)
    nuts = NUTS(model)
    mcmc = MCMC(nuts, num_warmup=50, num_samples=50)
    mcmc.run(random.key(1), dim)
    samples = mcmc.get_samples()
    transformed_samples = neutra.transform_sample(samples["auto_shared_latent"])
    assert "x" in transformed_samples
    assert "y" in transformed_samples


@pytest.mark.parametrize(
    "model, kwargs",
    [
        (neals_funnel, {"dim": 10}),
        (dirichlet_categorical, {"data": np.ones(10, dtype=np.int32)}),
        (plated_first_site, {"dim": 3}),
    ],
)
def test_reparam_log_joint(model, kwargs):
    guide = AutoIAFNormal(model)
    svi = SVI(model, guide, Adam(1e-10), Trace_ELBO(), **kwargs)
    svi_state = svi.init(random.key(0))
    params = svi.get_params(svi_state)
    neutra = NeuTraReparam(guide, params)
    reparam_model = neutra.reparam(model)
    _, pe_fn, _, _ = initialize_model(random.key(1), model, model_kwargs=kwargs)
    init_params, pe_fn_neutra, _, _ = initialize_model(
        random.key(2), reparam_model, model_kwargs=kwargs
    )
    latent_x = list(init_params[0].values())[0]
    pe_transformed = pe_fn_neutra(init_params[0])
    latent_y = neutra.transform(latent_x)
    log_det_jacobian = neutra.transform.log_abs_det_jacobian(latent_x, latent_y)
    pe = pe_fn(guide._unpack_latent(latent_y))
    assert_allclose(pe_transformed, pe - log_det_jacobian, rtol=2e-7)


def test_neutra_reparam_unobserved_model():
    model = dirichlet_categorical
    data = jnp.ones(10, dtype=jnp.int32)
    guide = AutoIAFNormal(model)
    svi = SVI(model, guide, Adam(1e-3), Trace_ELBO())
    svi_state = svi.init(random.key(0), data)
    params = svi.get_params(svi_state)
    neutra = NeuTraReparam(guide, params)
    reparam_model = neutra.reparam(model)
    with handlers.seed(rng_seed=0):
        reparam_model(data=None)


def test_neutra_reparam_with_plate():
    def model():
        with numpyro.plate("N", 3, dim=-1):
            x = numpyro.sample("x", dist.Normal(0, 1))
        assert x.shape == (3,)

    guide = AutoDiagonalNormal(model)
    svi = SVI(model, guide, Adam(1e-3), Trace_ELBO())
    svi_state = svi.init(random.key(0))
    params = svi.get_params(svi_state)
    neutra = NeuTraReparam(guide, params)
    reparam_model = neutra.reparam(model)
    with handlers.seed(rng_seed=0):
        reparam_model()


@pytest.mark.parametrize("shape", [(), (4,), (3, 2)], ids=str)
@pytest.mark.parametrize("centered", [0.0, 0.6, 1.0, None])
@pytest.mark.parametrize("dist_type", ["Normal", "StudentT"])
@pytest.mark.parametrize("event_dim", [0, 1])
def test_loc_scale(dist_type, centered, shape, event_dim):
    loc = np.random.uniform(-1.0, 1.0, shape)
    scale = np.random.uniform(0.5, 1.5, shape)
    event_dim = min(event_dim, len(shape))
    if event_dim == 1 and centered is not None:
        centered = jnp.broadcast_to(centered, shape[-event_dim:])

    def model(loc, scale):
        with numpyro.plate_stack("plates", shape[: len(shape) - event_dim]):
            with numpyro.plate("particles", 10000):
                if "dist_type" == "Normal":
                    numpyro.sample("x", dist.Normal(loc, scale).to_event(event_dim))
                else:
                    numpyro.sample(
                        "x", dist.StudentT(10.0, loc, scale).to_event(event_dim)
                    )

    def get_expected_probe(loc, scale):
        with numpyro.handlers.trace() as trace:
            with numpyro.handlers.seed(rng_seed=0):
                model(loc, scale)
        return get_moments(trace["x"]["value"])

    if "dist_type" == "Normal":
        reparam = LocScaleReparam(centered)
    else:
        reparam = LocScaleReparam(centered, shape_params=["df"])

    def get_actual_probe(loc, scale):
        with numpyro.handlers.trace() as trace:
            with numpyro.handlers.seed(rng_seed=0):
                with numpyro.handlers.reparam(config={"x": reparam}):
                    model(loc, scale)
        return get_moments(trace["x"]["value"])

    expected_probe = get_expected_probe(loc, scale)
    actual_probe = get_actual_probe(loc, scale)
    assert_allclose(actual_probe, expected_probe, atol=0.1)

    expected_grad = jacobian(get_expected_probe, argnums=(0, 1))(loc, scale)
    actual_grad = jacobian(get_actual_probe, argnums=(0, 1))(loc, scale)
    assert_allclose(actual_grad[0], expected_grad[0], atol=0.05)  # loc grad
    assert_allclose(actual_grad[1], expected_grad[1], atol=0.05)  # scale grad


@pytest.mark.parametrize("centered", [-0.3, 10.0, np.array([0.1, -2.0])])
def test_loc_scale_centered_invalid(centered):
    N = 10
    loc = np.random.uniform(-1.0, 1.0, size=(N, 2))
    scale = np.random.uniform(0.5, 1.5, size=(N, 2))

    def model(loc, scale):
        with numpyro.plate("particles", N):
            numpyro.sample("x", dist.Normal(loc, scale).to_event(1))

    with pytest.raises(ValueError, match=".*does not satisfy.*"):
        with handlers.reparam(config=LocScaleReparam(centered)):
            with handlers.seed(rng_seed=10):
                model(loc, scale)


@pytest.mark.parametrize("shape", [(), (4,), (3, 2)], ids=str)
@pytest.mark.parametrize("dim", [2, 3, 4])
def test_projected_normal(shape, dim):
    def model(concentration):
        with numpyro.plate_stack("plates", shape):
            with numpyro.plate("particles", 10000):
                numpyro.sample("x", dist.ProjectedNormal(concentration))

    def get_expected_probe(concentration):
        with numpyro.handlers.trace() as trace:
            with numpyro.handlers.seed(rng_seed=0):
                model(concentration)
        return get_moments(trace["x"]["value"])

    def get_actual_probe(concentration):
        with numpyro.handlers.trace() as trace:
            with numpyro.handlers.seed(rng_seed=0):
                reparam = ProjectedNormalReparam()
                with numpyro.handlers.reparam(config={"x": reparam}):
                    model(concentration)
        return get_moments(trace["x"]["value"])

    concentration = np.random.normal(shape + (dim,))
    expected_probe = get_expected_probe(concentration)
    actual_probe = get_actual_probe(concentration)
    assert_allclose(actual_probe, expected_probe, atol=0.1)

    expected_grad = jacobian(get_expected_probe)(concentration)
    actual_grad = jacobian(get_actual_probe)(concentration)
    assert_allclose(actual_grad, expected_grad, atol=0.05)


@pytest.mark.parametrize("shape", [(), (4,), (3, 2)], ids=str)
def test_circular(shape):
    # Define two models which should return the same distributions
    # This model is the expected distribution
    def model_exp(loc, concentration):
        with numpyro.plate_stack("plates", shape):
            with numpyro.plate("particles", 10000):
                numpyro.sample("x", dist.VonMises(loc, concentration))

    # This model is for inference
    reparam = CircularReparam()

    @numpyro.handlers.reparam(config={"x": reparam})
    def model_act(loc, concentration):
        numpyro.sample("x", dist.VonMises(loc, concentration))

    def get_expected_probe(loc, concentration):
        with numpyro.handlers.trace() as trace:
            with numpyro.handlers.seed(rng_seed=0):
                model_exp(loc, concentration)
        return get_circular_moments(trace["x"]["value"])

    def get_actual_probe(loc, concentration):
        kernel = NUTS(model_act, dense_mass=True)
        mcmc = MCMC(kernel, num_warmup=1000, num_samples=10000, num_chains=1)
        mcmc.run(random.key(0), loc, concentration)
        samples = mcmc.get_samples()
        return get_circular_moments(samples["x"])

    loc = np.random.uniform(-np.pi, np.pi, shape)
    concentration = np.random.lognormal(1.0, 1.0, shape)
    expected_probe = get_expected_probe(loc, concentration)
    actual_probe = get_actual_probe(loc, concentration)

    assert_allclose(actual_probe, expected_probe, atol=0.1)


def test_circular_reparam_no_observe():
    def model():
        numpyro.sample("x", dist.VonMises(0, 1), obs=0.5)

    with numpyro.handlers.seed(rng_seed=0):
        with numpyro.handlers.reparam(config={"x": CircularReparam()}):
            with pytest.raises(AssertionError, match="not support observe"):
                model()


_unconstrain_reparam = numpyro.infer.util._unconstrain_reparam


def test_unconstrained_reparam_subsample():
    def model():
        with numpyro.plate("N", 10, 2):
            numpyro.sample("x", dist.HalfNormal(1))

    params = {"x": 3.0}
    substituted_model = handlers.substitute(
        handlers.seed(model, rng_seed=0),
        substitute_fn=partial(_unconstrain_reparam, params),
    )
    log_det_site = handlers.trace(substituted_model).get_trace()["_x_log_det"]
    assert log_det_site["scale"] == 5.0


def test_unconstrained_reparam_scale():
    def model():
        with handlers.scale(scale=5.0):
            numpyro.sample("x", dist.HalfNormal(1))

    params = {"x": 3.0}
    substituted_model = handlers.substitute(
        handlers.seed(model, rng_seed=0),
        substitute_fn=partial(_unconstrain_reparam, params),
    )
    log_det_site = handlers.trace(substituted_model).get_trace()["_x_log_det"]
    assert log_det_site["scale"] == 5.0


def test_loc_scale_reparam_raise_for_log_normal():
    def model():
        numpyro.sample("x", dist.LogNormal(0, 1))

    reparam_model = handlers.reparam(model, config={"x": LocScaleReparam(0)})
    with pytest.raises(ValueError, match="LocScaleReparam.*"):
        handlers.seed(reparam_model, rng_seed=0)()


def test_explicit_reparam():
    def model():
        numpyro.sample("x", dist.Gamma(4, 4))

    reparam = ExplicitReparam(dist.transforms.SoftplusTransform().inv)
    reparametrized = handlers.reparam(model, {"x": reparam})
    kernel = NUTS(model=reparametrized)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=1)
    mcmc.run(random.key(2))
    samples = mcmc.get_samples()
    assert abs(samples["x"].mean() - 1) < 0.1


# (reparam class, kwargs, auxiliary-site suffix) for the time reparameterizers.
TIME_REPARAMS = [
    (HaarReparam, {}, "haar"),
    (HaarReparam, {"flip": True}, "haar"),
    (DiscreteCosineReparam, {}, "dct"),
    (DiscreteCosineReparam, {"smooth": 1.0}, "dct"),
]


@pytest.mark.parametrize("T", [6, 7], ids=["even", "odd"])
@pytest.mark.parametrize("reparam_cls, kwargs, suffix", TIME_REPARAMS)
def test_time_reparam_moments(reparam_cls, kwargs, suffix, T):
    loc = np.linspace(-1.0, 1.0, T)
    scale = np.linspace(0.5, 1.5, T)

    def model():
        with numpyro.plate("particles", 100000):
            return numpyro.sample("x", dist.Normal(loc, scale).to_event(1))

    value = handlers.seed(model, 0)()
    expected_moments = get_moments(value)

    reparam = reparam_cls(**kwargs)
    with numpyro.handlers.reparam(config={"x": reparam}):
        with handlers.trace() as tr:
            value = handlers.seed(model, 0)()
    # The original site becomes deterministic and an auxiliary site is added.
    assert tr["x"]["type"] == "deterministic"
    assert tr[f"x_{suffix}"]["type"] == "sample"
    actual_moments = get_moments(value)
    assert_allclose(actual_moments, expected_moments, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("reparam_cls, kwargs, suffix", TIME_REPARAMS)
def test_time_reparam_log_joint(reparam_cls, kwargs, suffix):
    T = 8

    def model():
        numpyro.sample("x", dist.Normal(0.0, 1.0).expand([T]).to_event(1))

    reparam = reparam_cls(**kwargs)
    reparam_model = handlers.reparam(model, config={"x": reparam})
    aux = random.normal(random.key(1), (T,))

    # Log density of the reparameterized model at the auxiliary value.
    log_prob_reparam, _ = log_density(reparam_model, (), {}, {f"x_{suffix}": aux})

    # Recover the latent value and evaluate the original model density.
    with handlers.trace() as tr, handlers.substitute(data={f"x_{suffix}": aux}):
        handlers.seed(reparam_model, 0)()
    x_value = tr["x"]["value"]
    log_prob_original, _ = log_density(model, (), {}, {"x": x_value})

    # The transform has unit Jacobian, so the log density is unchanged.
    assert_allclose(log_prob_reparam, log_prob_original, atol=1e-4)


@pytest.mark.parametrize("reparam_cls", [HaarReparam, DiscreteCosineReparam])
def test_time_reparam_nuts_smoke(reparam_cls):
    T = 10
    data = np.linspace(-1.0, 1.0, T)

    def model(data):
        x = numpyro.sample("x", dist.Normal(0.0, 1.0).expand([T]).to_event(1))
        numpyro.sample("obs", dist.Normal(x, 0.5).to_event(1), obs=data)

    reparam_model = handlers.reparam(model, config={"x": reparam_cls()})
    mcmc = MCMC(
        NUTS(reparam_model),
        num_warmup=200,
        num_samples=200,
        num_chains=1,
        progress_bar=False,
    )
    mcmc.run(random.key(0), data=data)
    samples = mcmc.get_samples()["x"]
    assert samples.shape == (200, T)
    # Conjugate posterior mean is data * (1 / 0.25) / (1 + 1 / 0.25) = 0.8 * data.
    assert_allclose(samples.mean(0), 0.8 * data, atol=0.3)


def test_time_reparam_does_not_support_obs():
    def model():
        numpyro.sample(
            "x", dist.Normal(0.0, 1.0).expand([4]).to_event(1), obs=jnp.zeros(4)
        )

    reparam_model = handlers.reparam(model, config={"x": HaarReparam()})
    with pytest.raises(AssertionError):
        handlers.seed(reparam_model, 0)()


@pytest.mark.parametrize("reparam_cls", [HaarReparam, DiscreteCosineReparam])
def test_time_reparam_event_dim_2(reparam_cls):
    # Reparameterize along the time axis (dim=-2) of a (T, K) latent.
    T, K = 8, 3
    data = np.random.RandomState(0).randn(T, K)

    def model(data):
        x = numpyro.sample("x", dist.Normal(0.0, 1.0).expand([T, K]).to_event(2))
        numpyro.sample("obs", dist.Normal(x, 0.5).to_event(2), obs=data)

    reparam_model = handlers.reparam(model, config={"x": reparam_cls(dim=-2)})
    mcmc = MCMC(
        NUTS(reparam_model),
        num_warmup=200,
        num_samples=200,
        num_chains=1,
        progress_bar=False,
    )
    mcmc.run(random.key(0), data=data)
    samples = mcmc.get_samples()["x"]
    assert samples.shape == (200, T, K)
    assert_allclose(samples.mean(0), 0.8 * data, atol=0.4)


@pytest.mark.parametrize("reparam_cls, kwargs, suffix", TIME_REPARAMS)
def test_time_reparam_positive_support(reparam_cls, kwargs, suffix):
    # A positive-support latent is reparameterized in the unconstrained (log)
    # space via biject_to(support).inv; the recovered value stays positive and
    # the posterior matches the un-reparameterized model.
    T = 8
    data = np.abs(np.random.RandomState(1).randn(T)) + 0.5

    def model(data):
        x = numpyro.sample("x", dist.LogNormal(0.0, 1.0).expand([T]).to_event(1))
        numpyro.sample("obs", dist.Normal(x, 0.3).to_event(1), obs=data)

    # The auxiliary site lives in unconstrained space and x stays positive.
    reparam = reparam_cls(**kwargs)
    with handlers.trace() as tr:
        handlers.seed(handlers.reparam(model, config={"x": reparam}), 0)(data)
    assert tr["x"]["type"] == "deterministic"
    assert (tr["x"]["value"] > 0).all()
    assert tr[f"x_{suffix}"]["fn"].support == constraints.independent(
        constraints.real, 1
    )

    def run(config):
        m = handlers.reparam(model, config=config) if config else model
        mcmc = MCMC(
            NUTS(m), num_warmup=400, num_samples=400, num_chains=1, progress_bar=False
        )
        mcmc.run(random.key(0), data=data)
        return mcmc.get_samples()["x"].mean(0)

    assert_allclose(run({"x": reparam}), run({}), atol=0.15)


def test_loc_scale_traced_centered():
    @jit
    def f(centered):
        reparam = LocScaleReparam(centered)
        return reparam.centered

    assert f(jnp.array(0.5)) == 0.5


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)], ids=str)
@pytest.mark.parametrize("event_shape", [(), (5,)], ids=str)
def test_studentt_reparam_moments(batch_shape, event_shape):
    df = 5.0
    shape = batch_shape + event_shape
    event_dim = len(event_shape)
    size = int(np.prod(shape))
    loc = np.linspace(-1.0, 1.0, size).reshape(shape)
    scale = np.linspace(0.5, 1.5, size).reshape(shape)

    def model():
        with numpyro.plate_stack("plates", batch_shape):
            with numpyro.plate("particles", 20000):
                numpyro.sample("x", dist.StudentT(df, loc, scale).to_event(event_dim))

    with handlers.reparam(config={"x": StudentTReparam()}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    assert tr["x"]["fn"].batch_shape == (20000,) + batch_shape
    assert tr["x_gamma"]["type"] == "sample"
    value = tr["x"]["value"]
    expected = dist.StudentT(df, loc, scale)
    assert_allclose(value.mean(0), expected.mean, atol=0.05)
    assert_allclose(value.var(0), expected.variance, rtol=0.1)


@pytest.mark.parametrize("df", [0.5, 1.5, 3.0])
def test_studentt_reparam_quantiles(df):
    # Moments do not exist for df <= 2, so compare the median and the
    # interquartile range against the exact quantile function.
    loc = np.linspace(-1.0, 1.0, 4)
    scale = np.linspace(0.5, 1.5, 4)

    def model():
        with numpyro.plate("particles", 20000):
            numpyro.sample("x", dist.StudentT(df, loc, scale).to_event(1))

    with handlers.reparam(config={"x": StudentTReparam()}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    q = jnp.quantile(tr["x"]["value"], jnp.array([0.25, 0.5, 0.75]), axis=0)
    expected = student_t.ppf([[0.25], [0.5], [0.75]], df, loc, scale)
    assert_allclose(q[1], expected[1], atol=0.05)
    assert_allclose(q[2] - q[0], expected[2] - expected[0], rtol=0.1)


def test_studentt_reparam_observed_site():
    def model(data):
        numpyro.sample("x", dist.StudentT(3.0, 0.0, 1.0), obs=data)

    with handlers.reparam(config={"x": StudentTReparam()}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)(jnp.array(0.5))
    assert tr["x"]["is_observed"] and isinstance(tr["x"]["fn"], dist.Normal)


def _components(T, n, m, key, noise="normal"):
    ks = random.split(key, 2)
    A = jnp.broadcast_to(0.8 * jnp.eye(n), (T, n, n))
    H = random.normal(ks[0], (T, m, n))
    init = dist.Normal(jnp.zeros(n), 1.0).to_event(1)
    if noise == "normal":
        trans = dist.Normal(jnp.zeros((T, n)), 0.5).to_event(1)
    else:
        trans = dist.StudentT(4.0, jnp.zeros((T, n)), 0.5).to_event(1)
    obs = dist.Normal(jnp.zeros((T, m)), 0.3).to_event(1)
    return init, A, trans, H, obs


def test_linear_hmm_reparam_gaussian_components_match_gaussian_hmm():
    T, n, m = 5, 2, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0))
    data = GaussianHMM(init, A, trans, H, obs).sample(random.key(1))

    def model(data):
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs), obs=data)

    with handlers.reparam(config={"x": LinearHMMReparam()}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)(data)
    assert isinstance(tr["x"]["fn"], GaussianHMM)
    assert_allclose(
        tr["x"]["fn"].log_prob(data),
        GaussianHMM(init, A, trans, H, obs).log_prob(data),
        rtol=1e-5,
    )


def test_linear_hmm_reparam_rejects_value_returning_sub_reparam():
    T, n, m = 3, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0))

    def model():
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs))

    with pytest.raises(ValueError, match="x_trans must not return a value"):
        with handlers.reparam(
            config={"x": LinearHMMReparam(trans=LocScaleReparam(0.0))}
        ):
            handlers.seed(model, 0)()


def test_linear_hmm_reparam_rejects_non_gaussian_noise():
    T, n, m = 3, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0), noise="student")

    def model():
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs))

    with pytest.raises(ValueError, match=r"x_trans must be .*got StudentT"):
        with handlers.reparam(config={"x": LinearHMMReparam()}):
            handlers.seed(model, 0)()


def test_linear_hmm_reparam_student_t_nuts_smoke():
    T, n, m = 20, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0), noise="student")
    data = LinearHMM(init, A, trans, H, obs).sample(random.key(1))

    def model(data):
        scale = numpyro.sample("scale", dist.LogNormal(0.0, 0.5))
        trans_dist = dist.StudentT(4.0, jnp.zeros((T, n)), scale).to_event(1)
        numpyro.sample("x", LinearHMM(init, A, trans_dist, H, obs), obs=data)

    reparam_model = handlers.reparam(
        model, config={"x": LinearHMMReparam(trans=StudentTReparam())}
    )
    mcmc = MCMC(
        NUTS(reparam_model), num_warmup=200, num_samples=200, progress_bar=False
    )
    mcmc.run(random.key(2), data)
    samples = mcmc.get_samples()
    assert samples["x_trans_gamma"].shape == (200, T, n)
    assert jnp.isfinite(samples["scale"]).all()
    # Measured posterior mean of scale on this data: 0.52 with posterior sd 0.15
    # (MCSE 0.010, truth 0.5); the prior mean is exp(0.125) = 1.13, so a wrong
    # likelihood that ignores the data drifts outside this band.
    assert 0.3 < float(samples["scale"].mean()) < 0.7


def test_linear_hmm_reparam_transforms_and_independent():
    T, n, m = 4, 1, 3
    A = jnp.broadcast_to(jnp.eye(n), (m, T, n, n))
    H = jnp.ones((m, T, 1, n))
    init = dist.Normal(jnp.zeros((m, n)), 1.0).to_event(1)
    trans = dist.StudentT(4.0, jnp.zeros((m, T, n)), 0.5).to_event(1)
    obs = dist.LogNormal(jnp.zeros((m, T, 1)), 0.3).to_event(1)
    base = LinearHMM(init, A, trans, H, obs)
    hmm = IndependentHMM(base)
    assert hmm.event_shape == (T, m)
    data = hmm.sample(random.key(0))

    def model(data):
        numpyro.sample("x", hmm, obs=data)

    with handlers.reparam(config={"x": LinearHMMReparam(trans=StudentTReparam())}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)(data)
    fn = tr["x"]["fn"]
    assert isinstance(fn, IndependentHMM)
    assert isinstance(fn.base_dist, dist.TransformedDistribution)
    assert isinstance(fn.base_dist.base_dist, GaussianHMM)
    assert jnp.isfinite(fn.log_prob(data))
    assert tr["x_trans_gamma"]["value"].shape == (m, T, n)


@pytest.mark.parametrize("shape", [(), (4,), (2, 3)], ids=str)
def test_linear_hmm_reparam_independent_hmm_shape(shape):
    T, n, m = 5, 1, 3
    A = jnp.broadcast_to(jnp.eye(n), shape + (m, T, n, n))
    H = jnp.ones(shape + (m, T, 1, n))
    init = dist.StudentT(4.0, jnp.zeros(shape + (m, n)), 1.0).to_event(1)
    trans = dist.StudentT(4.0, jnp.zeros(shape + (m, T, n)), 0.5).to_event(1)
    obs = dist.Normal(jnp.zeros(shape + (m, T, 1)), 0.3).to_event(1)
    hmm = IndependentHMM(LinearHMM(init, A, trans, H, obs))
    assert hmm.batch_shape == shape and hmm.event_shape == (T, m)

    def model():
        with numpyro.plate_stack("plates", shape):
            numpyro.sample("x", hmm)

    reparam = LinearHMMReparam(init=StudentTReparam(), trans=StudentTReparam())
    with handlers.reparam(config={"x": reparam}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    assert tr["x_init_gamma"]["value"].shape == shape + (m, n)
    assert tr["x_trans_gamma"]["value"].shape == shape + (m, T, n)
    fn = tr["x"]["fn"]
    assert isinstance(fn, IndependentHMM)
    assert isinstance(fn.base_dist, GaussianHMM)
    assert fn.batch_shape == shape and fn.event_shape == (T, m)
    assert fn.log_prob(tr["x"]["value"]).shape == shape


def _student_components(T, n, m):
    A = jnp.broadcast_to(0.8 * jnp.eye(n), (T, n, n))
    H = jnp.ones((T, m, n))
    init = dist.StudentT(4.0, jnp.zeros(n), 1.0).to_event(1)
    trans = dist.StudentT(4.0, jnp.zeros((T, n)), 0.5).to_event(1)
    obs = dist.StudentT(6.0, jnp.zeros((T, m)), 0.3).to_event(1)
    return init, A, trans, H, obs


def test_linear_hmm_reparam_all_student_t_matches_linear_hmm_sample():
    T, n, m, N = 4, 1, 1, 100000
    hmm = LinearHMM(*_student_components(T, n, m))

    def model():
        with numpyro.plate("particles", N):
            numpyro.sample("x", hmm)

    reparam = LinearHMMReparam(
        init=StudentTReparam(), trans=StudentTReparam(), obs=StudentTReparam()
    )
    with handlers.reparam(config={"x": reparam}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    assert isinstance(tr["x"]["fn"], GaussianHMM)
    assert tr["x_init_gamma"]["value"].shape == (N, n)
    assert tr["x_trans_gamma"]["value"].shape == (N, T, n)
    assert tr["x_obs_gamma"]["value"].shape == (N, T, m)
    actual = tr["x"]["value"]
    expected = hmm.sample(random.key(1), (N,))
    assert actual.shape == expected.shape == (N, T, m)
    q = jnp.array([0.25, 0.5, 0.75])
    actual_q = jnp.quantile(actual, q, axis=0)
    expected_q = jnp.quantile(expected, q, axis=0)
    assert_allclose(actual_q[1], expected_q[1], atol=0.05)
    assert_allclose(actual_q[2] - actual_q[0], expected_q[2] - expected_q[0], rtol=0.1)


def test_linear_hmm_reparam_initialize_model():
    T, n, m = 6, 1, 1
    init, A, trans, H, obs = _student_components(T, n, m)
    data = LinearHMM(init, A, trans, H, obs).sample(random.key(1))

    def model(data):
        scale = numpyro.sample("scale", dist.LogNormal(0.0, 0.5))
        trans_dist = dist.StudentT(4.0, jnp.zeros((T, n)), scale).to_event(1)
        numpyro.sample("x", LinearHMM(init, A, trans_dist, H, obs), obs=data)

    reparam = LinearHMMReparam(
        init=StudentTReparam(), trans=StudentTReparam(), obs=StudentTReparam()
    )
    reparam_model = handlers.reparam(model, config={"x": reparam})
    init_params, potential_fn, _, model_trace = initialize_model(
        random.key(0), reparam_model, model_args=(data,)
    )
    assert set(init_params.z) == {
        "scale",
        "x_init_gamma",
        "x_trans_gamma",
        "x_obs_gamma",
    }
    assert init_params.z["x_trans_gamma"].shape == (T, n)
    assert model_trace["x"]["is_observed"]
    assert isinstance(model_trace["x"]["fn"], GaussianHMM)
    assert jnp.isfinite(potential_fn(init_params.z))


@pytest.mark.parametrize("which", ["init", "obs"])
def test_linear_hmm_reparam_single_sub_reparam(which):
    T, n, m = 3, 2, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0))
    if which == "init":
        init = dist.StudentT(4.0, jnp.zeros(n), 1.0).to_event(1)
        expected_shape = (n,)
    else:
        obs = dist.StudentT(3.0, jnp.zeros((T, m)), 0.3).to_event(1)
        expected_shape = (T, m)

    def model():
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs))

    with handlers.reparam(config={"x": LinearHMMReparam(**{which: StudentTReparam()})}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    aux = tr[f"x_{which}_gamma"]
    assert aux["type"] == "sample" and not aux["is_observed"]
    assert aux["value"].shape == expected_shape
    assert jnp.all(aux["value"] > 0)
    gamma = aux["fn"]
    while isinstance(gamma, (dist.Independent, dist.ExpandedDistribution)):
        gamma = gamma.base_dist
    assert isinstance(gamma, dist.Gamma)
    df = 4.0 if which == "init" else 3.0
    assert_allclose(gamma.concentration, 0.5 * df)
    assert_allclose(gamma.rate, 0.5 * df)
    other = {"x_init_gamma", "x_trans_gamma", "x_obs_gamma"} - {f"x_{which}_gamma"}
    assert not other & set(tr)
    fn = tr["x"]["fn"]
    assert isinstance(fn, GaussianHMM)
    assert fn.batch_shape == () and fn.event_shape == (T, m)
    assert jnp.isfinite(fn.log_prob(tr["x"]["value"]))


def test_linear_hmm_reparam_propagates_validate_args():
    T, n, m = 4, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0), noise="student")

    def model():
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs, validate_args=False))

    with handlers.reparam(config={"x": LinearHMMReparam(trans=StudentTReparam())}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    assert tr["x"]["fn"]._validate_args is False

    # The IndependentHMM branch parameterizes the wrapper from the wrapper and
    # the inner GaussianHMM from the wrapped LinearHMM.
    A = jnp.broadcast_to(jnp.eye(n), (m, T, n, n))
    H = jnp.ones((m, T, 1, n))
    init = dist.Normal(jnp.zeros((m, n)), 1.0).to_event(1)
    trans = dist.StudentT(4.0, jnp.zeros((m, T, n)), 0.5).to_event(1)
    obs = dist.Normal(jnp.zeros((m, T, 1)), 0.3).to_event(1)
    independent = IndependentHMM(
        LinearHMM(init, A, trans, H, obs, validate_args=False), validate_args=False
    )

    def independent_model():
        numpyro.sample("x", independent)

    with handlers.reparam(config={"x": LinearHMMReparam(trans=StudentTReparam())}):
        with handlers.trace() as tr:
            handlers.seed(independent_model, 0)()
    fn = tr["x"]["fn"]
    assert isinstance(fn, IndependentHMM) and fn._validate_args is False
    assert isinstance(fn.base_dist, GaussianHMM)
    assert fn.base_dist._validate_args is False


def test_linear_hmm_reparam_propagates_validate_args_through_transforms():
    T, n, m = 3, 1, 1
    init, A, trans, _, _ = _components(T, n, m, random.key(0), noise="student")
    H = jnp.ones((T, m, n))
    obs = dist.LogNormal(jnp.zeros((T, m)), 0.3).to_event(1)

    def reparameterized(validate_args):
        hmm = LinearHMM(init, A, trans, H, obs, validate_args=validate_args)

        def model():
            numpyro.sample("x", hmm)

        with handlers.reparam(config={"x": LinearHMMReparam(trans=StudentTReparam())}):
            with handlers.trace() as tr:
                handlers.seed(model, 0)()
        return tr["x"]["fn"]

    # The observation transform makes the site a TransformedDistribution whose
    # log_prob is @validate_sample-decorated, so the setting has to reach it.
    off = reparameterized(False)
    assert isinstance(off, dist.TransformedDistribution)
    assert off._validate_args is False
    negative = -jnp.ones((T, m))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_prob = off.log_prob(negative)
    assert not jnp.any(log_prob == -jnp.inf)

    # Contrast: left at the default the same value warns and is masked.
    on = reparameterized(None)
    assert on._validate_args is True
    with pytest.warns(UserWarning, match="Out-of-support"):
        assert on.log_prob(negative) == -jnp.inf
    assert_allclose(off.log_prob(jnp.ones((T, m))), on.log_prob(jnp.ones((T, m))))


def test_linear_hmm_reparam_rejects_non_linear_hmm_site():
    def model():
        numpyro.sample("y", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="expects a LinearHMM"):
        with handlers.reparam(config={"y": LinearHMMReparam()}):
            handlers.seed(model, 0)()


def test_studentt_reparam_rejects_non_student_t_site():
    def model():
        numpyro.sample("y", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="expects a StudentT"):
        with handlers.reparam(config={"y": StudentTReparam()}):
            handlers.seed(model, 0)()


def test_linear_hmm_reparam_to_event_site():
    T, n, m = 3, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0), noise="student")
    hmm = LinearHMM(init, A, trans, H, obs).expand((2,)).to_event(1)

    def model():
        numpyro.sample("x", hmm)

    with handlers.reparam(config={"x": LinearHMMReparam(trans=StudentTReparam())}):
        with handlers.trace() as tr:
            handlers.seed(model, 0)()
    assert tr["x"]["fn"].event_shape == (2, T, m)
    assert tr["x_trans_gamma"]["value"].shape == (2, T, n)


def test_linear_hmm_reparam_predictive():
    from numpyro.infer import Predictive

    T, n, m = 4, 1, 1
    init, A, trans, H, obs = _components(T, n, m, random.key(0), noise="student")

    def model(data=None):
        numpyro.sample("x", LinearHMM(init, A, trans, H, obs), obs=data)

    reparam_model = handlers.reparam(
        model, config={"x": LinearHMMReparam(trans=StudentTReparam())}
    )
    prior = Predictive(reparam_model, num_samples=3)(random.key(1))
    assert prior["x"].shape == (3, T, m) and prior["x_trans_gamma"].shape == (3, T, n)
    posterior_samples = {"x_trans_gamma": jnp.ones((5, T, n))}
    predictive = Predictive(reparam_model, posterior_samples)(random.key(2))
    assert predictive["x"].shape == (5, T, m)
    # The substituted gamma must actually drive the transition scale: at the same
    # seed, concentrating the mixing variable at 25 instead of 1 shrinks the
    # Student-t transition noise. Measured max abs change in x: 0.58.
    sharper = Predictive(reparam_model, {"x_trans_gamma": jnp.full((5, T, n), 25.0)})(
        random.key(2)
    )
    assert not jnp.allclose(predictive["x"], sharper["x"])


def test_is_gaussian_noise():
    from numpyro.ops.gaussian import is_gaussian_noise

    assert is_gaussian_noise(dist.Normal(jnp.zeros(2), 1.0).to_event(1))
    assert is_gaussian_noise(dist.Normal(0.0, 1.0).expand((3, 2)).to_event(1))
    assert is_gaussian_noise(
        dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)).expand((3,))
    )
    assert not is_gaussian_noise(dist.StudentT(3.0, jnp.zeros(2), 1.0).to_event(1))
    assert not is_gaussian_noise(dist.Normal(jnp.zeros((2, 2)), 1.0).to_event(2))


# Mean and a few absolute moments, since Stable variance is infinite.
def get_stable_moments(x):
    points = jnp.array([-4.0, -1.0, 0.0, 1.0, 4.0]).reshape((-1,) + (1,) * x.ndim)
    return jnp.concatenate([x.mean(0, keepdims=True), jnp.abs(x - points).mean(1)])


@pytest.mark.parametrize("shape", [(), (4,), (2, 3)], ids=str)
@pytest.mark.parametrize("reparam", [SymmetricStableReparam, StableReparam])
def test_stable_moments(reparam, shape):
    rng = np.random.default_rng(0)
    stability = rng.uniform(1.6, 1.9, shape)
    if reparam is SymmetricStableReparam:
        skew = np.zeros(shape)
    else:
        skew = rng.uniform(-0.5, 0.5, shape)
        if shape:  # edge case of zero skew
            skew[..., 0] = 0.0
    scale = rng.uniform(0.5, 1.0, shape)
    loc = rng.uniform(-1.0, 1.0, shape)

    def model(stability, scale, loc, skew):
        with numpyro.plate_stack("plates", shape):
            with numpyro.plate("particles", 200000):
                return numpyro.sample("x", dist.Stable(stability, skew, scale, loc))

    def get_expected_probe(*params):
        with handlers.seed(rng_seed=0):
            return get_stable_moments(model(*params))

    def get_actual_probe(*params):
        with handlers.seed(rng_seed=1):
            with handlers.reparam(config={"x": reparam()}):
                return get_stable_moments(model(*params))

    params = (stability, scale, loc, skew)
    argnums = (0, 1, 2) if reparam is SymmetricStableReparam else (0, 1, 2, 3)
    assert_allclose(get_actual_probe(*params), get_expected_probe(*params), atol=0.07)
    expected_grads = jacobian(get_expected_probe, argnums)(*params)
    actual_grads = jacobian(get_actual_probe, argnums)(*params)
    for i, atol in zip(argnums, [0.3, 0.1, 0.1, 0.3]):
        assert_allclose(actual_grads[i], expected_grads[i], atol=atol)


_STABILITIES = [0.4, 0.8, 0.99, 1.0, 1.01, 1.3, 1.7, 2.0]


@pytest.mark.parametrize(
    "reparam, stability, skew",
    # LatentStableReparam shares its transform with Stable.sample, so two cases
    # are enough to check how it is wired.
    [(LatentStableReparam, 0.8, -0.5), (LatentStableReparam, 1.7, 0.5)]
    + [
        (StableReparam, stability, skew)
        for stability in _STABILITIES
        for skew in [-1.0, -0.5, 0.0, 0.5, 1.0]
    ]
    + [(SymmetricStableReparam, stability, 0.0) for stability in _STABILITIES],
)
def test_stable_distribution(reparam, stability, skew):
    def model():
        with numpyro.plate("particles", 20000):
            return numpyro.sample("x", dist.Stable(stability, skew))

    with handlers.seed(rng_seed=0):
        expected = model()
    with handlers.seed(rng_seed=1):
        with handlers.reparam(config={"x": reparam()}):
            actual = model()
    assert ks_2samp(expected, actual).pvalue > 0.01


def test_latent_stable_reparam_is_deterministic():
    def model():
        return numpyro.sample("x", dist.Stable(1.5, 0.3))

    model = handlers.reparam(model, config={"x": LatentStableReparam()})
    trace = handlers.trace(handlers.seed(model, rng_seed=0)).get_trace()
    assert trace["x"]["type"] == "deterministic"
    assert set(trace) == {"x", "x_uniform", "x_exponential"}

    with pytest.raises(AssertionError, match="observe"):
        handlers.seed(
            handlers.reparam(
                lambda: numpyro.sample("x", dist.Stable(1.5, 0.3), obs=1.0),
                config={"x": LatentStableReparam()},
            ),
            rng_seed=0,
        )()


@pytest.mark.parametrize("reparam", [SymmetricStableReparam, StableReparam])
def test_stable_reparam_observed(reparam):
    data = dist.Stable(1.5, 0.0).sample(random.key(0), (10,))

    def model():
        with numpyro.plate("data", 10):
            numpyro.sample("x", dist.Stable(1.5, 0.0), obs=data)

    model = handlers.reparam(model, config={"x": reparam()})
    trace = handlers.trace(handlers.seed(model, rng_seed=0)).get_trace()
    assert trace["x"]["is_observed"]
    assert_allclose(trace["x"]["value"], data)
    latents = {
        k: v["value"]
        for k, v in trace.items()
        if v["type"] == "sample" and not v["is_observed"]
    }
    assert jnp.isfinite(log_density(model, (), {}, latents)[0])


def test_symmetric_stable_reparam_requires_zero_skew():
    def model():
        numpyro.sample("x", dist.Stable(1.5, 0.3))

    with pytest.raises(ValueError, match="skew=0"):
        handlers.seed(
            handlers.reparam(model, config={"x": SymmetricStableReparam()}),
            rng_seed=0,
        )()


@pytest.mark.parametrize(
    "reparam", [LatentStableReparam, SymmetricStableReparam, StableReparam]
)
def test_stable_reparam_svi_smoke(reparam):
    def model():
        with handlers.reparam(config={"x": reparam()}):
            with numpyro.plate("plate", 10, subsample_size=3):
                return numpyro.sample("x", dist.Stable(1.5, 0.0))

    svi = SVI(model, AutoNormal(model), Adam(0.01), Trace_ELBO())
    state = svi.init(random.key(0))
    assert jnp.isfinite(svi.evaluate(state))


def test_stable_reparam_nuts_smoke():
    data = dist.Stable(1.2, 0.5, 2.0, 1.0).sample(random.key(0), (50,))

    def model(data):
        stability = numpyro.sample("stability", dist.Uniform(0.5, 2.0))
        skew = numpyro.sample("skew", dist.Uniform(-1.0, 1.0))
        scale = numpyro.sample("scale", dist.LogNormal(0.0, 1.0))
        loc = numpyro.sample("loc", dist.Normal(0.0, 5.0))
        with numpyro.plate("data", len(data)):
            numpyro.sample("obs", dist.Stable(stability, skew, scale, loc), obs=data)

    model = handlers.reparam(model, config={"obs": StableReparam()})
    mcmc = MCMC(NUTS(model), num_warmup=50, num_samples=50, progress_bar=False)
    mcmc.run(random.key(1), data)
    samples = mcmc.get_samples()
    assert all(jnp.all(jnp.isfinite(v)) for v in samples.values())
