# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contracts for distribution shapes after JAX transformations."""

import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import jax
from jax import lax, random
import jax.numpy as jnp

import numpyro
from numpyro import handlers
from numpyro.contrib.control_flow import scan
import numpyro.distributions as dist
from numpyro.distributions import constraints, kl_divergence
from numpyro.distributions.batch_util import vmap_over
from numpyro.infer import MCMC, NUTS, SVI, Predictive, TraceMeanField_ELBO
from numpyro.infer.reparam import LocScaleReparam
from numpyro.infer.util import log_density


class LegacyNormal(dist.Normal):
    """Downstream subclasses keep their explicitly supplied shape metadata."""


class InferredNormal(dist.Normal):
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    _shape_params = (("loc", 0), ("scale", 0))

    def _infer_event_shape(self):
        return ()


class LegacyInferredNormal(InferredNormal):
    pass


class ExplicitShapeDistribution(dist.Distribution):
    arg_constraints = {"value": constraints.dependent}

    def __init__(self, value, batch_shape, event_shape):
        self.value = value
        super().__init__(batch_shape, event_shape)


class PropertyShapeDistribution(ExplicitShapeDistribution):
    @property
    def batch_shape(self):
        return self.value.shape[:-1]

    @property
    def event_shape(self):
        return self.value.shape[-1:]


class PackedNormal(dist.Distribution):
    """A valid custom layout whose leading parameter axis is not a batch axis."""

    arg_constraints = {"params": constraints.real}
    support = constraints.real

    def __init__(self, params):
        self.params = jnp.asarray(params)
        super().__init__(self.params.shape[1:])

    def sample(self, key, sample_shape=()):
        return self.params[0] + self.params[1] * random.normal(
            key, sample_shape + self.batch_shape
        )

    def log_prob(self, value):
        return dist.Normal(self.params[0], self.params[1]).log_prob(value)

    @property
    def mean(self):
        return self.params[0]

    @property
    def variance(self):
        return self.params[1] ** 2


def _normal_wrapper(loc, scale, kind):
    d = dist.Normal(loc, scale)
    if kind == "plain":
        return d
    if kind == "independent":
        return d.to_event(1)
    if kind == "masked":
        return d.mask(loc > 0)
    if kind == "expanded":
        return d.expand((4, 2))
    if kind == "expanded_independent":
        return d.expand((4, 2)).to_event(1)
    if kind == "independent_expanded":
        return d.to_event(1).expand((4,))
    if kind == "masked_expanded":
        return d.mask(loc > 0).expand((4, 2))
    if kind == "expanded_masked":
        return d.expand((4, 2)).mask(jnp.arange(4)[:, None] % 2 == 0)
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "plain",
        "independent",
        "masked",
        "expanded",
        "expanded_independent",
        "independent_expanded",
        "masked_expanded",
        "expanded_masked",
    ],
)
@pytest.mark.parametrize("mapped_size", [1, 3])
@pytest.mark.parametrize("sample_shape", [(), (2,)])
def test_mapped_wrapper_operations(kind, mapped_size, sample_shape):
    loc = jnp.arange(mapped_size * 2).reshape(mapped_size, 2) / 4 - 0.4
    scale = 0.7 + jnp.arange(mapped_size)[:, None] / 5

    def make(loc, scale):
        return _normal_wrapper(loc, scale, kind)

    mapped = jax.jit(jax.vmap(make))(loc, scale)
    slices = [make(loc[i], scale[i]) for i in range(mapped_size)]
    assert mapped.batch_shape == (mapped_size,) + slices[0].batch_shape
    assert mapped.event_shape == slices[0].event_shape
    assert_allclose(mapped.mean, jnp.stack([d.mean for d in slices]))
    assert_allclose(mapped.variance, jnp.stack([d.variance for d in slices]))
    values = mapped.sample(random.key(1), sample_shape)
    assert values.shape == sample_shape + mapped.batch_shape + mapped.event_shape
    sample_ndim = len(sample_shape)
    expected = jnp.stack(
        [
            d.log_prob(jnp.take(values, i, axis=sample_ndim))
            for i, d in enumerate(slices)
        ],
        axis=sample_ndim,
    )
    assert_allclose(mapped.log_prob(values), expected, rtol=1e-6, atol=1e-6)
    assert_array_equal(mapped.support(values), jnp.ones(expected.shape, dtype=bool))


def test_nested_expansion_samples_independent_noise():
    loc = jnp.arange(6.0).reshape(3, 1, 2)
    scale = jnp.array([0.7, 1.2])

    def make(x):
        return dist.Normal(x, scale).expand((5, 2)).expand((4, 5, 2))

    d = jax.vmap(make)(loc)
    assert d.batch_shape == (3, 4, 5, 2)
    assert d.base_dist.batch_shape == (3, 1, 1, 2)
    with pytest.raises(ValueError, match="Cannot broadcast"):
        d.expand((3, 4, 1, 2))

    key = random.key(17)
    samples = d.sample(key, (1024,))
    assert_array_equal(samples, d.sample(key, (1024,)))
    noise = (samples[:, 1, :, :, 0] - loc[1, 0, 0]) / scale[0]
    noise = np.asarray(noise).reshape(1024, 20)
    assert_allclose(noise.mean(axis=0), 0, atol=0.18)
    assert_allclose(noise.var(axis=0), 1, atol=0.22)
    assert_allclose(np.corrcoef(noise, rowvar=False), np.eye(20), atol=0.18)


@pytest.mark.parametrize("expansion_size", [3, 4])
@pytest.mark.parametrize("other_expanded", [False, True])
def test_expanded_kl_preserves_axis_meaning(expansion_size, other_expanded):
    loc = jnp.arange(6.0).reshape(3, 2) / 3

    def objective(loc):
        p = jax.vmap(lambda x: dist.Normal(x, 1).expand((expansion_size, 2)))(loc)
        if other_expanded:
            q = jax.vmap(lambda x: dist.Normal(x * 0, 2).expand((expansion_size, 2)))(
                loc
            )
        else:
            q = dist.Normal(jnp.zeros((3, expansion_size, 2)), 2)
        return kl_divergence(p, q)

    expected = jnp.broadcast_to(
        (jnp.log(2.0) + (1 + loc**2) / 8 - 0.5)[:, None, :],
        (3, expansion_size, 2),
    )
    assert_allclose(jax.jit(objective)(loc), expected, rtol=1e-6)
    assert_allclose(
        jax.grad(lambda x: objective(x).sum())(loc),
        expansion_size * loc / 4,
        rtol=1e-6,
    )


def test_nested_vmap_jit_and_leaf_slicing():
    loc = jnp.arange(30.0).reshape(3, 5, 2) / 10

    def make(x):
        return dist.Normal(x, 1 + jnp.abs(x)).to_event(1)

    mapped = jax.jit(jax.vmap(jax.vmap(make)))(loc)
    assert mapped.batch_shape == (3, 5)
    assert mapped.event_shape == (2,)
    assert_allclose(mapped.mean, loc)
    sliced = jax.tree.map(lambda x: x[1], mapped)
    assert sliced.batch_shape == (5,)
    assert_allclose(sliced.mean, loc[1])
    expected = jax.vmap(jax.vmap(lambda x: make(x).log_prob(x + 0.2)))(loc)
    assert_allclose(mapped.log_prob(loc + 0.2), expected)


def test_custom_out_axes_round_trip():
    loc = jnp.arange(6.0).reshape(3, 2)
    prototype = dist.Normal(jnp.zeros(2), jnp.ones(2))
    axes = vmap_over(prototype, loc=1, scale=None)
    container = jax.vmap(lambda x: dist.Normal(x, jnp.ones(2)), out_axes=axes)(loc)
    # A non-leading axis may be a useful parameter container. Interpret it only
    # after removing that same axis; its intermediate leaves need not broadcast.
    result = jax.vmap(lambda d: d.log_prob(d.mean + 0.3), in_axes=(axes,))(container)
    expected = jax.vmap(lambda x: dist.Normal(x, 1).log_prob(x + 0.3))(loc)
    assert_allclose(result, expected)


def test_broadcast_parameters_require_matching_in_axes():
    d = dist.Normal(jnp.arange(6.0).reshape(3, 2), 2.0)
    axes = vmap_over(d, loc=0, scale=None)
    actual = jax.vmap(lambda d: d.log_prob(d.loc), in_axes=(axes,))(d)
    expected = jax.vmap(lambda loc: dist.Normal(loc, d.scale).log_prob(loc))(d.loc)
    assert_allclose(actual, expected)


def test_scan_distribution_outputs_and_carry():
    loc = jnp.arange(8.0).reshape(4, 2) / 5

    def body(carry, x):
        next_dist = dist.Normal(carry.loc + x, 1 + jnp.abs(x))
        return next_dist, next_dist

    final, stacked = jax.jit(
        lambda x: lax.scan(body, dist.Normal(jnp.zeros(2), jnp.ones(2)), x)
    )(loc)
    assert final.batch_shape == (2,)
    assert stacked.batch_shape == (4, 2)
    assert_allclose(final.mean, loc.sum(0))
    assert_allclose(stacked.mean, jnp.cumsum(loc, axis=0))
    expected = dist.Normal(jnp.cumsum(loc, axis=0), 1 + jnp.abs(loc))
    assert_allclose(stacked.log_prob(loc), expected.log_prob(loc))


def test_handler_scan_joint_density_and_gradient():
    observations = jnp.arange(8.0).reshape(4, 2) / 5

    def model(loc):
        def body(carry, value):
            numpyro.sample("obs", dist.Normal(loc + carry, 0.8).to_event(1), obs=value)
            return carry + 0.2, None

        scan(body, 0.0, observations)

    def actual(loc):
        return log_density(model, (loc,), {}, {})[0]

    def expected(loc):
        return (
            dist.Normal(loc + 0.2 * jnp.arange(4)[:, None], 0.8)
            .log_prob(observations)
            .sum()
        )

    loc = jnp.array([0.1, -0.3])
    assert_allclose(jax.jit(actual)(loc), expected(loc), rtol=1e-6)
    assert_allclose(jax.grad(actual)(loc), jax.grad(expected)(loc), rtol=1e-6)


def test_reparameterized_mapped_distribution():
    loc = jnp.arange(6.0).reshape(3, 2) / 5
    scale = 0.7 + loc / 2
    mapped = jax.vmap(lambda x, s: dist.Normal(x, s).expand((4, 2)).to_event(1))(
        loc, scale
    )
    noise = jnp.arange(24.0).reshape(3, 4, 2) / 10

    def model():
        return numpyro.sample("x", mapped)

    reparam_model = handlers.reparam(model, config={"x": LocScaleReparam(centered=0)})
    result = handlers.substitute(reparam_model, data={"x_decentered": noise})()
    assert_allclose(result, loc[:, None, :] + scale[:, None, :] * noise)


@pytest.mark.parametrize(
    "cls, inferred",
    [(LegacyNormal, False), (InferredNormal, True), (LegacyInferredNormal, False)],
)
def test_shape_inference_opt_in_is_local_to_concrete_class(cls, inferred):
    loc = jnp.arange(6.0).reshape(3, 2)
    d = jax.vmap(lambda x: cls(x, 1))(loc)
    assert d.batch_shape == ((3, 2) if inferred else (2,))
    aux = cls.gather_pytree_aux_fields()
    assert ("_batch_shape" in aux) is not inferred
    assert ("_event_shape" in aux) is not inferred


@pytest.mark.parametrize("cls", [ExplicitShapeDistribution, PropertyShapeDistribution])
def test_custom_dependent_constraints_and_property_shapes(cls):
    d = cls(jnp.zeros((3, 2)), (3,), (2,))
    leaves, tree = jax.tree.flatten(d)
    restored = jax.tree.unflatten(tree, leaves)
    assert restored.batch_shape == (3,)
    assert restored.event_shape == (2,)
    assert restored.value is d.value
    # Legacy custom subclasses retain shape metadata even if it cannot be
    # inferred from a parameter constraint (including dependent constraints).
    assert "_batch_shape" in cls.gather_pytree_aux_fields()


@pytest.mark.parametrize(
    "params", [np.array([1.0, 2.0]), np.array([[1.0, 2.0], [0.7, 1.2]])]
)
def test_custom_packed_parameters_preserve_layout_when_expanded(params):
    base = PackedNormal(params)
    reference = dist.Normal(params[0], params[1])
    key = random.key(0)
    assert_allclose(base.sample(key), reference.sample(key))
    assert_allclose(base.log_prob(base.mean), reference.log_prob(base.mean))
    expanded = base.expand((3,) + base.batch_shape)
    assert expanded.base_dist.params is base.params
    assert expanded.base_dist.params.shape == params.shape
    assert base.batch_shape == params.shape[1:]
    assert expanded.batch_shape == (3,) + base.batch_shape
    assert_allclose(expanded.mean, jnp.broadcast_to(params[0], expanded.batch_shape))
    assert_allclose(
        expanded.variance, jnp.broadcast_to(params[1] ** 2, expanded.batch_shape)
    )
    samples = expanded.sample(key, (4,))
    assert samples.shape == (4,) + expanded.batch_shape
    assert_allclose(expanded.log_prob(samples), reference.log_prob(samples))
    # Expansion must not reinterpret the original raw parameter axis.
    assert_allclose(base.sample(key), reference.sample(key))


@pytest.mark.parametrize("warm_cache", [False, True])
def test_cache_independent_tree_structure_and_passive_unflatten(warm_cache):
    d = dist.MultivariateNormal(jnp.arange(2.0), precision_matrix=jnp.eye(2))
    leaves, tree = jax.tree.flatten(d)
    if warm_cache:
        d.covariance_matrix
        d.variance
        d.mean
    assert jax.tree.structure(d) == tree
    sentinel = object()
    placeholder = jax.tree.unflatten(tree, [sentinel] * len(leaves))
    assert all(x is sentinel for x in jax.tree.leaves(placeholder))
    restored = jax.tree.unflatten(tree, leaves)
    assert_allclose(restored.log_prob(jnp.ones(2)), d.log_prob(jnp.ones(2)))
    abstract = jax.eval_shape(lambda d: d, restored)
    assert abstract.batch_shape == ()
    assert abstract.event_shape == (2,)
    assert all(isinstance(x, jax.ShapeDtypeStruct) for x in jax.tree.leaves(abstract))


def test_pickle_and_copy_mapped_distribution():
    loc = jnp.arange(6.0).reshape(3, 2)
    d = jax.vmap(lambda x: dist.Normal(x, 1).expand((4, 2)))(loc)
    restored = pickle.loads(pickle.dumps(d))
    assert restored.batch_shape == (3, 4, 2)
    assert_allclose(restored.mean, d.mean)
    assert_allclose(restored.log_prob(d.mean), d.log_prob(d.mean))
    assert jax.tree.structure(restored) == jax.tree.structure(d)


def test_inferred_shapes_do_not_depend_on_parameter_values():
    loc = jnp.arange(6.0).reshape(3, 2)
    first = dist.Normal(loc, jnp.ones_like(loc))
    second = dist.Normal(-loc, 2 * jnp.ones_like(loc))
    assert jax.tree.structure(first) == jax.tree.structure(second)
    # Shape access remains Python metadata work; no device-valued dimensions
    # or parameter reductions are needed in a compiled function.
    jaxpr = jax.make_jaxpr(
        lambda x: np.prod(dist.Normal(x, 1, validate_args=False).batch_shape)
    )(loc)
    assert not jaxpr.jaxpr.eqns


def test_mapped_normal_cdf_icdf_and_entropy():
    loc = jnp.arange(6.0).reshape(3, 2) / 5
    scale = 0.7 + loc / 3
    mapped = jax.vmap(dist.Normal)(loc, scale)
    reference = dist.Normal(loc, scale)
    probabilities = jnp.array([0.2, 0.7])
    assert_allclose(mapped.entropy(), reference.entropy())
    assert_allclose(mapped.cdf(loc + 0.1), reference.cdf(loc + 0.1))
    assert_allclose(mapped.icdf(probabilities), reference.icdf(probabilities))


def test_mapped_distributions_in_plate_and_predictive():
    offsets = jnp.array([-0.3, 0.2, 0.8])
    observations = jnp.arange(6.0).reshape(3, 2) / 5

    def model(mapped, observations=None):
        loc = numpyro.sample("loc", dist.Normal(jnp.zeros(2), 1).to_event(1))
        if mapped:
            likelihood = jax.vmap(
                lambda offset: dist.Normal(loc + offset, 0.7).to_event(1)
            )(offsets)
        else:
            likelihood = dist.Normal(loc + offsets[:, None], 0.7).to_event(1)
        with numpyro.plate("rows", 3):
            return numpyro.sample("obs", likelihood, obs=observations)

    loc = jnp.array([0.2, -0.1])
    actual = log_density(model, (True, observations), {}, {"loc": loc})[0]
    expected = log_density(model, (False, observations), {}, {"loc": loc})[0]
    assert_allclose(actual, expected)
    posterior = {"loc": jnp.arange(8.0).reshape(4, 2) / 10}
    predict = Predictive(model, posterior_samples=posterior, return_sites=["obs"])
    actual = predict(random.key(4), True)["obs"]
    expected = predict(random.key(4), False)["obs"]
    assert actual.shape == (4, 3, 2)
    assert_allclose(actual, expected)


def test_mapped_distributions_in_analytic_elbo_and_svi():
    initial_loc = jnp.arange(6.0).reshape(3, 2) / 5

    def model():
        prior = jax.vmap(lambda x: dist.Normal(x, 1.5))(jnp.zeros((3, 2)))
        numpyro.sample("z", prior.to_event(2))

    def guide():
        loc = numpyro.param("loc", initial_loc)
        posterior = jax.vmap(lambda x: dist.Normal(x, 0.7))(loc)
        numpyro.sample("z", posterior.to_event(2))

    def expected(loc):
        return (jnp.log(1.5 / 0.7) + (0.7**2 + loc**2) / (2 * 1.5**2) - 0.5).sum()

    loss = TraceMeanField_ELBO()

    def actual(loc):
        return loss.loss(random.key(0), {"loc": loc}, model, guide)

    assert_allclose(actual(initial_loc), expected(initial_loc), rtol=1e-6)
    assert_allclose(
        jax.grad(actual)(initial_loc), jax.grad(expected)(initial_loc), rtol=1e-6
    )
    svi = SVI(model, guide, numpyro.optim.SGD(0.05), loss)
    state = svi.init(random.key(1))
    state, value = jax.jit(svi.update)(state)
    assert_allclose(value, expected(initial_loc), rtol=1e-6)
    assert_allclose(
        svi.get_params(state)["loc"], initial_loc * (1 - 0.05 / 1.5**2), rtol=1e-6
    )


def test_mapped_distributions_in_parallel_enumeration():
    pytest.importorskip("funsor")
    from numpyro.contrib.funsor import (
        config_enumerate,
        enum,
        log_density as enum_log_density,
    )

    observations = jnp.array([-0.3, 0.4, 1.2])
    means = jnp.array([0.5, 1.0, 1.5])

    def model(probs):
        assignments = jax.vmap(dist.BernoulliProbs)(probs)
        with numpyro.plate("rows", 3):
            z = numpyro.sample("z", assignments)
            numpyro.sample("obs", dist.Normal(means * z, 0.7), obs=observations)

    def actual(probs):
        return enum_log_density(
            enum(config_enumerate(model), first_available_dim=-2), (probs,), {}, {}
        )[0]

    def expected(probs):
        return jnp.logaddexp(
            jnp.log1p(-probs) + dist.Normal(0, 0.7).log_prob(observations),
            jnp.log(probs) + dist.Normal(means, 0.7).log_prob(observations),
        ).sum()

    probs = jnp.array([0.2, 0.4, 0.7])
    assert_allclose(jax.jit(actual)(probs), expected(probs), rtol=1e-6)
    assert_allclose(jax.grad(actual)(probs), jax.grad(expected)(probs), rtol=1e-6)


def test_mapped_likelihood_in_nuts():
    offsets = jnp.array([-0.3, 0.2, 0.8])
    observations = jnp.arange(6.0).reshape(3, 2) / 5

    def model():
        loc = numpyro.sample("loc", dist.Normal(jnp.zeros(2), 1).to_event(1))
        likelihood = jax.vmap(
            lambda offset: dist.Normal(loc + offset, 0.7).to_event(1)
        )(offsets)
        with numpyro.plate("rows", 3):
            numpyro.sample("obs", likelihood, obs=observations)

    kernel = NUTS(
        model,
        adapt_step_size=False,
        adapt_mass_matrix=False,
        step_size=0.1,
        max_tree_depth=2,
    )
    mcmc = MCMC(kernel, num_warmup=2, num_samples=4, progress_bar=False)
    mcmc.run(random.key(3), extra_fields=("potential_energy",))
    samples = mcmc.get_samples()["loc"]
    assert samples.shape == (4, 2)
    assert np.isfinite(samples).all()

    def expected(loc):
        prior = dist.Normal(0, 1).log_prob(loc).sum()
        likelihood = (
            dist.Normal(loc + offsets[:, None], 0.7).log_prob(observations).sum()
        )
        return -prior - likelihood

    assert_allclose(
        mcmc.get_extra_fields()["potential_energy"],
        jax.vmap(expected)(samples),
        rtol=1e-5,
    )


@pytest.mark.parametrize("family", ["SineSkewed", "FoldedDistribution", "Unit"])
def test_mapped_additional_builtin_wrappers(family):
    parameters = jnp.array([0.2, 0.4, 0.6])

    def make(p):
        if family == "SineSkewed":
            base = dist.VonMises(
                jnp.array([0.1, -0.2]), jnp.array([1.0, 2.0])
            ).to_event(1)
            return dist.SineSkewed(base, jnp.array([p, -p / 2]))
        if family == "FoldedDistribution":
            return dist.FoldedDistribution(dist.Normal(p + jnp.arange(2.0), 0.7))
        return dist.Unit(p + jnp.arange(2.0))

    mapped = jax.jit(jax.vmap(make))(parameters)
    reference = make(parameters[0])
    assert mapped.batch_shape == (3,) + reference.batch_shape
    assert mapped.event_shape == reference.event_shape
    values = mapped.sample(random.key(3), (4,))
    assert values.shape == (4,) + mapped.batch_shape + mapped.event_shape
    expected = jnp.stack(
        [make(p).log_prob(values[:, i]) for i, p in enumerate(parameters)], axis=1
    )
    assert_allclose(mapped.log_prob(values), expected, rtol=1e-6, atol=1e-6)
