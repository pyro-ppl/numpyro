# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.sparse import csr_matrix

import jax
from jax import random
import jax.numpy as jnp

import numpyro.distributions as dist
from numpyro.distributions.batch_util import vmap_over


@pytest.mark.parametrize(
    "family", ["MultinomialProbs", "MultinomialLogits", "DirichletMultinomial"]
)
def test_mapped_multinomial_counts(family):
    cls = getattr(dist, family)
    parameter = jnp.array([0.25, 0.75])
    if family == "MultinomialLogits":
        parameter = jnp.log(parameter)
    counts = jnp.array([1, 3, 5])

    def make(n):
        return cls(parameter, total_count=n, total_count_max=5)

    mapped = jax.jit(jax.vmap(make))(counts)
    assert mapped.batch_shape == (3,)
    assert mapped.event_shape == (2,)
    expected_mean = jax.vmap(lambda n: make(n).mean)(counts)
    assert_allclose(mapped.mean, expected_mean)
    assert_allclose(jax.vmap(lambda d: d.mean)(mapped), expected_mean)
    values = jnp.stack((jnp.zeros_like(counts), counts), axis=-1)
    assert_allclose(
        mapped.log_prob(values),
        jax.vmap(lambda n, x: make(n).log_prob(x))(counts, values),
    )
    samples = jax.jit(lambda d, key: d.sample(key, (4,)))(mapped, random.key(0))
    assert samples.shape == (4, 3, 2)
    assert_array_equal(samples.sum(-1), jnp.broadcast_to(counts, (4, 3)))


def test_dirichlet_multinomial_custom_count_axes():
    def make(count):
        return dist.DirichletMultinomial(
            jnp.array([0.25, 0.75]), count, total_count_max=5
        )

    counts = jnp.array([1, 3, 5])
    axes = vmap_over(make(1), total_count=0)
    mapped = jax.vmap(make, out_axes=axes)(counts)
    actual = jax.vmap(lambda d: d.mean, in_axes=(axes,))(mapped)
    assert_allclose(actual, counts[:, None] * jnp.array([0.25, 0.75]))


@pytest.mark.parametrize(
    "make",
    [
        lambda: dist.DiscreteUniform(np.int32(0), 3),
        lambda: dist.Binomial(total_count=3, probs=0.2),
        lambda: dist.Binomial(total_count=np.int32(3), logits=-1.4),
    ],
)
def test_expansion_preserves_concrete_enumeration_bounds_under_jit(make):
    @jax.jit
    def enumerate_expanded():
        return make().expand((3, 2)).enumerate_support()

    expected = jnp.broadcast_to(jnp.arange(4)[:, None, None], (4, 3, 2))
    assert_array_equal(enumerate_expanded(), expected)


def test_mapped_right_truncated_gamma_support_with_concrete_value():
    high = jnp.array([[1.0, 3.0], [2.0, 1.0], [4.0, 5.0]])
    value = np.full((3, 2), 1.5)
    mapped = jax.vmap(
        lambda bound: dist.RightTruncatedGamma(
            dist.Gamma(2.0, 1.0), bound, validate_args=True
        )
    )(high)
    mask, log_prob = jax.jit(lambda d: (d.support(value), d.log_prob(value)))(mapped)
    assert_array_equal(mask, value <= high)
    assert_array_equal(jnp.isfinite(log_prob), mask)


@pytest.mark.parametrize(
    "family", ["MultinomialProbs", "MultinomialLogits", "DirichletMultinomial"]
)
@pytest.mark.parametrize("counts", [3, np.array([2, 3])])
def test_numeric_multinomial_count_bound_survives_jit(family, counts):
    cls = getattr(dist, family)
    parameter = jnp.array([0.25, 0.75])
    if family == "MultinomialLogits":
        parameter = jnp.log(parameter)
    distribution = cls(parameter, total_count=counts)
    assert distribution.total_count_max == 3
    result = jax.jit(lambda d, key: d.sample(key))(distribution, random.key(0))
    assert_array_equal(result.sum(-1), counts)


def test_traced_counts_without_bound_allow_moments_but_not_sampling():
    def make(n):
        return dist.MultinomialProbs(jnp.array([0.25, 0.75]), n)

    counts = jnp.array([2, 4, 6])
    mapped = jax.jit(jax.vmap(make))(counts)
    assert_allclose(mapped.mean, counts[:, None] * jnp.array([0.25, 0.75]))
    with pytest.raises(ValueError, match="total_count_max"):
        jax.jit(lambda n: make(n).sample(random.key(0)))(counts)


@pytest.mark.parametrize(
    "family", ["MultinomialProbs", "MultinomialLogits", "DirichletMultinomial"]
)
def test_empty_numeric_multinomial_counts(family):
    parameter = jnp.array([0.25, 0.75])
    if family == "MultinomialLogits":
        parameter = jnp.log(parameter)
    distribution = getattr(dist, family)(
        parameter, total_count=np.empty(0, dtype=int), validate_args=True
    )
    assert distribution.total_count_max == 0
    assert distribution.batch_shape == (0,)
    assert distribution.mean.shape == (0, 2)
    assert distribution.variance.shape == (0, 2)
    assert jax.jit(lambda d: d.log_prob(jnp.empty((0, 2))))(distribution).shape == (0,)
    assert jax.jit(lambda d: d.sample(random.key(0)))(distribution).shape == (0, 2)


@pytest.mark.parametrize("batch_shape", [(0,), (2, 0)])
@pytest.mark.parametrize("event_shape", [(0,), (2, 0)])
def test_empty_batch_and_event_constraint_reduction(batch_shape, event_shape):
    values = jnp.zeros(batch_shape + event_shape)
    distribution = dist.Normal(values, 1.0, validate_args=True).to_event(
        len(event_shape)
    )
    assert_array_equal(distribution.support(values), jnp.ones(batch_shape, dtype=bool))


@pytest.mark.parametrize("event_shape", [(4,), (3, 4)])
def test_mapped_zero_sum_normal_moments(event_shape):
    scales = jnp.array([1.0, 2.0, 3.0])

    def make(s):
        return dist.ZeroSumNormal(s, event_shape)

    mapped = jax.vmap(make)(scales)
    assert mapped.batch_shape == (3,)
    assert mapped.event_shape == event_shape
    assert_allclose(mapped.mean, jax.vmap(lambda s: make(s).mean)(scales))
    assert_allclose(mapped.variance, jax.vmap(lambda s: make(s).variance)(scales))
    assert_allclose(jax.vmap(lambda d: d.variance)(mapped), mapped.variance)


@pytest.mark.parametrize("event_shape", [(4,), (3, 4)])
def test_zero_sum_normal_event_varying_scale_variance(event_shape):
    input_shape = tuple(n - 1 for n in event_shape)
    scale = jnp.arange(1.0, np.prod(input_shape) + 1).reshape(input_shape)
    transform = dist.transforms.ZeroSumTransform(len(event_shape))
    matrix = jax.jacfwd(lambda x: transform(x).reshape(-1))(jnp.zeros(input_shape))
    matrix = matrix.reshape(np.prod(event_shape), -1)
    expected = jnp.sum(matrix**2 * scale.reshape(-1) ** 2, axis=-1).reshape(event_shape)
    assert_allclose(
        dist.ZeroSumNormal(scale, event_shape).variance, expected, rtol=1e-6
    )
    factors = jnp.array([0.5, 1.0, 2.0])
    mapped = jax.vmap(lambda f: dist.ZeroSumNormal(f * scale, event_shape))(factors)
    expected = factors.reshape((3,) + (1,) * len(event_shape)) ** 2 * expected
    assert_allclose(mapped.variance, expected, rtol=1e-6)


def test_mapped_gaussian_state_space_own_parameter_layout():
    initial = jnp.arange(4.0).reshape(2, 1, 2)
    scales = jnp.array([0.5, 1.0, 1.5])

    def make(scale):
        return dist.GaussianStateSpace(
            4,
            jnp.array([[0.8, 0.1], [0.0, 0.9]]),
            scale_tril=scale * jnp.eye(2),
            initial_value=initial,
        )

    mapped = jax.vmap(make)(scales)
    assert mapped.batch_shape == (3, 2, 1)
    assert mapped.event_shape == (4, 2)
    assert_allclose(mapped.mean, jax.vmap(lambda s: make(s).mean)(scales))
    assert_allclose(mapped.variance, jax.vmap(lambda s: make(s).variance)(scales))
    assert_allclose(jax.vmap(lambda d: d.mean)(mapped), mapped.mean)
    assert mapped.sample(random.key(0)).shape == (3, 2, 1, 4, 2)


@pytest.mark.parametrize(
    "wrapper", ["truncate", "truncate_gamma", "censor", "inflate", "hurdle"]
)
def test_wrapper_broadcast_parameters_keep_mapped_axis(wrapper):
    locations = jnp.arange(3.0)

    def make(location):
        if wrapper == "truncate":
            return dist.TruncatedNormal(location, jnp.ones((2, 1)), low=-1.0)
        if wrapper == "truncate_gamma":
            return dist.TruncatedGamma(location + jnp.ones((2, 1)), high=3.0)
        if wrapper == "censor":
            return dist.LeftCensoredDistribution(
                dist.Normal(location, jnp.ones((2, 1))), censored=False
            )
        base = dist.Poisson(location + jnp.ones((2, 1)))
        if wrapper == "inflate":
            return dist.ZeroInflatedDistribution(base, gate=0.2)
        return dist.HurdleDistribution(base, gate=0.2)

    mapped = jax.vmap(make)(locations)
    values = jnp.ones((3, 2, 1))
    assert mapped.batch_shape == values.shape
    assert_allclose(
        mapped.log_prob(values),
        jax.vmap(lambda p, x: make(p).log_prob(x))(locations, values),
    )
    assert_array_equal(mapped.support(values), jnp.ones_like(values, dtype=bool))


def test_sparse_car_keeps_structural_adjacency_and_maps_numeric_parameters():
    adjacency = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    correlations = jnp.array([0.2, 0.4, 0.6])

    def make(correlation):
        return dist.CAR(
            jnp.zeros((2, 1, 2)), correlation, 1.0, adjacency, is_sparse=True
        )

    mapped = jax.jit(jax.vmap(make))(correlations)
    assert mapped.batch_shape == (3, 2, 1)
    assert mapped.event_shape == (2,)
    assert mapped.adj_matrix.shape == (2, 2)
    values = jnp.ones((3, 2, 1, 2))
    assert_allclose(
        mapped.log_prob(values),
        jax.vmap(lambda p, x: make(p).log_prob(x))(correlations, values),
    )
    assert mapped.sample(random.key(0)).shape == values.shape


@pytest.mark.parametrize(
    "family",
    [
        "MultivariateNormal",
        "MatrixNormal",
        "LowRankMultivariateNormal",
        "MultivariateStudentT",
        "WishartCholesky",
        "InverseWishartCholesky",
        "LKJ",
        "LKJCholesky",
        "GaussianStateSpace",
    ],
)
@pytest.mark.parametrize("vary", ["location", "scale", "both"])
def test_mapped_matrix_parameters_match_individual_distributions(family, vary):
    locations = jnp.array([0.2, 0.4, 0.6])
    scales = jnp.array([0.5, 1.0, 1.5])
    if vary == "location":
        scales = jnp.ones_like(scales)
    elif vary == "scale":
        locations = jnp.zeros_like(locations)

    def make(location, scale):
        loc = location + jnp.zeros((2, 1, 4))
        if family == "MultivariateNormal":
            return dist.MultivariateNormal(loc, scale_tril=scale * jnp.eye(4))
        if family == "MatrixNormal":
            return dist.MatrixNormal(
                location + jnp.zeros((2, 1, 2, 4)),
                scale * jnp.eye(2),
                jnp.diag(jnp.array([1.0, 1.5, 2.0, 2.5])),
            )
        if family == "LowRankMultivariateNormal":
            return dist.LowRankMultivariateNormal(
                loc, scale * jnp.ones((4, 2)) / 10, jnp.ones(4)
            )
        if family == "MultivariateStudentT":
            return dist.MultivariateStudentT(5.0 + scale, loc, scale * jnp.eye(4))
        if family in ("WishartCholesky", "InverseWishartCholesky"):
            return getattr(dist, family)(
                location + jnp.full((2, 1), 8.0), scale_tril=scale * jnp.eye(3)
            )
        if family in ("LKJ", "LKJCholesky"):
            return getattr(dist, family)(3, location + scale + jnp.ones((2, 1)))
        return dist.GaussianStateSpace(
            3,
            jnp.array([[0.8, 0.1], [0.0, 0.9]]),
            scale_tril=scale * jnp.eye(2),
            initial_value=location + jnp.zeros((2, 1, 2)),
        )

    mapped = jax.vmap(make)(locations, scales)
    assert mapped.batch_shape == (3, 2, 1)
    values = mapped.sample(random.key(1))
    assert values.shape == mapped.batch_shape + mapped.event_shape
    assert_allclose(
        mapped.log_prob(values),
        jax.vmap(lambda loc, scale, x: make(loc, scale).log_prob(x))(
            locations, scales, values
        ),
        rtol=5e-5,
        atol=5e-5,
    )
    for name in ("mean", "variance"):
        try:
            actual = getattr(mapped, name)
        except NotImplementedError:
            continue
        expected = jax.vmap(lambda loc, scale: getattr(make(loc, scale), name))(
            locations, scales
        )
        assert_allclose(actual, expected, rtol=5e-5, atol=5e-5)


def test_lowrank_mean_broadcasts_covariance_batch_dimensions():
    loc = jnp.array([1.0, 3.0, 5.0])
    factor = jnp.array([[[0.1], [0.2], [0.3]], [[0.4], [0.5], [0.6]]])

    def make(offset):
        return dist.LowRankMultivariateNormal(loc + offset, factor, jnp.ones(3))

    native = make(0.0)
    assert_array_equal(native.mean, jnp.broadcast_to(loc, (2, 3)))
    offsets = jnp.array([0.0, 10.0, 20.0, 30.0])
    mapped = jax.vmap(make)(offsets)
    expected = jnp.broadcast_to(loc + offsets[:, None, None], (4, 2, 3))
    assert_array_equal(mapped.mean, expected)
    assert_array_equal(jax.vmap(lambda d: d.mean)(mapped), expected)


def test_soft_laplace_moments_broadcast_all_parameter_batch_dimensions():
    loc = jnp.array([1.0, 3.0, 5.0])
    scale = jnp.array([[0.5], [2.0]])

    def make(offset):
        return dist.SoftLaplace(loc + offset, scale)

    native = make(0.0)
    expected_variance = jnp.broadcast_to((jnp.pi / 2 * scale) ** 2, (2, 3))
    assert_array_equal(native.mean, jnp.broadcast_to(loc, (2, 3)))
    assert_allclose(native.variance, expected_variance)
    offsets = jnp.array([0.0, 10.0, 20.0, 30.0])
    mapped = jax.vmap(make)(offsets)
    expected_mean = jnp.broadcast_to(loc + offsets[:, None, None], (4, 2, 3))
    assert_array_equal(mapped.mean, expected_mean)
    assert_allclose(mapped.variance, jnp.broadcast_to(expected_variance, (4, 2, 3)))
