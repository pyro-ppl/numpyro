# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

"""Numerical checks for compositions whose parameters have unequal batch ranks."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import jax
from jax import random
import jax.numpy as jnp

import numpyro.distributions as dist
from numpyro.distributions.batch_util import vmap_over


@pytest.mark.parametrize("family", ["same", "general"])
@pytest.mark.parametrize("vary", ["weights", "components", "joint", "bounds"])
def test_mapped_mixture_parameters(family, vary):
    def make(a):
        weights = jax.nn.softmax(
            jnp.array([a if vary in ("weights", "joint") else 0.2, -0.4])
        )
        loc = (a if vary in ("components", "joint") else 0.3) + jnp.array([-0.5, 1.0])
        mixing = dist.Categorical(probs=weights)
        if family == "same":
            components = dist.Normal(
                jnp.stack([loc, loc + 2], -1), jnp.array([0.7, 1.2])
            )
            return dist.MixtureSameFamily(mixing, components)
        bound = 10 + (a if vary == "bounds" else 0.0)
        return dist.MixtureGeneral(
            mixing,
            [dist.Normal(loc, 0.7), dist.Normal(2.0, 1.2)],
            support=dist.constraints.interval(-bound, bound),
        )

    args = jnp.array([0.1, 0.7, 1.3])
    mapped = jax.jit(jax.vmap(make))(args)
    slices = [make(a) for a in args]
    assert mapped.batch_shape == (3, 2)
    assert_allclose(mapped.mean, jnp.stack([d.mean for d in slices]), rtol=1e-6)
    assert_allclose(mapped.variance, jnp.stack([d.variance for d in slices]), rtol=1e-6)
    value = jnp.arange(6.0).reshape(3, 2) / 5
    for operation in ("log_prob", "cdf", "support"):
        actual = getattr(mapped, operation)(value)
        expected = jnp.stack([getattr(d, operation)(v) for d, v in zip(slices, value)])
        assert_allclose(actual, expected, rtol=1e-6)
    assert mapped.sample(random.key(0), (4,)).shape == (4, 3, 2)
    component = (
        mapped.component_distribution
        if family == "same"
        else mapped.component_distributions[0]
    )
    assert type(component) is dist.Normal
    actual_grad = jax.grad(lambda a: jax.vmap(make)(a).log_prob(value).sum())(args)
    expected_grad = jax.vmap(jax.grad(lambda a, v: make(a).log_prob(v).sum()))(
        args, value
    )
    assert_allclose(actual_grad, expected_grad, atol=1e-6)


@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("vary", ["marginals", "correlation", "joint"])
def test_mapped_copula_parameters(beta, vary):
    def make(a):
        marginal_a = a if vary in ("marginals", "joint") else 0.4
        rho = a / 2 if vary in ("correlation", "joint") else 0.2
        chol = jnp.array([[1.0, 0.0], [rho, jnp.sqrt(1 - rho**2)]])
        if beta:
            return dist.GaussianCopulaBeta(
                marginal_a + jnp.array([2.0, 3.0]), 4.0, correlation_cholesky=chol
            )
        return dist.GaussianCopula(
            dist.Normal(marginal_a + jnp.array([-0.5, 0.7]), 1.2),
            correlation_cholesky=chol,
        )

    args = jnp.array([0.1, 0.5, 0.8])
    mapped = jax.jit(jax.vmap(make))(args)
    slices = [make(a) for a in args]
    assert mapped.batch_shape == (3,)
    assert mapped.event_shape == (2,)
    for operation in ("mean", "variance"):
        assert_allclose(
            getattr(mapped, operation),
            jnp.stack([getattr(d, operation) for d in slices]),
            rtol=1e-6,
        )
    value = jnp.array([[0.2, 0.4], [0.5, 0.3], [0.6, 0.7]])
    assert_allclose(
        mapped.log_prob(value),
        jnp.stack([d.log_prob(v) for d, v in zip(slices, value)]),
        rtol=1e-5,
    )
    assert_array_equal(
        mapped.support(value), jnp.stack([d.support(v) for d, v in zip(slices, value)])
    )
    assert mapped.sample(random.key(0), (4,)).shape == (4, 3, 2)


@pytest.mark.parametrize("event_dim", [0, 1])
def test_mapped_delta_log_density_expands_point(event_dim):
    density = jnp.arange(6.0).reshape(3, 2)
    point = jnp.array([1.0, 2.0])

    def make(a):
        return dist.Delta(point, a, event_dim=event_dim)

    mapped = jax.jit(jax.vmap(make))(density)
    slices = [make(a) for a in density]
    assert mapped.batch_shape == (3, 2)
    assert mapped.event_shape == (2,) * event_dim
    expected_mean = jnp.stack([d.mean for d in slices])
    assert_array_equal(mapped.mean, expected_mean)
    assert_array_equal(mapped.sample(None), expected_mean)
    assert_array_equal(mapped.log_prob(expected_mean), density)
    assert_array_equal(mapped.variance, np.zeros(mapped.shape()))


def test_delta_sequence_point_has_leading_batch_axes_after_vmap():
    means = jnp.arange(6.0).reshape(3, 2)
    delta = jax.vmap(lambda mean: dist.Delta([1.0, 2.0], mean))(means)
    assert delta.batch_shape == (3, 2)
    assert_array_equal(delta.sample(None), np.broadcast_to([1.0, 2.0], (3, 2)))
    assert_array_equal(delta.log_prob(delta.sample(None)), means)


def test_mixture_alignment_preserves_inputs_and_validation():
    mixing = dist.Categorical(probs=jnp.array([0.3, 0.7]))
    shared = dist.Normal(0.0, 1.0, validate_args=True)
    batched = dist.Normal(jnp.array([-1.0, 2.0]), 1.0)
    original = dict(shared.__dict__)
    mixture = dist.MixtureGeneral(mixing, [shared, batched])
    assert mixture.component_distributions[0] is not shared
    assert type(mixture.component_distributions[0]) is type(shared)
    assert mixture.component_distributions[0]._validate_args is True
    assert shared.__dict__ == original
    assert shared.batch_shape == ()
    assert mixture.component_distributions[0].loc.shape == (1,)


@pytest.mark.parametrize("parameter", ["correlation_matrix", "correlation_cholesky"])
def test_copula_selective_correlation_axis(parameter):
    rho = jnp.array([-0.3, 0.2, 0.7])
    ones, zeros = jnp.ones_like(rho), jnp.zeros_like(rho)
    if parameter == "correlation_matrix":
        matrices = jnp.array([[ones, rho], [rho, ones]]).swapaxes(-1, -2)
    else:
        matrices = jnp.array([[ones, zeros], [rho, jnp.sqrt(1 - rho**2)]]).swapaxes(
            -1, -2
        )

    def make(matrix):
        return dist.GaussianCopula(
            dist.Normal(jnp.array([0.2, -0.4]), 1.0), **{parameter: matrix}
        )

    axes = vmap_over(make(matrices[:, 0]), **{parameter: 1})
    container = jax.vmap(make, in_axes=1, out_axes=axes)(matrices)
    value = jnp.array([0.1, 0.6])
    actual = jax.vmap(lambda d: d.log_prob(value), in_axes=(axes,))(container)
    expected = jax.vmap(lambda matrix: make(matrix).log_prob(value), in_axes=1)(
        matrices
    )
    assert_allclose(actual, expected, rtol=1e-6)
