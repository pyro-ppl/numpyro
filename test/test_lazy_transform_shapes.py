# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import jax
import jax.numpy as jnp

import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.distributions.flows import InverseAutoregressiveTransform
from numpyro.distributions.transforms import (
    AffineTransform,
    CatTransform,
    ComposeTransform,
    ExpTransform,
    IdentityTransform,
    IndependentTransform,
    LowerCholeskyAffine,
    PermuteTransform,
    PowerTransform,
    RecursiveLinearTransform,
    ReshapeTransform,
    SimplexToOrderedTransform,
)


def constant_arn(x):
    return jnp.zeros_like(x), jnp.full_like(x, 0.7)


def shared_arn(x):
    return jnp.zeros(3), jnp.array([0.1, 0.2, 0.3])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: AffineTransform(0.3, 1.7),
        lambda: PowerTransform(1.7),
        lambda: SimplexToOrderedTransform(0.3),
        lambda: InverseAutoregressiveTransform(shared_arn, -2.0, 3.0),
    ],
)
def test_scalar_transform_shape_reads_are_metadata_only(factory):
    transform = factory()
    fields = transform.__dict__.copy()

    def read_shapes(t):
        shape = t.forward_shape((2, 3))
        return t.inverse_shape(shape)

    assert read_shapes(transform) == (2, 3)
    assert not jax.make_jaxpr(read_shapes)(transform).jaxpr.eqns
    assert not jax.make_jaxpr(lambda: read_shapes(transform))().jaxpr.eqns
    assert transform.__dict__ == fields


TRANSFORMS = [
    pytest.param(lambda p: AffineTransform(p, 1.7), (2,), False, id="affine"),
    pytest.param(
        lambda p: AffineTransform(p, 1.7, domain=constraints.interval(0, 2)),
        (2,),
        False,
        id="affine-domain",
    ),
    pytest.param(
        lambda p: ExpTransform(domain=constraints.interval(-p, 2)),
        (2,),
        False,
        id="exp-domain",
    ),
    pytest.param(lambda p: PowerTransform(p + 1), (2,), False, id="power"),
    pytest.param(
        lambda p: LowerCholeskyAffine(jnp.full(3, p), jnp.eye(3) * 1.4),
        (2, 3),
        False,
        id="matrix-affine",
    ),
    pytest.param(
        lambda p: LowerCholeskyAffine(jnp.full(3, p), jnp.eye(3) * 1.4).inv,
        (2, 3),
        False,
        id="inverse",
    ),
    pytest.param(
        lambda p: SimplexToOrderedTransform(p), (2, 3), True, id="simplex-anchor"
    ),
    pytest.param(
        lambda p: RecursiveLinearTransform(jnp.eye(3) * p, jnp.ones(3) * 0.1),
        (2, 4, 3),
        False,
        id="recursive-linear",
    ),
    pytest.param(
        lambda p: IndependentTransform(AffineTransform(p, 1.3), 1),
        (2, 3),
        False,
        id="independent",
    ),
    pytest.param(
        lambda p: ComposeTransform([AffineTransform(p, 0.7), ExpTransform()]),
        (2, 3),
        False,
        id="compose",
    ),
    pytest.param(
        lambda p: CatTransform(
            [AffineTransform(p, 1.2), ExpTransform()], dim=-1, lengths=[2, 2]
        ),
        (2, 4),
        False,
        id="cat-negative-axis",
    ),
    pytest.param(
        lambda p: CatTransform(
            [AffineTransform(p, 1.2), ExpTransform()], dim=1, lengths=[2, 2]
        ),
        (2, 4),
        False,
        id="cat-positive-axis",
    ),
    pytest.param(
        lambda p: InverseAutoregressiveTransform(constant_arn, log_scale_max_clip=p),
        (2, 3),
        False,
        id="flow-clipping",
    ),
]


@pytest.mark.parametrize("factory,shape,simplex", TRANSFORMS)
@pytest.mark.parametrize("depth", [1, 2])
def test_transform_mapping_matches_per_slice(factory, shape, simplex, depth):
    params = jnp.array([0.2, 0.4, 0.6])
    if depth == 2:
        params = jnp.stack([params, params + 0.1])
    values = jnp.linspace(0.2, 0.9, 5 * params.size * np.prod(shape))
    values = values.reshape((5,) + params.shape + shape)
    if simplex:
        values /= values.sum(-1, keepdims=True)

    def make(p):
        return factory(p)._with_shape(shape)

    for _ in range(depth):
        make = jax.vmap(make)
    transform = jax.jit(make)(params)

    def apply(p, x):
        t = factory(p)
        y = t(x)
        return y, t.log_abs_det_jacobian(x, y)

    expected = apply
    for _ in range(depth):
        expected = jax.vmap(expected)
    expected_y, expected_logdet = jax.vmap(expected, in_axes=(None, 0))(params, values)
    y = jax.jit(lambda t, x: t(x))(transform, values)
    assert_allclose(y, expected_y, rtol=2e-6, atol=2e-6)
    assert_allclose(transform.inv(y), values, rtol=2e-5, atol=2e-5)
    assert_allclose(
        transform.log_abs_det_jacobian(values, y),
        expected_logdet,
        rtol=2e-6,
        atol=2e-6,
    )
    assert transform.forward_shape(values.shape) == y.shape
    assert transform.inverse_shape(y.shape) == values.shape


@pytest.mark.parametrize("depth", [1, 2])
def test_batched_permutations(depth):
    permutations = jnp.array([[2, 0, 1], [1, 2, 0], [0, 2, 1]])
    if depth == 2:
        permutations = jnp.stack([permutations, jnp.flip(permutations, -1)])
    shape = permutations.shape[:-1] + (2, 3)
    values = jnp.arange(5 * np.prod(shape), dtype=float).reshape((5,) + shape)

    def make(p):
        return PermuteTransform(p)._with_shape((2, 3))

    def expected(p, x):
        return x[..., p]

    for _ in range(depth):
        make = jax.vmap(make)
        expected = jax.vmap(expected)
    transform = jax.jit(make)(permutations)
    expected_y = jax.vmap(expected, in_axes=(None, 0))(permutations, values)
    y = transform(values)
    assert_array_equal(y, expected_y)
    assert_array_equal(transform.inv(y), values)
    assert_array_equal(
        transform.log_abs_det_jacobian(values, y),
        jnp.zeros(shape[:-1])[None].repeat(5, 0),
    )
    assert transform.forward_shape(values.shape) == y.shape
    assert transform.inverse_shape(y.shape) == values.shape


def test_permutation_parameter_broadcast_shape():
    transform = PermuteTransform(jnp.array([[2, 0, 1], [1, 2, 0]]))
    x = jnp.array([10.0, 20.0, 30.0])
    y = transform(x)
    assert_array_equal(y, jnp.array([[30.0, 10.0, 20.0], [20.0, 30.0, 10.0]]))
    assert_array_equal(transform.inv(y), jnp.broadcast_to(x, (2, 3)))
    assert transform.forward_shape(x.shape) == y.shape


def test_inverse_composed_shape_changing_transform():
    def make(p):
        return ComposeTransform(
            [AffineTransform(p, 1.3), ReshapeTransform((2, 3), (6,))]
        ).inv

    params = jnp.array([0.2, 0.4, 0.6])
    transform = jax.vmap(lambda p: make(p)._with_shape((4, 2, 3)))(params)
    values = jnp.linspace(-1, 1, 5 * 3 * 4 * 2 * 3).reshape(5, 3, 4, 2, 3)
    expected = jax.vmap(jax.vmap(lambda p, x: make(p)(x)), in_axes=(None, 0))(
        params, values
    )
    assert_allclose(transform(values), expected)
    assert_allclose(transform.inv(expected), values, atol=1e-7)
    assert transform.forward_shape(values.shape) == expected.shape


def test_cat_parameter_broadcast_shape():
    transform = CatTransform(
        [AffineTransform(jnp.array([[1.0], [2.0]]), 1.5), ExpTransform()],
        dim=-1,
        lengths=[2, 1],
    )
    values = jnp.array([0.1, 0.2, 0.3])
    y, intermediates = transform.call_with_intermediates(values)
    assert y.shape == (2, 3)
    assert transform.forward_shape(values.shape) == y.shape
    assert transform.inverse_shape(y.shape) == y.shape
    expected = jnp.concatenate(
        [jnp.array([[1.0], [2.0]]) + 1.5 * values[:2], jnp.full((2, 1), jnp.exp(0.3))],
        -1,
    )
    assert_allclose(transform(values), expected)
    assert_allclose(y, expected)
    assert_allclose(transform.inv(y), jnp.broadcast_to(values, y.shape), atol=1e-7)
    assert_allclose(
        transform.log_abs_det_jacobian(values, y, intermediates),
        jnp.broadcast_to(jnp.array([jnp.log(1.5), jnp.log(1.5), 0.3]), y.shape),
    )


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("shared_permutation", [False, True])
def test_mapped_permuted_distribution(depth, shared_permutation):
    loc = jnp.arange(18.0).reshape(3, 2, 3) / 10
    permutations = jnp.array([[2, 0, 1], [1, 2, 0], [0, 2, 1]])
    if depth == 2:
        loc = jnp.stack([loc, loc + 0.3])
        permutations = jnp.stack([permutations, jnp.flip(permutations, -1)])
    if shared_permutation:
        permutations = jnp.array([2, 0, 1])

    def make(loc, permutation):
        return dist.TransformedDistribution(
            dist.Normal(loc, jnp.array([0.7, 1.1, 1.3])).to_event(1),
            PermuteTransform(permutation),
        )

    def evaluate(loc, permutation, value):
        return make(loc, permutation).log_prob(value)

    make_mapped = make
    evaluate_mapped = evaluate
    permutation_axis = None if shared_permutation else 0
    for _ in range(depth):
        make_mapped = jax.vmap(make_mapped, in_axes=(0, permutation_axis))
        evaluate_mapped = jax.vmap(evaluate_mapped, in_axes=(0, permutation_axis, 0))
    distribution = jax.jit(make_mapped)(loc, permutations)
    assert distribution.batch_shape == loc.shape[:-1]
    assert distribution.event_shape == (3,)
    values, intermediates = distribution.sample_with_intermediates(
        jax.random.key(0), (5,)
    )
    assert values.shape == (5,) + loc.shape
    expected = jax.vmap(evaluate_mapped, in_axes=(None, None, 0))(
        loc, permutations, values
    )
    assert_allclose(distribution.log_prob(values), expected, rtol=1e-6, atol=1e-6)
    assert_allclose(
        distribution.log_prob(values, intermediates), expected, rtol=1e-6, atol=1e-6
    )


def test_mapped_affine_support_and_cdf():
    def make(p):
        return dist.TransformedDistribution(
            dist.Uniform(jnp.zeros(2), jnp.ones(2)),
            AffineTransform(p, p + 1, domain=constraints.interval(0.0, 1.0)),
        )

    params = jnp.array([0.2, 0.4, 0.6])
    distribution = jax.jit(jax.vmap(make))(params)
    values = distribution.icdf(jnp.full((5, 3, 2), 0.3))
    expected = params[:, None] + (params[:, None] + 1) * 0.3
    assert_allclose(values, jnp.broadcast_to(expected, values.shape))
    assert jnp.all(distribution.support(values))
    assert not jnp.any(distribution.support(jnp.full(values.shape, -1.0)))
    assert_allclose(distribution.cdf(values), 0.3, atol=1e-7)
    assert_allclose(
        distribution.log_prob(values),
        jnp.broadcast_to(-jnp.log(params[:, None] + 1), values.shape),
    )


def test_expanded_flow_intermediates_with_shared_network_outputs():
    distribution = dist.TransformedDistribution(
        dist.Normal(jnp.zeros((2, 3)), 1).to_event(1),
        InverseAutoregressiveTransform(shared_arn),
    ).expand((4, 2))
    values, intermediates = distribution.sample_with_intermediates(
        jax.random.key(0), (5,)
    )
    assert values.shape == (5, 4, 2, 3)
    assert_allclose(
        distribution.log_prob(values, intermediates),
        distribution.log_prob(values),
        rtol=1e-6,
        atol=1e-6,
    )


CONSTRAINTS = [
    pytest.param(lambda p: constraints.interval(p, p + 1), (2, 3), id="interval"),
    pytest.param(lambda p: constraints.greater_than(p), (2, 3), id="greater-than"),
    pytest.param(lambda p: constraints.less_than(p), (2, 3), id="less-than"),
    pytest.param(
        lambda p: constraints.integer_interval(p, p + 1), (2, 3), id="integer-interval"
    ),
    pytest.param(
        lambda p: constraints.integer_greater_than(p), (2, 3), id="integer-greater-than"
    ),
    pytest.param(lambda p: constraints.multinomial(p), (2, 3), id="multinomial"),
    pytest.param(
        lambda p: constraints.independent(constraints.interval(p, p + 1), 1),
        (2, 3),
        id="independent",
    ),
    pytest.param(
        lambda p: constraints.cat(
            [constraints.interval(p, p + 1), constraints.positive],
            dim=1,
            lengths=[2, 1],
        ),
        (2, 3),
        id="cat",
    ),
]


@pytest.mark.parametrize("factory,shape", CONSTRAINTS)
def test_mapped_constraint_bounds(factory, shape):
    params = jnp.array([0.0, 1.0, 2.0])
    values = jnp.arange(5 * 3 * np.prod(shape)).reshape((5, 3) + shape) % 4
    constraint = jax.vmap(lambda p: factory(p)._with_shape(shape))(params)
    expected = jax.vmap(jax.vmap(lambda p, x: factory(p)(x)), in_axes=(None, 0))(
        params, values
    )
    assert_array_equal(jax.jit(lambda c, x: c(x))(constraint, values), expected)
    feasible = constraint.feasible_like(values)
    assert jnp.all(constraint(feasible))


def test_shape_alignment_preserves_original_and_singletons():
    class CustomAffine(AffineTransform):
        pass

    original = CustomAffine(2.0, 3.0, domain=constraints.interval(-1.0, 1.0))
    old_inverse = original.inv
    aligned = original._with_shape((4, 2))
    assert type(aligned) is CustomAffine
    assert aligned is not original
    assert jnp.shape(original.loc) == ()
    assert jnp.shape(original.domain.lower_bound) == ()
    assert original.inv is old_inverse
    assert aligned.inv.inv is aligned
    aligned_inverse = old_inverse._with_shape((4, 2))
    assert aligned_inverse.inv.inv is aligned_inverse
    assert original.inv is old_inverse
    parameter_free = IdentityTransform().inv
    aligned_parameter_free = parameter_free._with_shape((4, 2))
    assert aligned_parameter_free.inv.inv is aligned_parameter_free
    assert parameter_free.inv.inv is parameter_free
    for constraint in (
        constraints.positive,
        constraints.unit_interval,
        constraints.real_vector,
        constraints.nonnegative_integer,
    ):
        assert constraint._with_shape((4, 2)) is constraint
