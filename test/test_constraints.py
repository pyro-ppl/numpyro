# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from collections import namedtuple

import numpy as np
from numpy.testing import assert_allclose
import pytest

import jax
from jax import jit, vmap
import jax.numpy as jnp

import numpyro.distributions as dist
from numpyro.distributions import constraints

SINGLETON_CONSTRAINTS = {
    "boolean": constraints.boolean,
    "circular": constraints.circular,
    "complex": constraints.complex,
    "corr_cholesky": constraints.corr_cholesky,
    "corr_matrix": constraints.corr_matrix,
    "extended_real": constraints.extended_real,
    "l1_ball": constraints.l1_ball,
    "lower_cholesky": constraints.lower_cholesky,
    "scaled_unit_lower_cholesky": constraints.scaled_unit_lower_cholesky,
    "nonnegative": constraints.nonnegative,
    "nonnegative_integer": constraints.nonnegative_integer,
    "ordered_vector": constraints.ordered_vector,
    "positive": constraints.positive,
    "positive_definite": constraints.positive_definite,
    "positive_semidefinite": constraints.positive_semidefinite,
    "positive_integer": constraints.positive_integer,
    "positive_ordered_vector": constraints.positive_ordered_vector,
    "real": constraints.real,
    "real_vector": constraints.real_vector,
    "real_matrix": constraints.real_matrix,
    "simplex": constraints.simplex,
    "softmax_logits": constraints.softmax_logits,
    "softplus_lower_cholesky": constraints.softplus_lower_cholesky,
    "softplus_positive": constraints.softplus_positive,
    "sphere": constraints.sphere,
    "unit_interval": constraints.unit_interval,
}

_a = np.asarray


class T(namedtuple("TestCase", ["constraint_cls", "params", "kwargs"])):
    pass


PARAMETRIZED_CONSTRAINTS = {
    "dependent": T(
        type(constraints.dependent), (), dict(is_discrete=True, event_dim=2)
    ),
    "greater_than": T(constraints.greater_than, (_a(0.0),), dict()),
    "greater_than_eq": T(constraints.greater_than_eq, (_a(0.0),), dict()),
    "less_than": T(constraints.less_than, (_a(-1.0),), dict()),
    "less_than_eq": T(constraints.less_than_eq, (_a(-1.0),), dict()),
    "independent": T(
        constraints.independent,
        (constraints.greater_than(np.zeros((2,))),),
        dict(reinterpreted_batch_ndims=1),
    ),
    "integer_interval": T(constraints.integer_interval, (_a(-1), _a(1)), dict()),
    "integer_greater_than": T(constraints.integer_greater_than, (_a(1),), dict()),
    "interval": T(constraints.interval, (_a(-1.0), _a(1.0)), dict()),
    "multinomial": T(
        constraints.multinomial,
        (_a(1.0),),
        dict(),
    ),
    "open_interval": T(constraints.open_interval, (_a(-1.0), _a(1.0)), dict()),
    "zero_sum": T(constraints.zero_sum, (), dict(event_dim=1)),
}

# TODO: BijectorConstraint


@pytest.mark.parametrize(
    "constraint", SINGLETON_CONSTRAINTS.values(), ids=SINGLETON_CONSTRAINTS.keys()
)
def test_singleton_constraint_pytree(constraint):
    # test that singleton constraints objects can be used as pytrees
    def in_cst(constraint, x):
        return x**2

    def out_cst(constraint, x):
        return constraint

    jitted_in_cst = jit(in_cst)
    jitted_out_cst = jit(out_cst)

    assert jitted_in_cst(constraint, 1.0) == 1.0
    assert jitted_out_cst(constraint, 1.0) == constraint

    assert jnp.allclose(
        vmap(in_cst, in_axes=(None, 0), out_axes=0)(constraint, jnp.ones(3)),
        jnp.ones(3),
    )

    assert (
        vmap(out_cst, in_axes=(None, 0), out_axes=None)(constraint, jnp.ones(3))
        is constraint
    )


@pytest.mark.parametrize(
    "cls, cst_args, cst_kwargs",
    PARAMETRIZED_CONSTRAINTS.values(),
    ids=PARAMETRIZED_CONSTRAINTS.keys(),
)
def test_parametrized_constraint_pytree(cls, cst_args, cst_kwargs):
    constraint = cls(*cst_args, **cst_kwargs)

    # test that singleton constraints objects can be used as pytrees
    def in_cst(constraint, x):
        return x**2

    def out_cst(constraint, x):
        return constraint

    jitted_in_cst = jit(in_cst)
    jitted_out_cst = jit(out_cst)

    assert jitted_in_cst(constraint, 1.0) == 1.0
    assert jitted_out_cst(constraint, 1.0).eq(constraint)

    assert jnp.allclose(
        vmap(in_cst, in_axes=(None, 0), out_axes=0)(constraint, jnp.ones(3)),
        jnp.ones(3),
    )

    assert vmap(out_cst, in_axes=(None, 0), out_axes=None)(constraint, jnp.ones(3)).eq(
        constraint
    )

    if len(cst_args) > 0:
        # test creating and manipulating vmapped constraints
        vmapped_cst_args = jax.tree.map(lambda x: x[None], cst_args)

        vmapped_csts = jit(vmap(lambda args: cls(*args, **cst_kwargs), in_axes=(0,)))(
            vmapped_cst_args
        )
        assert vmap(lambda x: x.eq(constraint), in_axes=0)(vmapped_csts).all()

        twice_vmapped_cst_args = jax.tree.map(lambda x: x[None], vmapped_cst_args)

        vmapped_csts = jit(
            vmap(
                vmap(lambda args: cls(*args, **cst_kwargs), in_axes=(0,)),
                in_axes=(0,),
            ),
        )(twice_vmapped_cst_args)
        assert vmap(vmap(lambda x: x.eq(constraint), in_axes=0), in_axes=0)(
            vmapped_csts
        ).all()


@pytest.mark.parametrize(
    "cls, cst_args, cst_kwargs",
    PARAMETRIZED_CONSTRAINTS.values(),
    ids=PARAMETRIZED_CONSTRAINTS.keys(),
)
def test_parametrized_constraint_eq(cls, cst_args, cst_kwargs):
    constraint = cls(*cst_args, **cst_kwargs)
    constraint2 = cls(*cst_args, **cst_kwargs)
    assert constraint.eq(constraint2)
    assert constraint != 1

    # check that equality checks are robust to constraints parametrized
    # by abstract values
    @jit
    def check_constraints(c1, c2):
        return c1.eq(c2)

    assert check_constraints(constraint, constraint2)


@pytest.mark.parametrize(
    "constraint", SINGLETON_CONSTRAINTS.values(), ids=SINGLETON_CONSTRAINTS.keys()
)
def test_singleton_constraint_eq(constraint):
    assert constraint == constraint
    assert constraint != 1

    # check that equality checks are robust to constraints parametrized
    # by abstract values
    @jit
    def check_constraints(c1, c2):
        return c1.eq(c2)

    assert check_constraints(constraint, constraint)


@pytest.mark.parametrize(
    "logits, expected",
    [
        ([-np.inf, 0.0], True),  # a zero-probability category
        ([np.inf, 0.0], False),  # softmax normalizer is inf - inf
        ([-np.inf, -np.inf], False),  # no normalizer, like simplex rejects [0, 0]
        ([np.nan, 0.0], False),
    ],
    ids=["neg_inf", "pos_inf", "all_neg_inf", "nan"],
)
def test_softmax_logits(logits, expected):
    assert constraints.softmax_logits(logits) == expected  # any array-like
    # batched along the event dimension
    batched = np.array([logits, [0.0, 1.0]])
    assert (constraints.softmax_logits(batched) == [expected, True]).all()


@pytest.mark.parametrize(
    "constraint, other, expected",
    [
        (constraints.positive, constraints.real, True),
        (constraints.real, constraints.positive, False),
        (constraints.unit_interval, constraints.positive, True),
        (constraints.unit_interval, constraints.interval(0.0, 1.0), True),
        (constraints.interval(-1.0, 1.0), constraints.positive, False),
        (constraints.less_than(0.0), constraints.real, True),
        (constraints.less_than(0.0), constraints.positive, False),
        (constraints.nonnegative_integer, constraints.nonnegative, True),
        (constraints.integer_interval(0, 3), constraints.greater_than(1), False),
        (constraints.real_vector, constraints.real, True),
        (constraints.real_vector, constraints.positive, False),
        (constraints.positive, constraints.real_vector, True),
        (
            constraints.interval(np.array([0.0, -1.0]), 1.0),
            constraints.positive,
            False,
        ),
        (constraints.interval(np.array([0.0, 1.0]), 2.0), constraints.positive, True),
        # unrelated constraints cannot be decided
        (constraints.simplex, constraints.real_vector, None),
        (constraints.real, constraints.simplex, None),
        (constraints.corr_matrix, constraints.corr_matrix, True),
        (constraints.simplex, constraints.unit_interval, None),
        (constraints.real, constraints.extended_real, True),
        # end points are ignored
        (constraints.nonnegative, constraints.positive, True),
        (constraints.interval(0.0, 1.0), constraints.open_interval(0.0, 1.0), True),
        # a continuous constraint is never within a discrete one
        (constraints.positive, constraints.nonnegative_integer, None),
        (constraints.unit_interval, constraints.integer_interval(0, 1), None),
    ],
)
def test_bounds_within(constraint, other, expected):
    assert constraint._bounds_within(other) is expected


def test_bounds_within_traced_bounds():
    @jit
    def bounds_within(lower):
        return constraints.greater_than(lower)._bounds_within(constraints.positive)

    assert bounds_within(1.0) is None

    @jit
    def bounds_within_strict(lower):
        return constraints.greater_than(lower)._bounds_within(
            constraints.positive, strict=True
        )

    with pytest.raises(RuntimeError, match="inside jitted code"):
        bounds_within_strict(1.0)


@pytest.mark.parametrize("scale", [1.0, 100.0, 1e4])
def test_positive_definite_circulant_vector(scale):
    # squared exponential kernel with a nugget on a periodic grid of 64 points
    n = 64
    lag = np.minimum(np.arange(n), n - np.arange(n))
    row = np.exp(-0.5 * (lag / 5.0) ** 2)
    row[0] += 0.1
    row = jnp.asarray(scale * row, dtype=jnp.float32)
    constraint = constraints.positive_definite_circulant_vector

    # one result per row, whatever the scale of the covariance
    assert constraint(row).shape == ()
    assert constraint(row)
    assert constraint(np.asarray(row))
    # an asymmetric row and a row with negative eigenvalues are rejected
    batch = jnp.stack([row, jnp.roll(row, 1), row.at[0].set(-scale)])
    assert constraint(batch).tolist() == [True, False, False]
    assert constraint(np.asarray(batch)).tolist() == [True, False, False]

    d = dist.CirculantNormal(jnp.zeros(n), covariance_row=row, validate_args=True)
    assert_allclose(d.variance, row[0], rtol=1e-6)
