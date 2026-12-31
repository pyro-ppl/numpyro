# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import inspect

from packaging.version import Version
import pytest

import jax
from jax.api_util import flatten_fun_nokwargs
from jax.extend.core.primitives import call_p, closed_call_p
import jax.extend.linear_util as lu
import jax.numpy as jnp

try:
    from jax.api_util import debug_info
except ImportError:
    debug_info = None

from numpyro.ops.provenance import eval_provenance

_JAX_SUBFUNS_API = Version(jax.__version__) >= Version("0.9.2")
_JAX_CALL_JAXPR_API = Version(jax.__version__) >= Version("0.11.1")


def _call_bind(primitive, fn, *args):
    if _JAX_CALL_JAXPR_API:
        call_jaxpr = jax.make_jaxpr(fn.call_wrapped)(*args)
        return primitive.bind(*args, call_jaxpr=call_jaxpr)
    if _JAX_SUBFUNS_API:
        return primitive.bind(*args, subfuns=(fn,))
    return primitive.bind(fn, *args)


@pytest.mark.parametrize(
    "f, inputs, expected_output",
    [
        (lambda a, b: a + 1, ("a", "b"), {"a"}),
        (lambda a, b: jax.scipy.special.xlogy(a, b), ("a", "b"), {"a", "b"}),
        (lambda a, b, c: a + b, ("a", "b", "c"), {"a", "b"}),
        (
            lambda a, b: {"sum": a + b, "zero": 0},
            ("a", "b"),
            {"sum": {"a", "b"}, "zero": set()},
        ),
    ],
)
def test_provenance(f, inputs, expected_output):
    inputs = {p: 0 for p in inspect.getfullargspec(f).args}
    assert eval_provenance(f, **inputs) == expected_output


def test_provenance_const():
    def f(x):
        with jax.ensure_compile_time_eval():
            y = jnp.ones(4)
        return x + y

    jaxpr = jax.make_jaxpr(f)(jnp.zeros((3, 4), jnp.float32))
    assert len(jaxpr.consts) == 1
    assert eval_provenance(f, x=3) == {"x"}


def test_provenance_closed_over_const():
    const = jnp.arange(5.0)

    assert eval_provenance(lambda x: const * x, x=1.0) == {"x"}


def test_provenance_fori():
    def f(x, y, z):
        del z
        return jax.lax.fori_loop(0, 5, lambda _, x: x + y, x)

    assert eval_provenance(f, x=3, y=2, z=1) == {"x", "y"}


def test_provenance_scan():
    n = jnp.array(3)

    def f(x, y, z):
        def step(carry, z):
            a, b = carry
            return (a + x, b + a), (a, b, -z, n, 3)

        return jax.lax.scan(step, (0.0, y), z)[1]

    # b depends on x only through the carry a; n and 3 are constant
    expected = ({"x"}, {"x", "y"}, {"z"}, set(), set())
    assert eval_provenance(f, x=1.0, y=2.0, z=jnp.ones(5)) == expected


def test_provenance_vmap():
    def f(x, y):
        del x
        return jax.vmap(jnp.sin)(y)

    assert eval_provenance(f, x=3, y=jnp.ones(3)) == {"y"}


def test_provenance_pytree_in():
    def f(x, y):
        return x["v"] * y, x["u"]

    assert eval_provenance(f, x={"v": 2, "u": 1}, y=1) == ({"x", "y"}, {"x"})


def id_fn(x):
    return x


def test_provenance_call():
    def identity(x):
        args, in_tree = jax.tree.flatten((x,))
        id_info = (
            dict(debug_info=debug_info("identity", id_fn, x, {}))
            if debug_info is not None
            else {}
        )
        fn, out_tree = flatten_fun_nokwargs(lu.wrap_init(id_fn, **id_info), in_tree)
        out = _call_bind(call_p, fn, *args)
        return jax.tree.unflatten(out_tree(), out)

    assert eval_provenance(identity, x={"v": 2}) == {"v": frozenset({"x"})}


def test_provenance_closed_call():
    def identity(x):
        args, in_tree = jax.tree.flatten((x,))
        id_info = (
            dict(debug_info=debug_info("identity", id_fn, x, {}))
            if debug_info is not None
            else {}
        )
        fn, out_tree = flatten_fun_nokwargs(lu.wrap_init(id_fn, **id_info), in_tree)
        out = _call_bind(closed_call_p, fn, *args)
        return jax.tree.unflatten(out_tree(), out)

    assert eval_provenance(identity, x={"v": 2}) == {"v": frozenset({"x"})}
