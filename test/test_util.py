# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import functools
from functools import partial
import gc
import operator
import pickle
import weakref

import numpy as np
from numpy.testing import assert_allclose
import pytest
import tqdm

import jax
from jax import random
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist
from numpyro.distributions.util import lazy_property
from numpyro.util import (
    check_model_guide_match,
    control_flow_prims_disabled,
    enable_x64,
    fori_collect,
    format_shapes,
    not_jax_tracer,
    parallel_map,
    soft_vmap,
)


def test_fori_collect_thinning():
    def f(x):
        return x + 1

    actual2 = fori_collect(0, 9, f, np.array([-1]), thinning=2)
    expected2 = np.array([[2], [4], [6], [8]])
    assert_allclose(actual2, expected2)

    actual3 = fori_collect(0, 9, f, np.array([-1]), thinning=3)
    expected3 = np.array([[2], [5], [8]])
    assert_allclose(actual3, expected3)

    actual4 = fori_collect(0, 9, f, np.array([-1]), thinning=4)
    expected4 = np.array([[4], [8]])
    assert_allclose(actual4, expected4)

    actual5 = fori_collect(12, 37, f, np.array([-1]), thinning=5)
    expected5 = np.array([[16], [21], [26], [31], [36]])
    assert_allclose(actual5, expected5)


def test_fori_collect():
    def f(x):
        return {"i": x["i"] + x["j"], "j": x["i"] - x["j"]}

    a = {"i": np.array([0.0]), "j": np.array([1.0])}
    expected_tree = {"i": np.array([[0.0], [2.0]])}
    actual_tree = fori_collect(1, 3, f, a, transform=lambda a: {"i": a["i"]})

    jax.tree.all(jax.tree.map(assert_allclose, actual_tree, expected_tree))


@pytest.mark.parametrize("progbar", [False, True])
def test_fori_collect_return_last(progbar):
    def f(x):
        x["i"] = x["i"] + 1
        return x

    tree, init_state = fori_collect(
        2,
        4,
        f,
        {"i": 0},
        transform=lambda a: {"i": a["i"]},
        return_last_val=True,
        progbar=progbar,
    )
    expected_tree = {"i": np.array([3, 4])}
    expected_last_state = {"i": np.array(4)}
    jax.tree.all(jax.tree.map(assert_allclose, init_state, expected_last_state))
    jax.tree.all(jax.tree.map(assert_allclose, tree, expected_tree))


def test_fori_collect_progbar_diagnostics_final_state():
    calls = []

    def diagnostics_fn(x):
        calls.append(int(x))
        return ""

    # progress_rate=3 does not divide 62: the last step is off the update grid
    # but the final bar must still show the final state's diagnostics.
    fori_collect(
        0,
        62,
        lambda x: x + 1,
        jnp.int32(0),
        progress_rate=3,
        diagnostics_fn=diagnostics_fn,
    )
    assert calls[-1] == 62
    assert len(calls) < 62  # not evaluated (host sync) on every step


def test_fori_collect_progbar_disabled_tqdm(monkeypatch):
    # TQDM_DISABLE=1 (read by tqdm at import) gives a bar created with
    # disable=True, which has no `miniters` attribute.
    monkeypatch.setattr(tqdm, "trange", partial(tqdm.trange, disable=True))
    calls = []

    def diagnostics_fn(x):
        calls.append(int(x))
        return ""

    out = fori_collect(
        0, 10, lambda x: x + 1, jnp.int32(0), diagnostics_fn=diagnostics_fn
    )
    assert_allclose(out, np.arange(1, 11))
    assert calls == []  # nothing is rendered, so no host syncs


def test_fori_collect_progbar_zero_progress_rate():
    calls = []

    def diagnostics_fn(x):
        calls.append(int(x))
        return ""

    out = fori_collect(
        0,
        10,
        lambda x: x + 1,
        jnp.int32(0),
        progress_rate=0,
        diagnostics_fn=diagnostics_fn,
    )
    assert_allclose(out, np.arange(1, 11))
    assert calls[-1] == 10


@pytest.fixture
def fori_collect_traces(monkeypatch):
    traces = []
    loop = numpyro.util._fori_collect_loop

    def traced_loop(*args):
        traces.append(None)
        return loop(*args)

    monkeypatch.setattr(numpyro.util, "_fori_collect_loop", traced_loop)
    return traces


def test_fori_collect_no_recompilation(fori_collect_traces):
    def f(x):
        return x + 1

    result1 = fori_collect(0, 10, f, jnp.array([0.0]), progbar=False)
    assert len(fori_collect_traces) == 1
    result2 = fori_collect(0, 10, f, jnp.array([5.0]), progbar=False)
    assert len(fori_collect_traces) == 1

    assert_allclose(result1, np.arange(1, 11).reshape(-1, 1))
    assert_allclose(result2, np.arange(6, 16).reshape(-1, 1))


def test_fori_collect_many_transforms_no_recompilation(fori_collect_traces):
    def f(x):
        return x + 1

    transforms = [partial(jnp.multiply, i) for i in range(8)]
    for _ in range(2):
        for i, transform in enumerate(transforms):
            out = fori_collect(
                0, 2, f, jnp.array(0.0), transform=transform, progbar=False
            )
            assert_allclose(out, [i, 2 * i])
    assert len(fori_collect_traces) == len(transforms)


@pytest.mark.parametrize("progbar", [False, True])
def test_fori_collect_body_can_be_pickled(progbar):
    f = partial(operator.add, 1.0)
    for _ in range(2):
        out = fori_collect(0, 2, f, jnp.array(0.0), progbar=progbar)
        assert_allclose(out, [1, 2])
        f = pickle.loads(pickle.dumps(f))


def test_fori_collect_wrapped_body_does_not_share_cache():
    def f(x):
        return x + 1

    assert_allclose(fori_collect(0, 2, f, jnp.array(0.0), progbar=False), [1, 2])

    @functools.wraps(f)  # copies `f.__dict__`
    def g(x):
        return f(x) * 10

    assert_allclose(fori_collect(0, 2, g, jnp.array(0.0), progbar=False), [10, 110])


def test_fori_collect_repeated_mcmc_no_recompilation(fori_collect_traces):
    from numpyro.infer import MCMC, NUTS

    def model():
        numpyro.sample("x", dist.Normal(0, 1))

    mcmc = MCMC(
        NUTS(model), num_warmup=5, num_samples=10, num_chains=1, progress_bar=False
    )

    mcmc.run(random.key(0))
    samples1 = mcmc.get_samples()["x"]
    num_traces = len(fori_collect_traces)
    assert num_traces > 0

    mcmc.run(random.key(1))
    samples2 = mcmc.get_samples()["x"]
    assert len(fori_collect_traces) == num_traces

    assert samples1.shape == (10,)
    assert samples2.shape == (10,)
    assert not np.allclose(samples1, samples2)


@pytest.mark.parametrize("disable_first", [False, True])
@pytest.mark.parametrize("progbar", [False, True])
def test_fori_collect_control_flow_mode(disable_first, progbar):
    calls = []

    def f(x):
        calls.append(not_jax_tracer(x))
        return x + 1

    def run(disabled):
        calls.clear()
        if disabled:
            with control_flow_prims_disabled():
                result = fori_collect(0, 3, f, jnp.array(0), progbar=progbar)
            assert calls == [True] * 3
        else:
            result = fori_collect(0, 3, f, jnp.array(0), progbar=progbar)
            assert not any(calls)
        assert_allclose(result, np.arange(1, 4))

    # With a progress bar, a cached eager body would run once per step even
    # after control-flow primitives have been enabled again.
    for disabled in (disable_first, not disable_first, disable_first):
        run(disabled)


@pytest.mark.parametrize(
    "pytree",
    [
        {"a": np.array(0.0), "b": np.array([[1.0, 2.0], [3.0, 4.0]])},
        {"a": np.array(0), "b": np.array([[1, 2], [3, 4]])},
        {"a": np.array(0), "b": np.array([[1.0, 2.0], [3.0, 4.0]])},
        {"a": 0.0, "b": np.array([[1.0, 2.0], [3.0, 4.0]])},
        {"a": False, "b": np.array([[1.0, 2.0], [3.0, 4.0]])},
        [False, True, 0.0, np.array([[1.0, 2.0], [3.0, 4.0]])],
    ],
)
def test_ravel_pytree(pytree):
    flat, unravel_fn = ravel_pytree(pytree)
    unravel = unravel_fn(flat)
    jax.tree.flatten(jax.tree.map(lambda x, y: assert_allclose(x, y), unravel, pytree))
    assert all(
        jax.tree.flatten(
            jax.tree.map(
                lambda x, y: jnp.result_type(x) == jnp.result_type(y), unravel, pytree
            )
        )[0]
    )


@pytest.mark.parametrize("batch_shape", [(), (0,), (1,), (10,), (3, 4), (0, 3), (3, 0)])
@pytest.mark.parametrize("chunk_size", [None, 1, 5, 16])
@pytest.mark.parametrize("xp", [np, jnp], ids=["numpy", "jax"])
def test_soft_vmap(batch_shape, chunk_size, xp):
    def f(x):
        # "c" passes through unchanged, so a NumPy input would leak into the output
        # unless soft_vmap converts its inputs.
        return {
            k: (v[..., None] * jnp.ones(4)) if k == "a" else ~v if k == "b" else v
            for k, v in x.items()
        }

    xs = {
        "a": xp.ones(batch_shape + (4,)),
        "b": xp.zeros(batch_shape, dtype=bool),
        "c": xp.ones(batch_shape + (2,)),
    }
    ys = soft_vmap(f, xs, len(batch_shape), chunk_size)
    assert set(ys.keys()) == {"a", "b", "c"}
    assert all(isinstance(y, jax.Array) for y in ys.values())
    assert_allclose(ys["a"], xs["a"][..., None] * jnp.ones(4))
    assert_allclose(ys["b"], ~xs["b"])
    assert_allclose(ys["c"], xs["c"])


def test_format_shapes():
    data = jnp.arange(100)

    def model_test():
        mean = numpyro.param("mean", jnp.zeros(len(data)))
        scale = numpyro.sample("scale", dist.LogNormal(0, 1).expand([3]).to_event(1))
        scale = scale.sum()
        with numpyro.plate("data", len(data), subsample_size=10) as ind:
            batch = data[ind]
            mean_batch = mean[ind]
            numpyro.sample("x", dist.Normal(mean_batch, scale), obs=batch)

    with numpyro.handlers.seed(rng_seed=0), numpyro.handlers.trace() as t:
        model_test()

    assert (
        format_shapes(t) == "Trace Shapes:         \n"
        " Param Sites:         \n"
        "         mean    100  \n"
        "Sample Sites:         \n"
        "   scale dist      | 3\n"
        "        value      | 3\n"
        "   data plate 10   |  \n"
        "       x dist 10   |  \n"
        "        value 10   |  "
    )
    assert (
        format_shapes(t, compute_log_prob=True) == "Trace Shapes:         \n"
        " Param Sites:         \n"
        "         mean    100  \n"
        "Sample Sites:         \n"
        "   scale dist      | 3\n"
        "        value      | 3\n"
        "     log_prob      |  \n"
        "   data plate 10   |  \n"
        "       x dist 10   |  \n"
        "        value 10   |  \n"
        "     log_prob 10   |  "
    )
    assert (
        format_shapes(t, compute_log_prob=lambda site: site["name"] == "scale")
        == "Trace Shapes:         \n"
        " Param Sites:         \n"
        "         mean    100  \n"
        "Sample Sites:         \n"
        "   scale dist      | 3\n"
        "        value      | 3\n"
        "     log_prob      |  \n"
        "   data plate 10   |  \n"
        "       x dist 10   |  \n"
        "        value 10   |  "
    )
    assert (
        format_shapes(t, last_site="data") == "Trace Shapes:         \n"
        " Param Sites:         \n"
        "         mean    100  \n"
        "Sample Sites:         \n"
        "   scale dist      | 3\n"
        "        value      | 3\n"
        "   data plate 10   |  "
    )


def _run_svi_check_warnings(model, guide, expected_string):
    with pytest.warns(UserWarning, match=expected_string) as ws:
        adam = numpyro.optim.Adam(1e-3)
        svi = numpyro.infer.SVI(model, guide, adam, numpyro.infer.Trace_ELBO())
        svi.run(random.key(42), num_steps=5)
        assert ws
        filtered_ws = [w for w in ws if expected_string in str(w.message)]
        assert len(filtered_ws) == 1


def _create_traces_check_error_string(model, guide, expected_string):
    model_trace = numpyro.handlers.trace(
        numpyro.handlers.seed(model, rng_seed=42)
    ).get_trace()
    guide_trace = numpyro.handlers.trace(
        numpyro.handlers.seed(guide, rng_seed=42)
    ).get_trace()
    with pytest.raises(ValueError, match=expected_string):
        check_model_guide_match(model_trace, guide_trace)


def test_check_model_guide_match():
    # 1. Auxiliary vars in the model
    def model():
        numpyro.sample("x", dist.Normal())

    def guide():
        numpyro.sample("x", dist.Normal(), infer={"is_auxiliary": True})

    _run_svi_check_warnings(model, guide, "Found auxiliary vars in the model")

    # 2. Non-auxiliary vars in guide but not model
    def model():
        numpyro.sample("x1", dist.Normal())

    def guide():
        numpyro.sample("x1", dist.Normal())
        numpyro.sample("x2", dist.Normal())

    _run_svi_check_warnings(
        model, guide, "Found non-auxiliary vars in guide but not model"
    )

    # 3. Vars in model but not guide
    def model():
        numpyro.sample("x1", dist.Normal())
        numpyro.sample("x2", dist.Normal())

    def guide():
        numpyro.sample("x1", dist.Normal())

    _run_svi_check_warnings(model, guide, "Found vars in model but not guide")

    # 4. Check event_dims agree
    def model():
        numpyro.sample("x", dist.MultivariateNormal(jnp.zeros(4), jnp.identity(4)))

    def guide():
        numpyro.sample("x", dist.Normal().expand((3, 5)))

    _create_traces_check_error_string(
        model, guide, "Model and guide event_dims disagree"
    )

    # 5. Check shapes agree
    def model():
        with numpyro.plate("a", 3, dim=-2):
            with numpyro.plate("b", 2, dim=-1):
                numpyro.sample("x", dist.Normal().expand((3, 2)))

    def guide():
        numpyro.sample("x", dist.Normal().expand((3, 5)))

    _create_traces_check_error_string(model, guide, "Model and guide shapes disagree")

    # 6. Check subsample sites introduced by plate
    def model():
        with numpyro.plate("a", 10):
            numpyro.sample("x", dist.Normal().expand((10,)))

    def guide():
        with numpyro.plate("data", 100, subsample_size=10):
            numpyro.sample("x", dist.Normal())

    _run_svi_check_warnings(
        model, guide, "Found plate statements in guide but not model"
    )


def test_missing_plate_in_model():
    def model():
        x = numpyro.sample("x", dist.Normal(0, 1))
        with numpyro.plate("N", 10, dim=-2):
            numpyro.sample("obs", dist.Normal(x, 1), obs=jnp.ones((10, 2)))

    def guide():
        numpyro.sample("x", dist.Normal(0, 1))

    _run_svi_check_warnings(model, guide, "Missing a plate statement")


@pytest.mark.parametrize(
    "env_value, expected",
    [
        ("0", False),
        ("false", False),
        ("False", False),
        ("1", True),
        ("true", True),
        ("True", True),
    ],
)
def test_enable_x64_false_respects_env_var(monkeypatch, env_value, expected):
    original = jax.config.read("jax_enable_x64")
    monkeypatch.setenv("JAX_ENABLE_X64", env_value)
    try:
        enable_x64(False)
        assert jax.config.read("jax_enable_x64") is expected
    finally:
        jax.config.update("jax_enable_x64", original)


@pytest.mark.parametrize("env_value", ["", "yes", "2", "on"])
def test_enable_x64_invalid_env_var(monkeypatch, env_value):
    original = jax.config.read("jax_enable_x64")
    monkeypatch.setenv("JAX_ENABLE_X64", env_value)
    try:
        with pytest.raises(ValueError, match="JAX_ENABLE_X64 must be one of"):
            enable_x64(False)
        assert jax.config.read("jax_enable_x64") is original
    finally:
        jax.config.update("jax_enable_x64", original)


@pytest.mark.parametrize(
    "wrap",
    [lambda x: x, lambda x: (x,), lambda x: [1.0, x], lambda x: {"a": 1.0, "b": x}],
    ids=["array", "tuple", "list", "dict"],
)
def test_not_jax_tracer(wrap):
    assert not_jax_tracer(wrap(jnp.ones(2)))

    @jax.jit
    def f(x):
        assert not not_jax_tracer(wrap(x))
        return x

    f(jnp.ones(2))


@jax.tree_util.register_pytree_node_class
class _Box:
    """A minimal array-like pytree, standing in for e.g. a Quantity type."""

    def __init__(self, value):
        self.value = value

    def tree_flatten(self):
        return (self.value,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    def __eq__(self, other):
        return _Box(self.value == getattr(other, "value", other))

    def __ne__(self, other):
        return _Box(self.value != getattr(other, "value", other))

    def __and__(self, other):
        return _Box(self.value & getattr(other, "value", other))

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.value, dtype=dtype)


def test_validate_args_pytree_param_under_jit():
    class BoxLoc(dist.Distribution):
        arg_constraints = {"loc": dist.constraints.real}

        def __init__(self, loc):
            self.loc = loc
            super().__init__(batch_shape=(), validate_args=True)

    # Under jit the constraint returns a _Box holding a tracer. It must be
    # skipped, not converted to an array.
    jax.jit(lambda x: BoxLoc(_Box(x)).loc.value)(1.0)


def test_lazy_property_pytree_does_not_leak_tracer():
    class PairDist(dist.Distribution):
        def __init__(self, loc):
            self.loc = loc
            super().__init__(batch_shape=())

        @lazy_property
        def pair(self):
            return (self.loc, self.loc + 1.0)

    # The instance is built outside jit and its lazy property is first computed
    # inside a jit trace, so the tuple holds tracers and must not be cached.
    d = PairDist(jnp.array(0.0))
    with jax.check_tracer_leaks():
        jax.jit(lambda x: d.pair[1] + x)(1.0)
    assert d.pair[1] == 1.0


def test_parallel_map():
    n = jax.local_device_count()
    xs = {"x": np.arange(2.0 * n).reshape(n, 2), "none": None}

    def make_fn(y):
        return lambda xs: (xs["x"] + y.sum(), xs["x"][0], 1.0, xs["none"])

    y = np.ones(3)
    ref = weakref.ref(y)
    out = parallel_map(make_fn(y), xs)
    assert_allclose(out[0], xs["x"] + 3)
    assert_allclose(out[1], xs["x"][:, 0])
    assert_allclose(out[2], np.ones(n))
    assert out[3] is None

    del y
    gc.collect()
    assert ref() is None
