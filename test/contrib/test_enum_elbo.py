# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
import pytest

import jax
from jax import random
import jax.numpy as jnp

import numpyro as pyro
from numpyro import handlers, infer
from numpyro.contrib.control_flow import scan
import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.ops.indexing import Vindex

# put all funsor-related imports here, so test collection works without funsor
try:
    import funsor
    import numpyro.contrib.funsor
    from numpyro.contrib.funsor import config_enumerate

    funsor.set_backend("jax")
except ImportError:
    pytestmark = pytest.mark.skip(reason="funsor is not installed")

logger = logging.getLogger(__name__)

transform = dist.biject_to(dist.constraints.simplex)


def assert_equal(a, b, prec=0):
    return jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=prec), a, b)


def xfail_param(*args, **kwargs):
    kwargs.setdefault("reason", "unknown")
    return pytest.param(*args, marks=[pytest.mark.xfail(**kwargs)])


@pytest.mark.parametrize("inner_dim", [2])
@pytest.mark.parametrize("outer_dim", [2])
def test_elbo_plate_plate(outer_dim, inner_dim):
    q = jnp.array([0.75, 0.25])
    p = 0.2693204236205713  # for which kl(Categorical(q), Categorical(p)) = 0.5
    p = jnp.array([p, 1 - p])

    def model(q):
        d = dist.Categorical(p)
        context1 = pyro.plate("outer", outer_dim, dim=-1)
        context2 = pyro.plate("inner", inner_dim, dim=-2)
        pyro.sample("w", d)
        with context1:
            pyro.sample("x", d)
        with context2:
            pyro.sample("y", d)
        with context1, context2:
            pyro.sample("z", d)

    def guide(q):
        d = dist.Categorical(q)
        context1 = pyro.plate("outer", outer_dim, dim=-1)
        context2 = pyro.plate("inner", inner_dim, dim=-2)
        pyro.sample("w", d, infer={"enumerate": "parallel"})
        with context1:
            pyro.sample("x", d, infer={"enumerate": "parallel"})
        with context2:
            pyro.sample("y", d, infer={"enumerate": "parallel"})
        with context1, context2:
            pyro.sample("z", d, infer={"enumerate": "parallel"})

    def expected_loss_fn(q):
        kl_node = pyro.distributions.kl_divergence(
            dist.Categorical(q), dist.Categorical(p)
        )
        kl = (1 + outer_dim + inner_dim + outer_dim * inner_dim) * kl_node
        return kl

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(q)

    def actual_loss_fn(q):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model, guide, q)

    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(q)

    assert_equal(actual_loss, expected_loss, prec=1e-5)
    assert_equal(actual_grad, expected_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_1(scale):
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([0.3, 0.7])

    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        pyro.sample("y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"})
        pyro.sample("z", dist.Categorical(probs_z), obs=jnp.array(0))

    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_x = params["model_probs_x"]
        probs_z = params["model_probs_z"]
        pyro.sample("x", dist.Categorical(probs_x))
        pyro.sample("z", dist.Categorical(probs_z), obs=jnp.array(0))

    @handlers.scale(scale=scale)
    def guide(params):
        probs_x = params["guide_probs_x"]
        pyro.sample("x", dist.Categorical(probs_x), infer={"enumerate": "parallel"})

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_2(scale):
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])

    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        y = pyro.sample(
            "y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"}
        )
        pyro.sample("z", dist.Categorical(probs_z[y]), obs=0)

    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        probs_yz = probs_y @ probs_z
        x = pyro.sample("x", dist.Categorical(probs_x))
        pyro.sample("z", dist.Categorical(probs_yz[x]), obs=0)

    @config_enumerate
    @handlers.scale(scale=scale)
    def guide(params):
        probs_x = params["guide_probs_x"]
        pyro.sample("x", dist.Categorical(probs_x))

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_3(scale):
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])

    def auto_model(params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            y = pyro.sample(
                "y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"}
            )
            pyro.sample("z", dist.Categorical(probs_z[y]), obs=0)

    def hand_model(params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        probs_yz = probs_y @ probs_z
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            pyro.sample("z", dist.Categorical(probs_yz[x]), obs=0)

    @config_enumerate
    def guide(params):
        probs_x = params["guide_probs_x"]
        pyro.sample("x", dist.Categorical(probs_x))

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize(
    "num_samples,num_masked", [(2, 2), (3, 2)], ids=["batch", "masked"]
)
def test_elbo_enumerate_plate_1(num_samples, num_masked, scale):
    #              +---------+
    #  x ----> y ----> z     |
    #              |       N |
    #              +---------+
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])

    def auto_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            y = pyro.sample(
                "y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"}
            )
            if num_masked == num_samples:
                with pyro.plate("data", len(data)):
                    pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)
            else:
                with pyro.plate("data", len(data)):
                    with handlers.mask(mask=jnp.arange(num_samples) < num_masked):
                        pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)

    def hand_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            y = pyro.sample(
                "y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"}
            )
            for i in range(num_masked):
                pyro.sample(f"z_{i}", dist.Categorical(probs_z[y]), obs=data[i])

    @config_enumerate
    def guide(data, params):
        probs_x = params["guide_probs_x"]
        pyro.sample("x", dist.Categorical(probs_x))

    data = dist.Categorical(jnp.array([0.3, 0.7])).sample(random.key(0), (num_samples,))

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, data, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, data, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize(
    "num_samples,num_masked", [(2, 2), (3, 2)], ids=["batch", "masked"]
)
def test_elbo_enumerate_plate_2(num_samples, num_masked, scale):
    #      +-----------------+
    #  x ----> y ----> z     |
    #      |               N |
    #      +-----------------+
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])

    def auto_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            with pyro.plate("data", len(data)):
                if num_masked == num_samples:
                    y = pyro.sample(
                        "y",
                        dist.Categorical(probs_y[x]),
                        infer={"enumerate": "parallel"},
                    )
                    pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)
                else:
                    with handlers.mask(mask=jnp.arange(num_samples) < num_masked):
                        y = pyro.sample(
                            "y",
                            dist.Categorical(probs_y[x]),
                            infer={"enumerate": "parallel"},
                        )
                        pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)

    def hand_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        x = pyro.sample("x", dist.Categorical(probs_x))
        with handlers.scale(scale=scale):
            for i in range(num_masked):
                y = pyro.sample(
                    f"y_{i}",
                    dist.Categorical(probs_y[x]),
                    infer={"enumerate": "parallel"},
                )
                pyro.sample(f"z_{i}", dist.Categorical(probs_z[y]), obs=data[i])

    @config_enumerate
    def guide(data, params):
        probs_x = params["guide_probs_x"]
        pyro.sample("x", dist.Categorical(probs_x))

    data = dist.Categorical(jnp.array([0.3, 0.7])).sample(random.key(0), (num_samples,))

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, data, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, data, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize(
    "num_samples,num_masked", [(2, 2), (3, 2)], ids=["batch", "masked"]
)
def test_elbo_enumerate_plate_3(num_samples, num_masked, scale):
    #  +-----------------------+
    #  | x ----> y ----> z     |
    #  |                     N |
    #  +-----------------------+
    # This plate should remain unreduced since all enumeration is in a single plate.
    params = {}
    params["guide_probs_x"] = jnp.array([0.1, 0.9])
    params["model_probs_x"] = jnp.array([0.4, 0.6])
    params["model_probs_y"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_z"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])

    @handlers.scale(scale=scale)
    def auto_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        with pyro.plate("data", len(data)):
            if num_masked == num_samples:
                x = pyro.sample("x", dist.Categorical(probs_x))
                y = pyro.sample(
                    "y", dist.Categorical(probs_y[x]), infer={"enumerate": "parallel"}
                )
                pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)
            else:
                with handlers.mask(mask=jnp.arange(num_samples) < num_masked):
                    x = pyro.sample("x", dist.Categorical(probs_x))
                    y = pyro.sample(
                        "y",
                        dist.Categorical(probs_y[x]),
                        infer={"enumerate": "parallel"},
                    )
                    pyro.sample("z", dist.Categorical(probs_z[y]), obs=data)

    @handlers.scale(scale=scale)
    @config_enumerate
    def auto_guide(data, params):
        probs_x = params["guide_probs_x"]
        with pyro.plate("data", len(data)):
            if num_masked == num_samples:
                pyro.sample("x", dist.Categorical(probs_x))
            else:
                with handlers.mask(mask=jnp.arange(num_samples) < num_masked):
                    pyro.sample("x", dist.Categorical(probs_x))

    @handlers.scale(scale=scale)
    def hand_model(data, params):
        probs_x = params["model_probs_x"]
        probs_y = params["model_probs_y"]
        probs_z = params["model_probs_z"]
        for i in range(num_masked):
            x = pyro.sample(f"x_{i}", dist.Categorical(probs_x))
            y = pyro.sample(
                f"y_{i}",
                dist.Categorical(probs_y[x]),
                infer={"enumerate": "parallel"},
            )
            pyro.sample("z_{}".format(i), dist.Categorical(probs_z[y]), obs=data[i])

    @handlers.scale(scale=scale)
    @config_enumerate
    def hand_guide(data, params):
        probs_x = params["guide_probs_x"]
        for i in range(num_masked):
            pyro.sample(f"x_{i}", dist.Categorical(probs_x))

    data = dist.Categorical(jnp.array([0.3, 0.7])).sample(random.key(0), (num_samples,))

    def auto_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, auto_guide, data, params)

    def hand_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, hand_guide, data, params)

    params_raw = jax.tree.map(transform.inv, params)
    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params_raw)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params_raw)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize(
    "outer_obs,inner_obs", [(False, True), (True, False), (True, True)]
)
def test_elbo_enumerate_plate_4(outer_obs, inner_obs, scale):
    #    a ---> outer_obs
    #      \
    #  +-----\------------------+
    #  |       \                |
    #  | b ---> inner_obs   N=2 |
    #  +------------------------+
    # This tests two different observations, one outside and one inside a plate.
    params = {}
    params["probs_a"] = jnp.array([0.4, 0.6])
    params["probs_b"] = jnp.array([0.6, 0.4])
    params["locs"] = jnp.array([-1.0, 1.0])
    params["scales"] = jnp.array([1.0, 2.0])

    outer_data = 2.0
    inner_data = jnp.array([0.5, 1.5])

    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        locs = pyro.param("locs", params["locs"])
        scales = pyro.param("scales", params["scales"], constraint=constraints.positive)
        a = pyro.sample("a", dist.Categorical(probs_a), infer={"enumerate": "parallel"})
        if outer_obs:
            pyro.sample("outer_obs", dist.Normal(0.0, scales[a]), obs=outer_data)
        with pyro.plate("inner", 2):
            b = pyro.sample(
                "b", dist.Categorical(probs_b), infer={"enumerate": "parallel"}
            )
            if inner_obs:
                pyro.sample(
                    "inner_obs", dist.Normal(locs[b], scales[a]), obs=inner_data
                )

    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        locs = pyro.param("locs", params["locs"])
        scales = pyro.param("scales", params["scales"], constraint=constraints.positive)
        a = pyro.sample("a", dist.Categorical(probs_a), infer={"enumerate": "parallel"})
        if outer_obs:
            pyro.sample("outer_obs", dist.Normal(0.0, scales[a]), obs=outer_data)
        for i in range(2):
            b = pyro.sample(
                f"b_{i}",
                dist.Categorical(probs_b),
                infer={"enumerate": "parallel"},
            )
            if inner_obs:
                pyro.sample(
                    f"inner_obs_{i}",
                    dist.Normal(locs[b], scales[a]),
                    obs=inner_data[i],
                )

    def guide(params):
        pass

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


def test_elbo_enumerate_plate_5():
    #        Guide   Model
    #                  a
    #  +---------------|--+
    #  | M=2           V  |
    #  |       b ----> c  |
    #  +------------------+
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([0.6, 0.4])
    params["model_probs_c"] = jnp.array(
        [[[0.4, 0.5, 0.1], [0.3, 0.5, 0.2]], [[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]]]
    )
    params["guide_probs_b"] = jnp.array([0.8, 0.2])
    data = jnp.array([1, 2])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", 2):
            b = pyro.sample("b", dist.Categorical(probs_b))
            pyro.sample("c", dist.Categorical(Vindex(probs_c)[a, b]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_b = pyro.param(
            "guide_probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        with pyro.plate("b_axis", 2):
            pyro.sample("b", dist.Categorical(probs_b))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b))
            pyro.sample(f"c_{i}", dist.Categorical(Vindex(probs_c)[a, b]), obs=data[i])

    @config_enumerate
    def guide_iplate(params):
        probs_b = pyro.param(
            "guide_probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b))

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    with pytest.raises(
        ValueError, match="Expected model enumeration to be no more global than guide"
    ):
        hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)
        # This never gets run because we don't support this yet.
        auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)

        assert_equal(auto_loss, hand_loss, prec=1e-5)
        assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("enumerate1", ["parallel", "sequential"])
def test_elbo_enumerate_plate_6(enumerate1):
    #     Guide           Model
    #           +-------+
    #       b ----> c <---- a
    #           |  M=2  |
    #           +-------+
    # This tests that sequential enumeration over b works, even though
    # model-side enumeration moves c into b's plate via contraction.
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([0.6, 0.4])
    params["model_probs_c"] = jnp.array(
        [[[0.4, 0.5, 0.1], [0.3, 0.5, 0.2]], [[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]]]
    )
    params["guide_probs_b"] = jnp.array([0.8, 0.2])
    data = jnp.array([1, 2])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        b = pyro.sample("b", dist.Categorical(probs_b))
        with pyro.plate("b_axis", 2):
            pyro.sample("c", dist.Categorical(Vindex(probs_c)[a, b]), obs=data)

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        b = pyro.sample("b", dist.Categorical(probs_b))
        for i in range(2):
            pyro.sample(
                "c_{}".format(i), dist.Categorical(Vindex(probs_c)[a, b]), obs=data[i]
            )

    @config_enumerate(default=enumerate1)
    def guide(params):
        probs_b = pyro.param(
            "guide_probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        pyro.sample("b", dist.Categorical(probs_b))

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plate_7(scale):
    #  Guide    Model
    #    a -----> b
    #    |        |
    #  +-|--------|----------------+
    #  | V        V                |
    #  | c -----> d -----> e   N=2 |
    #  +---------------------------+
    # This tests a mixture of model and guide enumeration.
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["model_probs_c"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["model_probs_d"] = jnp.array(
        [[[0.4, 0.6], [0.3, 0.7]], [[0.3, 0.7], [0.2, 0.8]]]
    )
    params["model_probs_e"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["guide_probs_a"] = jnp.array([0.35, 0.65])
    params["guide_probs_c"] = jnp.array([[0.0, 1.0], [1.0, 0.0]])  # deterministic

    @handlers.scale(scale=scale)
    def auto_model(data, params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        probs_d = pyro.param(
            "model_probs_d",
            params["model_probs_d"],
            constraint=constraints.simplex,
        )
        probs_e = pyro.param(
            "model_probs_e",
            params["model_probs_e"],
            constraint=constraints.simplex,
        )

        a = pyro.sample("a", dist.Categorical(probs_a))
        b = pyro.sample(
            "b", dist.Categorical(probs_b[a]), infer={"enumerate": "parallel"}
        )
        with pyro.plate("data", 2):
            c = pyro.sample("c", dist.Categorical(probs_c[a]))
            d = pyro.sample(
                "d",
                dist.Categorical(Vindex(probs_d)[b, c]),
                infer={"enumerate": "parallel"},
            )
            pyro.sample("obs", dist.Categorical(probs_e[d]), obs=data)

    @handlers.scale(scale=scale)
    def auto_guide(data, params):
        probs_a = pyro.param(
            "guide_probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "guide_probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )

        a = pyro.sample("a", dist.Categorical(probs_a), infer={"enumerate": "parallel"})
        with pyro.plate("data", 2):
            pyro.sample("c", dist.Categorical(probs_c[a]))

    @handlers.scale(scale=scale)
    def hand_model(data, params):
        probs_a = pyro.param(
            "model_probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "model_probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "model_probs_c",
            params["model_probs_c"],
            constraint=constraints.simplex,
        )
        probs_d = pyro.param(
            "model_probs_d",
            params["model_probs_d"],
            constraint=constraints.simplex,
        )
        probs_e = pyro.param(
            "model_probs_e",
            params["model_probs_e"],
            constraint=constraints.simplex,
        )

        a = pyro.sample("a", dist.Categorical(probs_a))
        b = pyro.sample(
            "b", dist.Categorical(probs_b[a]), infer={"enumerate": "parallel"}
        )
        for i in range(2):
            c = pyro.sample(f"c_{i}", dist.Categorical(probs_c[a]))
            d = pyro.sample(
                f"d_{i}",
                dist.Categorical(Vindex(probs_d)[b, c]),
                infer={"enumerate": "parallel"},
            )
            pyro.sample(f"obs_{i}", dist.Categorical(probs_e[d]), obs=data[i])

    @handlers.scale(scale=scale)
    def hand_guide(data, params):
        probs_a = pyro.param(
            "guide_probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "guide_probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )

        a = pyro.sample("a", dist.Categorical(probs_a), infer={"enumerate": "parallel"})
        for i in range(2):
            pyro.sample(f"c_{i}", dist.Categorical(probs_c[a]))

    data = jnp.array([0, 0])

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, auto_guide, data, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, hand_guide, data, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_1(scale):
    #  +-----------------+
    #  | a ----> b   M=2 |
    #  +-----------------+
    #  +-----------------+
    #  | c ----> d   N=3 |
    #  +-----------------+
    # This tests two unrelated plates.
    # Each should remain uncontracted.
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([0.75, 0.25])
    params["probs_d"] = jnp.array([[0.4, 0.6], [0.3, 0.7]])

    b_data = jnp.array([0, 1])
    d_data = jnp.array([0, 0, 1])

    @config_enumerate
    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        with pyro.plate("a_axis", 2):
            a = pyro.sample("a", dist.Categorical(probs_a))
            pyro.sample("b", dist.Categorical(probs_b[a]), obs=b_data)
        with pyro.plate("c_axis", 3):
            c = pyro.sample("c", dist.Categorical(probs_c))
            pyro.sample("d", dist.Categorical(probs_d[c]), obs=d_data)

    @config_enumerate
    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        for i in range(2):
            a = pyro.sample(f"a_{i}", dist.Categorical(probs_a))
            pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]), obs=b_data[i])
        for j in range(3):
            c = pyro.sample(f"c_{j}", dist.Categorical(probs_c))
            pyro.sample(f"d_{j}", dist.Categorical(probs_d[c]), obs=d_data[j])

    def guide(params):
        pass

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_2(scale):
    #  +---------+       +---------+
    #  |     b <---- a ----> c     |
    #  | M=2     |       |     N=3 |
    #  +---------+       +---------+
    # This tests two different plates with recycled dimension.
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])

    b_data = jnp.array([0, 1])
    c_data = jnp.array([0, 0, 1])

    @config_enumerate
    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", 2):
            pyro.sample("b", dist.Categorical(probs_b[a]), obs=b_data)
        with pyro.plate("c_axis", 3):
            pyro.sample("c", dist.Categorical(probs_c[a]), obs=c_data)

    @config_enumerate
    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]), obs=b_data[i])
        for j in range(3):
            pyro.sample(f"c_{j}", dist.Categorical(probs_c[a]), obs=c_data[j])

    def guide(params):
        pass

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_3(scale):
    #      +--------------------+
    #      |  +----------+      |
    #  a -------> b      |      |
    #      |  |      N=2 |      |
    #      |  +----------+  M=2 |
    #      +--------------------+
    # This is tests the case of multiple plate contractions in
    # a single step.
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    data = jnp.array([[0, 1], [0, 0]])

    @config_enumerate
    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("outer", 2):
            with pyro.plate("inner", 2):
                pyro.sample("b", dist.Categorical(probs_b[a]), obs=data)

    @config_enumerate
    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        inner = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            for j in inner:
                pyro.sample(f"b_{i}_{j}", dist.Categorical(probs_b[a]), obs=data[i, j])

    def guide(params):
        pass

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_4(scale):
    #      +--------------------+
    #      |       +----------+ |
    #  a ----> b ----> c      | |
    #      |       |      N=2 | |
    #      | M=2   +----------+ |
    #      +--------------------+
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([[0.4, 0.6], [0.3, 0.7]])

    @config_enumerate
    @handlers.scale(scale=scale)
    def auto_model(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("outer", 2):
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("inner", 2):
                pyro.sample("c", dist.Categorical(probs_c[b]), obs=data)

    @config_enumerate
    @handlers.scale(scale=scale)
    def hand_model(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        inner = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in inner:
                pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[b]), obs=data[i, j])

    def guide(data, params):
        pass

    data = jnp.array([[0, 1], [0, 0]])

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, data, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, data, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_5(scale):
    #     a
    #     | \
    #  +--|---\------------+
    #  |  V   +-\--------+ |
    #  |  b ----> c      | |
    #  |      |      N=2 | |
    #  | M=2  +----------+ |
    #  +-------------------+
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([[[0.4, 0.6], [0.3, 0.7]], [[0.2, 0.8], [0.1, 0.9]]])
    data = jnp.array([[0, 1], [0, 0]])

    @config_enumerate
    @handlers.scale(scale=scale)
    def auto_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("outer", 2):
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("inner", 2):
                pyro.sample("c", dist.Categorical(Vindex(probs_c)[a, b]), obs=data)

    @config_enumerate
    @handlers.scale(scale=scale)
    def hand_model(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        inner = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in inner:
                pyro.sample(
                    f"c_{i}_{j}",
                    dist.Categorical(Vindex(probs_c)[a, b]),
                    obs=data[i, j],
                )

    def guide(params):
        pass

    def auto_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, auto_model, guide, params)

    def hand_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, hand_model, guide, params)

    auto_loss, auto_grad = jax.value_and_grad(auto_loss_fn)(params)
    hand_loss, hand_grad = jax.value_and_grad(hand_loss_fn)(params)

    assert_equal(auto_loss, hand_loss, prec=1e-5)
    assert_equal(auto_grad, hand_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_6(scale):
    #         +----------+
    #         |      M=2 |
    #     a ----> b      |
    #     |   |   |      |
    #  +--|-------|--+   |
    #  |  V   |   V  |   |
    #  |  c ----> d  |   |
    #  |      |      |   |
    #  | N=2  +------|---+
    #  +-------------+
    # This tests different ways of mixing two independence contexts,
    # where each can be either sequential or vectorized plate.
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["probs_d"] = jnp.array([[[0.4, 0.6], [0.3, 0.7]], [[0.3, 0.7], [0.2, 0.8]]])

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_iplate_iplate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        b_axis = range(2)
        c_axis = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        b = [pyro.sample(f"b_{i}", dist.Categorical(probs_b[a])) for i in b_axis]
        c = [pyro.sample(f"c_{j}", dist.Categorical(probs_c[a])) for j in c_axis]
        for i in b_axis:
            for j in c_axis:
                pyro.sample(
                    f"d_{i}_{j}",
                    dist.Categorical(Vindex(probs_d)[b[i], c[j]]),
                    obs=data[i, j],
                )

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_iplate_plate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        b_axis = range(2)
        c_axis = pyro.plate("c_axis", 2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with c_axis:
            c = pyro.sample("c", dist.Categorical(probs_c[a]))
        for i in b_axis:
            b_i = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            with c_axis:
                pyro.sample(
                    f"d_{i}",
                    dist.Categorical(Vindex(probs_d)[b_i, c]),
                    obs=data[i],
                )

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_plate_iplate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        b_axis = pyro.plate("b_axis", 2)
        c_axis = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with b_axis:
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
        c = [pyro.sample(f"c_{j}", dist.Categorical(probs_c[a])) for j in c_axis]
        with b_axis:
            for j in c_axis:
                pyro.sample(
                    f"d_{j}",
                    dist.Categorical(Vindex(probs_d)[b, c[j]]),
                    obs=data[:, j],
                )

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_plate_plate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        b_axis = pyro.plate("b_axis", 2, dim=-1)
        c_axis = pyro.plate("c_axis", 2, dim=-2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with b_axis:
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
        with c_axis:
            c = pyro.sample("c", dist.Categorical(probs_c[a]))
        with b_axis, c_axis:
            pyro.sample("d", dist.Categorical(Vindex(probs_d)[b, c]), obs=data)

    def guide(data, params):
        pass

    # Check that either one of the sequential plates can be promoted to be vectorized.
    data = jnp.array([[0, 1], [0, 0]])

    def iplate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_iplate, guide, data, params)

    def plate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate_iplate, guide, data, params)

    def iplate_plate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_plate, guide, data, params)

    iplate_iplate_loss, iplate_iplate_grad = jax.value_and_grad(iplate_iplate_loss_fn)(
        params
    )
    plate_iplate_loss, plate_iplate_grad = jax.value_and_grad(plate_iplate_loss_fn)(
        params
    )
    iplate_plate_loss, iplate_plate_grad = jax.value_and_grad(iplate_plate_loss_fn)(
        params
    )

    assert_equal(iplate_iplate_loss, plate_iplate_loss, prec=2e-5)
    assert_equal(iplate_iplate_grad, plate_iplate_grad, prec=2e-5)
    assert_equal(iplate_iplate_loss, iplate_plate_loss, prec=2e-5)
    assert_equal(iplate_iplate_grad, iplate_plate_grad, prec=2e-5)

    # But promoting both to plates should result in an error.
    with pytest.raises(ValueError, match="intractable!"):
        elbo = infer.TraceEnum_ELBO()
        elbo.loss(random.key(0), {}, model_plate_plate, guide, data, params)


@pytest.mark.parametrize("scale", [1, 10])
def test_elbo_enumerate_plates_7(scale):
    #         +-------------+
    #         |         N=2 |
    #     a -------> c      |
    #     |   |      |      |
    #  +--|----------|--+   |
    #  |  |   |      V  |   |
    #  |  V   |      e  |   |
    #  |  b ----> d     |   |
    #  |      |         |   |
    #  | M=2  +---------|---+
    #  +----------------+
    # This tests tree-structured dependencies among variables but
    # non-tree dependencies among plate nestings.
    params = {}
    params["probs_a"] = jnp.array([0.45, 0.55])
    params["probs_b"] = jnp.array([[0.6, 0.4], [0.4, 0.6]])
    params["probs_c"] = jnp.array([[0.75, 0.25], [0.55, 0.45]])
    params["probs_d"] = jnp.array([[0.3, 0.7], [0.2, 0.8]])
    params["probs_e"] = jnp.array([[0.4, 0.6], [0.3, 0.7]])

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_iplate_iplate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        probs_e = pyro.param(
            "probs_e", params["probs_e"], constraint=constraints.simplex
        )
        b_axis = range(2)
        c_axis = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        b = [pyro.sample(f"b_{i}", dist.Categorical(probs_b[a])) for i in b_axis]
        c = [pyro.sample(f"c_{j}", dist.Categorical(probs_c[a])) for j in c_axis]
        for i in b_axis:
            for j in c_axis:
                pyro.sample(
                    f"d_{i}_{j}",
                    dist.Categorical(probs_d[b[i]]),
                    obs=data[i, j],
                )
                pyro.sample(
                    f"e_{i}_{j}",
                    dist.Categorical(probs_e[c[j]]),
                    obs=data[i, j],
                )

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_iplate_plate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        probs_e = pyro.param(
            "probs_e", params["probs_e"], constraint=constraints.simplex
        )
        b_axis = range(2)
        c_axis = pyro.plate("c_axis", 2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with c_axis:
            c = pyro.sample("c", dist.Categorical(probs_c[a]))
        for i in b_axis:
            b_i = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            with c_axis:
                pyro.sample(f"d_{i}", dist.Categorical(probs_d[b_i]), obs=data[i])
                pyro.sample(f"e_{i}", dist.Categorical(probs_e[c]), obs=data[i])

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_plate_iplate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        probs_e = pyro.param(
            "probs_e", params["probs_e"], constraint=constraints.simplex
        )
        b_axis = pyro.plate("b_axis", 2)
        c_axis = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with b_axis:
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
        c = [pyro.sample(f"c_{j}", dist.Categorical(probs_c[a])) for j in c_axis]
        with b_axis:
            for j in c_axis:
                pyro.sample(f"d_{j}", dist.Categorical(probs_d[b]), obs=data[:, j])
                pyro.sample(f"e_{j}", dist.Categorical(probs_e[c[j]]), obs=data[:, j])

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_plate_plate(data, params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["probs_d"], constraint=constraints.simplex
        )
        probs_e = pyro.param(
            "probs_e", params["probs_e"], constraint=constraints.simplex
        )
        b_axis = pyro.plate("b_axis", 2, dim=-1)
        c_axis = pyro.plate("c_axis", 2, dim=-2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        with b_axis:
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
        with c_axis:
            c = pyro.sample("c", dist.Categorical(probs_c[a]))
        with b_axis, c_axis:
            pyro.sample("d", dist.Categorical(probs_d[b]), obs=data)
            pyro.sample("e", dist.Categorical(probs_e[c]), obs=data)

    def guide(data, params):
        pass

    # Check that any combination of sequential plates can be promoted to be vectorized.
    data = jnp.array([[0, 1], [0, 0]])

    def iplate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_iplate, guide, data, params)

    def plate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate_iplate, guide, data, params)

    def iplate_plate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_plate, guide, data, params)

    def plate_plate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate_plate, guide, data, params)

    iplate_iplate_loss, iplate_iplate_grad = jax.value_and_grad(iplate_iplate_loss_fn)(
        params
    )
    plate_iplate_loss, plate_iplate_grad = jax.value_and_grad(plate_iplate_loss_fn)(
        params
    )
    iplate_plate_loss, iplate_plate_grad = jax.value_and_grad(iplate_plate_loss_fn)(
        params
    )
    plate_plate_loss, plate_plate_grad = jax.value_and_grad(plate_plate_loss_fn)(params)

    assert_equal(iplate_iplate_loss, plate_iplate_loss, prec=1e-4)
    assert_equal(iplate_iplate_grad, plate_iplate_grad, prec=1e-4)
    assert_equal(iplate_iplate_loss, iplate_plate_loss, prec=1e-4)
    assert_equal(iplate_iplate_grad, iplate_plate_grad, prec=1e-4)
    assert_equal(iplate_iplate_loss, plate_plate_loss, prec=1e-4)
    assert_equal(iplate_iplate_grad, plate_plate_grad, prec=1e-4)


@pytest.mark.parametrize("guide_scale", [1])
@pytest.mark.parametrize("model_scale", [1])
@pytest.mark.parametrize("outer_vectorized", [False, True])
@pytest.mark.parametrize("inner_vectorized", [False, True])
def test_elbo_enumerate_plates_8(
    model_scale, guide_scale, inner_vectorized, outer_vectorized
):
    #        Guide   Model
    #                  a
    #      +-----------|--------+
    #      | M=2   +---|------+ |
    #      |       |   V  N=2 | |
    #      |   b ----> c      | |
    #      |       +----------+ |
    #      +--------------------+
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([0.6, 0.4])
    params["model_probs_c"] = jnp.array(
        [[[0.4, 0.5, 0.1], [0.3, 0.5, 0.2]], [[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]]]
    )
    params["guide_probs_b"] = jnp.array([0.8, 0.2])
    data = jnp.array([[0, 1], [0, 2]])

    @config_enumerate
    @handlers.scale(scale=model_scale)
    def model_plate_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("outer", 2):
            b = pyro.sample("b", dist.Categorical(probs_b))
            with pyro.plate("inner", 2):
                pyro.sample("c", dist.Categorical(Vindex(probs_c)[a, b]), obs=data)

    @config_enumerate
    @handlers.scale(scale=model_scale)
    def model_iplate_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        inner = pyro.plate("inner", 2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b))
            with inner:
                pyro.sample(
                    f"c_{i}",
                    dist.Categorical(Vindex(probs_c)[a, b]),
                    obs=data[:, i],
                )

    @config_enumerate
    @handlers.scale(scale=model_scale)
    def model_plate_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("outer", 2):
            b = pyro.sample("b", dist.Categorical(probs_b))
            for j in range(2):
                pyro.sample(
                    f"c_{j}",
                    dist.Categorical(Vindex(probs_c)[a, b]),
                    obs=data[j],
                )

    @config_enumerate
    @handlers.scale(scale=model_scale)
    def model_iplate_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        inner = range(2)
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b))
            for j in inner:
                pyro.sample(
                    f"c_{i}_{j}",
                    dist.Categorical(Vindex(probs_c)[a, b]),
                    obs=data[j, i],
                )

    @config_enumerate
    @handlers.scale(scale=guide_scale)
    def guide_plate(params):
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        with pyro.plate("outer", 2):
            pyro.sample("b", dist.Categorical(probs_b))

    @config_enumerate
    @handlers.scale(scale=guide_scale)
    def guide_iplate(params):
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b))

    def iplate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_iplate, guide_iplate, params)

    def plate_iplate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate_iplate, guide_plate, params)

    def iplate_plate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate_plate, guide_iplate, params)

    def plate_plate_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(iplate_iplate_loss_fn)(params)
    if inner_vectorized:
        if outer_vectorized:
            with pytest.raises(
                ValueError,
                match="Expected model enumeration to be no more global than guide",
            ):
                actual_loss, actual_grad = jax.value_and_grad(plate_plate_loss_fn)(
                    params
                )
                assert_equal(actual_loss, expected_loss, prec=1e-4)
                assert_equal(actual_grad, expected_grad, prec=1e-4)
        else:
            actual_loss, actual_grad = jax.value_and_grad(iplate_plate_loss_fn)(params)
            assert_equal(actual_loss, expected_loss, prec=1e-4)
            assert_equal(actual_grad, expected_grad, prec=1e-4)
    else:
        if outer_vectorized:
            with pytest.raises(
                ValueError,
                match="Expected model enumeration to be no more global than guide",
            ):
                actual_loss, actual_grad = jax.value_and_grad(plate_iplate_loss_fn)(
                    params
                )
                assert_equal(actual_loss, expected_loss, prec=1e-4)
                assert_equal(actual_grad, expected_grad, prec=1e-4)
        else:
            actual_loss, actual_grad = jax.value_and_grad(iplate_iplate_loss_fn)(params)
            assert_equal(actual_loss, expected_loss, prec=1e-4)
            assert_equal(actual_grad, expected_grad, prec=1e-4)


def test_elbo_enumerate_plate_9():
    #        Model   Guide
    #          a
    #  +-------|-------+
    #  | M=2   V       |
    #  |       b -> c  |
    #  +---------------+
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.3, 0.7], [0.6, 0.4]])
    params["model_probs_c"] = jnp.array([[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]])
    params["guide_probs_a"] = jnp.array([0.45, 0.55])
    params["guide_probs_b"] = jnp.array([[0.3, 0.7], [0.8, 0.2]])

    data = jnp.array([1, 2])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", 2):
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
            pyro.sample("c", dist.Categorical(probs_c[b]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", 2):
            pyro.sample("b", dist.Categorical(probs_b[a]))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            pyro.sample(f"c_{i}", dist.Categorical(probs_c[b]), obs=data[i])

    @config_enumerate
    def guide_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))

    def expected_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    def actual_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(params)
    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(params)

    assert_equal(expected_loss, actual_loss, prec=1e-5)
    assert_equal(expected_grad, actual_grad, prec=1e-5)


def test_elbo_enumerate_plate_10():
    # Model
    # a -> [ [ bij -> cij ] ]
    # Guide
    # a -> [ [ bij ] ]
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.3, 0.7], [0.6, 0.4]])
    params["model_probs_c"] = jnp.array([[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]])
    params["guide_probs_a"] = jnp.array([0.45, 0.55])
    params["guide_probs_b"] = jnp.array([[0.3, 0.7], [0.8, 0.2]])
    data = jnp.array([[0, 1, 2], [1, 2, 2]])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            with pyro.plate("j", 3, dim=-1):
                b = pyro.sample("b", dist.Categorical(probs_b[a]))
                pyro.sample("c", dist.Categorical(probs_c[b]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            with pyro.plate("j", 3, dim=-1):
                pyro.sample("b", dist.Categorical(probs_b[a]))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            for j in range(3):
                b = pyro.sample(f"b_{i}_{j}", dist.Categorical(probs_b[a]))
                pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[b]), obs=data[i, j])

    @config_enumerate
    def guide_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            for j in range(3):
                pyro.sample(f"b_{i}_{j}", dist.Categorical(probs_b[a]))

    def expected_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    def actual_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(params)
    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(params)

    assert_equal(expected_loss, actual_loss, prec=1e-5)
    assert_equal(expected_grad, actual_grad, prec=1e-5)


def test_elbo_enumerate_plate_11():
    # Model
    # [ ai -> [ bij -> cij ] ]
    # Guide
    # [ ai -> [ bij ] ]
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.3, 0.7], [0.6, 0.4]])
    params["model_probs_c"] = jnp.array([[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]])
    params["guide_probs_a"] = jnp.array([0.45, 0.55])
    params["guide_probs_b"] = jnp.array([[0.3, 0.7], [0.8, 0.2]])
    data = jnp.array([[0, 1, 2], [1, 2, 2]])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        with pyro.plate("i", 2, dim=-2):
            a = pyro.sample("a", dist.Categorical(probs_a))
            with pyro.plate("j", 3, dim=-1):
                b = pyro.sample("b", dist.Categorical(probs_b[a]))
                pyro.sample("c", dist.Categorical(probs_c[b]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        with pyro.plate("i", 2, dim=-2):
            a = pyro.sample("a", dist.Categorical(probs_a))
            with pyro.plate("j", 3, dim=-1):
                pyro.sample("b", dist.Categorical(probs_b[a]))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        for i in range(2):
            a = pyro.sample(f"a_{i}", dist.Categorical(probs_a))
            for j in range(3):
                b = pyro.sample(f"b_{i}_{j}", dist.Categorical(probs_b[a]))
                pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[b]), obs=data[i, j])

    @config_enumerate
    def guide_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        for i in range(2):
            a = pyro.sample(f"a_{i}", dist.Categorical(probs_a))
            for j in range(3):
                pyro.sample(f"b_{i}_{j}", dist.Categorical(probs_b[a]))

    def expected_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    def actual_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(params)
    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(params)

    assert_equal(expected_loss, actual_loss, prec=1e-5)
    assert_equal(expected_grad, actual_grad, prec=1e-5)


def test_elbo_enumerate_plate_12():
    # Model
    # a -> [ bi -> [ cij -> dij ] ]
    # Guide
    # a -> [ bi -> [ cij ] ]
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.3, 0.7], [0.6, 0.4]])
    params["model_probs_c"] = jnp.array([[0.3, 0.4, 0.3], [0.4, 0.4, 0.2]])
    params["model_probs_d"] = jnp.array(
        [[0.1, 0.6, 0.3], [0.3, 0.4, 0.3], [0.4, 0.4, 0.2]]
    )
    params["guide_probs_a"] = jnp.array([0.45, 0.55])
    params["guide_probs_b"] = jnp.array([[0.3, 0.7], [0.8, 0.2]])
    params["guide_probs_c"] = jnp.array([[0.3, 0.3, 0.4], [0.2, 0.4, 0.4]])
    data = jnp.array([[0, 1, 2], [1, 2, 2]])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["model_probs_d"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("j", 3, dim=-1):
                c = pyro.sample("c", dist.Categorical(probs_c[b]))
                pyro.sample("d", dist.Categorical(probs_d[c]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            b = pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("j", 3, dim=-1):
                pyro.sample("c", dist.Categorical(probs_c[b]))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["model_probs_d"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in range(3):
                c = pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[b]))
                pyro.sample(f"d_{i}_{j}", dist.Categorical(probs_d[c]), obs=data[i, j])

    @config_enumerate
    def guide_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            b = pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in range(3):
                pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[b]))

    def expected_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    def actual_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(params)
    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(params)

    assert_equal(expected_loss, actual_loss, prec=1e-5)
    assert_equal(expected_grad, actual_grad, prec=1e-5)


def test_elbo_enumerate_plate_13():
    # Model
    # a -> [ cj -> [ dij ] ]
    # |
    # v
    # [ bi ]
    # Guide
    # a -> [ cj ]
    # |
    # v
    # [ bi ]
    params = {}
    params["model_probs_a"] = jnp.array([0.45, 0.55])
    params["model_probs_b"] = jnp.array([[0.3, 0.7], [0.6, 0.4]])
    params["model_probs_c"] = jnp.array([[0.3, 0.7], [0.4, 0.6]])
    params["model_probs_d"] = jnp.array(
        [[0.1, 0.6, 0.3], [0.3, 0.4, 0.3], [0.4, 0.4, 0.2]]
    )
    params["guide_probs_a"] = jnp.array([0.45, 0.55])
    params["guide_probs_b"] = jnp.array([[0.3, 0.7], [0.8, 0.2]])
    params["guide_probs_c"] = jnp.array([[0.2, 0.8], [0.9, 0.1]])
    data = jnp.array([[0, 1, 2], [1, 2, 2]])

    @config_enumerate
    def model_plate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["model_probs_d"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("j", 3, dim=-1):
                c = pyro.sample("c", dist.Categorical(probs_c[a]))
                pyro.sample("d", dist.Categorical(probs_d[c]), obs=data)

    @config_enumerate
    def guide_plate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("i", 2, dim=-2):
            pyro.sample("b", dist.Categorical(probs_b[a]))
            with pyro.plate("j", 3, dim=-1):
                pyro.sample("c", dist.Categorical(probs_c[a]))

    @config_enumerate
    def model_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["model_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["model_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["model_probs_c"], constraint=constraints.simplex
        )
        probs_d = pyro.param(
            "probs_d", params["model_probs_d"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in range(3):
                c = pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[a]))
                pyro.sample(f"d_{i}_{j}", dist.Categorical(probs_d[c]), obs=data[i, j])

    @config_enumerate
    def guide_iplate(params):
        probs_a = pyro.param(
            "probs_a", params["guide_probs_a"], constraint=constraints.simplex
        )
        probs_b = pyro.param(
            "probs_b", params["guide_probs_b"], constraint=constraints.simplex
        )
        probs_c = pyro.param(
            "probs_c", params["guide_probs_c"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        for i in range(2):
            pyro.sample(f"b_{i}", dist.Categorical(probs_b[a]))
            for j in range(3):
                pyro.sample(f"c_{i}_{j}", dist.Categorical(probs_c[a]))

    def expected_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_iplate, guide_iplate, params)

    def actual_loss_fn(params):
        elbo = infer.TraceEnum_ELBO()
        return elbo.loss(random.key(0), {}, model_plate, guide_plate, params)

    expected_loss, expected_grad = jax.value_and_grad(expected_loss_fn)(params)
    actual_loss, actual_grad = jax.value_and_grad(actual_loss_fn)(params)

    assert_equal(expected_loss, actual_loss, prec=1e-5)
    assert_equal(expected_grad, actual_grad, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_model_enum_subsample_1(scale):
    # Enumerate: a
    # Subsample: b
    #  a - [-> b  ]
    @config_enumerate
    @handlers.scale(scale=scale)
    def model(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", size=3):
            pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_subsample(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", size=3, subsample_size=2):
            pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)

    def guide(params):
        pass

    params = {
        "locs": jnp.array([0.0, 1.0]),
        "probs_a": jnp.array([0.4, 0.6]),
    }
    transform = dist.biject_to(dist.constraints.simplex)
    params_raw = {"locs": params["locs"], "probs_a": transform.inv(params["probs_a"])}

    elbo = infer.TraceEnum_ELBO()

    # Expected grads w/o subsampling
    def expected_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model, guide, params)

    expected_loss, expected_grads = jax.value_and_grad(expected_loss_fn)(params_raw)

    # Actual grads w/ subsampling
    def actual_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model_subsample, guide, params)

    with pytest.raises(
        ValueError, match="Expected all enumerated sample sites to share a common scale"
    ):
        # This never gets run because we don't support this yet.
        actual_loss, actual_grads = jax.value_and_grad(actual_loss_fn)(params_raw)

        assert_equal(actual_loss, expected_loss, prec=1e-5)
        assert_equal(actual_grads, expected_grads, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_model_enum_subsample_2(scale):
    # Enumerate: a
    # Subsample: b, c
    #  a - [-> b  ]
    #   \
    #    - [-> c  ]
    @config_enumerate
    @handlers.scale(scale=scale)
    def model(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", size=3):
            pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)

        with pyro.plate("c_axis", size=6):
            pyro.sample("c", dist.Normal(locs[a], 1.0), obs=1)

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_subsample(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        a = pyro.sample("a", dist.Categorical(probs_a))
        with pyro.plate("b_axis", size=3, subsample_size=2):
            pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)

        with pyro.plate("c_axis", size=6, subsample_size=3):
            pyro.sample("c", dist.Normal(locs[a], 1.0), obs=1)

    def guide(params):
        pass

    params = {
        "locs": jnp.array([0.0, 1.0]),
        "probs_a": jnp.array([0.4, 0.6]),
    }
    transform = dist.biject_to(dist.constraints.simplex)
    params_raw = {"locs": params["locs"], "probs_a": transform.inv(params["probs_a"])}

    elbo = infer.TraceEnum_ELBO()

    # Expected grads w/o subsampling
    def expected_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model, guide, params)

    expected_loss, expected_grads = jax.value_and_grad(expected_loss_fn)(params_raw)

    # Actual grads w/ subsampling
    def actual_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model_subsample, guide, params)

    with pytest.raises(
        ValueError, match="Expected all enumerated sample sites to share a common scale"
    ):
        # This never gets run because we don't support this yet.
        actual_loss, actual_grads = jax.value_and_grad(actual_loss_fn)(params_raw)

        assert_equal(actual_loss, expected_loss, prec=1e-5)
        assert_equal(actual_grads, expected_grads, prec=1e-5)


@pytest.mark.parametrize("scale", [1, 10])
def test_model_enum_subsample_3(scale):
    # Enumerate: a
    # Subsample: a, b, c
    # [ a - [----> b    ]
    # [  \  [           ]
    # [   - [- [-> c  ] ]
    @config_enumerate
    @handlers.scale(scale=scale)
    def model(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        with pyro.plate("a_axis", size=3):
            a = pyro.sample("a", dist.Categorical(probs_a))
            with pyro.plate("b_axis", size=6):
                pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)
                with pyro.plate("c_axis", size=9):
                    pyro.sample("c", dist.Normal(locs[a], 1.0), obs=1)

    @config_enumerate
    @handlers.scale(scale=scale)
    def model_subsample(params):
        locs = pyro.param("locs", params["locs"])
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.simplex
        )
        with pyro.plate("a_axis", size=3, subsample_size=2):
            a = pyro.sample("a", dist.Categorical(probs_a))
            with pyro.plate("b_axis", size=6, subsample_size=3):
                pyro.sample("b", dist.Normal(locs[a], 1.0), obs=0)
                with pyro.plate("c_axis", size=9, subsample_size=4):
                    pyro.sample("c", dist.Normal(locs[a], 1.0), obs=1)

    def guide(params):
        pass

    params = {
        "locs": jnp.array([0.0, 1.0]),
        "probs_a": jnp.array([0.4, 0.6]),
    }
    transform = dist.biject_to(dist.constraints.simplex)
    params_raw = {"locs": params["locs"], "probs_a": transform.inv(params["probs_a"])}

    elbo = infer.TraceEnum_ELBO()

    # Expected grads w/o subsampling
    def expected_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model, guide, params)

    expected_loss, expected_grads = jax.value_and_grad(expected_loss_fn)(params_raw)

    # Actual grads w/ subsampling
    def actual_loss_fn(params_raw):
        params = {
            "locs": params_raw["locs"],
            "probs_a": transform(params_raw["probs_a"]),
        }
        return elbo.loss(random.key(0), {}, model_subsample, guide, params)

    with pytest.raises(
        ValueError, match="Expected all enumerated sample sites to share a common scale"
    ):
        # This never gets run because we don't support this yet.
        actual_loss, actual_grads = jax.value_and_grad(actual_loss_fn)(params_raw)

        assert_equal(actual_loss, expected_loss, prec=1e-3)
        assert_equal(actual_grads, expected_grads, prec=1e-5)


def test_guide_plate_contraction():
    def model(params):
        with pyro.plate("a_axis", size=2):
            a = pyro.sample("a", dist.Poisson(jnp.array(3.0)))
        pyro.sample("b", dist.Normal(jnp.sum(a), 1.0), obs=1)

    def guide(params):
        probs_a = pyro.param(
            "probs_a", params["probs_a"], constraint=constraints.positive
        )
        with pyro.plate("a_axis", size=2):
            pyro.sample("a", dist.Poisson(probs_a))

    params = {
        "probs_a": jnp.array([3.0, 2.5]),
    }
    transform = dist.biject_to(dist.constraints.positive)
    params_raw = jax.tree.map(transform.inv, params)

    # TraceGraph_ELBO grads averaged over num_particles
    elbo = infer.TraceGraph_ELBO(num_particles=50_000)

    def graph_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        return elbo.loss(random.key(0), {}, model, guide, params)

    graph_loss, graph_grads = jax.value_and_grad(graph_loss_fn)(params_raw)

    # TraceEnum_ELBO grads averaged over num_particles (no enumeration)
    elbo = infer.TraceEnum_ELBO(num_particles=50_000)

    def enum_loss_fn(params_raw):
        params = jax.tree.map(transform, params_raw)
        return elbo.loss(random.key(0), {}, model, guide, params)

    enum_loss, enum_grads = jax.value_and_grad(enum_loss_fn)(params_raw)

    assert_equal(enum_loss, graph_loss, prec=1e-3)
    assert_equal(enum_grads, graph_grads, prec=2e-2)


def test_trace_enum_elbo_with_auxiliary_site():
    """Regression test for https://github.com/pyro-ppl/numpyro/issues/2013.
    TraceEnum_ELBO should handle guide sites marked with is_auxiliary=True
    that have no corresponding site in the model.
    """

    def model():
        loc = pyro.sample("loc", dist.Normal(0.0, 1.0))
        x = pyro.sample(
            "x",
            dist.Categorical(jnp.array([0.3, 0.7])),
            infer={"enumerate": "parallel"},
        )
        pyro.sample("obs", dist.Normal(loc + x, 1.0), obs=jnp.array(1.5))

    def guide():
        aux = pyro.sample(
            "aux",
            dist.Normal(jnp.zeros(2), jnp.ones(2)).to_event(1),
            infer={"is_auxiliary": True},
        )
        pyro.sample("loc", dist.Delta(aux[0]))

    elbo = infer.TraceEnum_ELBO()
    loss = elbo.loss(random.key(0), {}, model, guide)
    assert jnp.isfinite(loss), f"Expected finite loss, got {loss}"


def test_subsample_indices_replayed_from_guide():
    # The guide sets z = data[ind], so the ELBO does not depend on which indices
    # are drawn, as long as the model scores the same indices as the guide.
    data = jnp.arange(10.0)
    locs = jnp.array([0.0, 1.0])

    @config_enumerate
    def model():
        with pyro.plate("data", 10, subsample_size=3) as ind:
            z = pyro.sample("z", dist.Normal(data[ind], 1.0))
            c = pyro.sample("c", dist.Categorical(jnp.array([0.5, 0.5])))
            pyro.sample("obs", dist.Normal(z - data[ind] + locs[c], 1.0), obs=0.0)

    def guide():
        with pyro.plate("data", 10, subsample_size=3) as ind:
            pyro.sample("z", dist.Delta(data[ind]))

    elbo = infer.TraceEnum_ELBO(num_particles=10)
    actual_loss = elbo.loss(random.key(0), {}, model, guide)

    log_z = dist.Normal(0.0, 1.0).log_prob(0.0)
    log_obs = jax.nn.logsumexp(jnp.log(0.5) + dist.Normal(locs, 1.0).log_prob(0.0))
    expected_loss = -10 * (log_z + log_obs)
    assert_equal(actual_loss, expected_loss, prec=1e-5)


@pytest.mark.parametrize("length", [2, 4, 5])
@pytest.mark.parametrize("history", [1, 2])
def test_trace_enum_elbo_scores_the_first_steps_of_scan(length, history):
    # scan unrolls its first steps into `_PREV_*` sites under enum (#2433)
    ys = jnp.array([8.1, 9.2, 7.7, 8.8, 7.4])[:length]
    probs = jnp.array([0.3, 0.7])
    w_locs, z_locs = jnp.array([6.0, 9.0]), jnp.array([-1.0, 1.0])

    @config_enumerate
    def model():
        w = pyro.sample("w", dist.Categorical(probs))

        def transition(carry, y):
            z = pyro.sample("z", dist.Categorical(probs))
            pyro.sample("y", dist.Normal(w_locs[w] + z_locs[z], 1.0), obs=y)
            pyro.sample("x", dist.Normal(8.0, 1.0), obs=y)
            return carry, None

        scan(transition, None, ys, history=history)

    def guide():
        pass

    actual_loss = infer.TraceEnum_ELBO(max_plate_nesting=1).loss(
        random.key(0), {}, model, guide
    )

    # sum out z at each step, then w
    log_probs = dist.Normal(w_locs[:, None] + z_locs, 1.0).log_prob(ys[:, None, None])
    log_ys = jax.nn.logsumexp(jnp.log(probs) + log_probs, axis=-1).sum(0)
    log_xs = dist.Normal(8.0, 1.0).log_prob(ys).sum()
    expected_loss = -jax.nn.logsumexp(jnp.log(probs) + log_ys) - log_xs
    assert_equal(actual_loss, expected_loss, prec=1e-5)


def test_trace_enum_elbo_unsupported_scan():
    ys = jnp.array([8.1, 9.2, 7.7])
    elbo = infer.TraceEnum_ELBO(max_plate_nesting=1)

    @config_enumerate
    def hmm():
        def transition(z_prev, y):
            probs = jnp.array([[0.9, 0.1], [0.2, 0.8]])[z_prev]
            z = pyro.sample("z", dist.Categorical(probs))
            pyro.sample("y", dist.Normal(8.0 * z, 1.0), obs=y)
            return z, None

        scan(transition, pyro.sample("z_0", dist.Categorical(jnp.ones(2) / 2)), ys)

    with pytest.raises(NotImplementedError, match="previous step"):
        elbo.loss(random.key(0), {}, hmm, lambda: None)

    @config_enumerate
    def unused_global():
        # `y1` does not use `v`, whose dimension is the time dimension of `y1`. The 2
        # steps left after unrolling match the 2 values of `v`, so no shape clashes.
        w = pyro.sample("w", dist.Categorical(jnp.ones(2) / 2))
        v = pyro.sample("v", dist.Categorical(jnp.ones(2) / 2))

        def transition(carry, y):
            pyro.sample("y1", dist.Normal(w, 1.0), obs=y)
            pyro.sample("y2", dist.Normal(w + v, 1.0), obs=y)
            return carry, None

        scan(transition, None, ys)

    with pytest.raises(NotImplementedError, match="time dimension of .* 'y1'"):
        elbo.loss(random.key(0), {}, unused_global, lambda: None)

    @config_enumerate
    def factor(length):
        # `scan` gives the name of the time dimension to the dimension of `z`
        def transition(carry, y):
            z = pyro.sample("z", dist.Categorical(jnp.ones(2) / 2))
            pyro.factor("f", -z * y)
            return carry, None

        scan(transition, None, ys[:length])

    for length in (2, 3):
        with pytest.raises(NotImplementedError, match="time dimension of .* 'f'"):
            elbo.loss(random.key(0), {}, factor, lambda length: None, length)

    @config_enumerate
    def after_scan():
        def transition(carry, _):
            return carry, pyro.sample("z", dist.Categorical(jnp.ones(2) / 2))

        _, zs = scan(transition, None, None, length=3)
        pyro.sample("y", dist.Normal(zs, 1.0), obs=ys[:, None, None])

    @config_enumerate
    def second_scan():
        def first(carry, _):
            return carry, pyro.sample("z", dist.Categorical(jnp.ones(2) / 2))

        def second(carry, xs):
            z, y = xs
            pyro.sample("y", dist.Normal(z, 1.0), obs=y)
            return carry, None

        _, zs = scan(first, None, None, length=1)
        scan(second, None, (zs, ys[:1]))

    for model in (after_scan, second_scan):
        with pytest.raises(NotImplementedError, match="y', which may depend"):
            elbo.loss(random.key(0), {}, model, lambda: None)

    def model():
        def transition(carry, y):
            x = pyro.sample("x", dist.Normal(0.0, 1.0))
            pyro.sample("y", dist.Normal(x, 1.0), obs=y)
            return carry, None

        with handlers.scope(prefix="a"):
            scan(transition, None, ys, history=2)

    def plate_guide():
        with pyro.plate("time", 3):
            pyro.sample("a/x", dist.Normal(0.0, 1.0))

    def scan_guide():
        def transition(carry, _):
            return carry, pyro.sample("x", dist.Normal(0.0, 1.0))

        with handlers.scope(prefix="a"):
            scan(transition, None, None, length=3, history=2)

    for guide in (plate_guide, scan_guide):
        with pytest.raises(NotImplementedError, match="guides"):
            elbo.loss(random.key(0), {}, model, guide)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("history", [1, 2])
def test_trace_enum_elbo_scan_lengths(length, history):
    ys = jnp.arange(length) / 2

    def model():
        mu = pyro.sample("mu", dist.Normal(0.0, 10.0))

        def transition(carry, y):
            # `obs_mask` adds a latent site that is not enumerated
            pyro.sample("y", dist.Normal(mu, 1.0), obs=y, obs_mask=y > 0)
            return carry, None

        with handlers.scope(prefix="a"):
            scan(transition, None, ys, history=history)

    def guide():
        pyro.sample("mu", dist.Delta(1.0))

    actual_loss = infer.TraceEnum_ELBO(max_plate_nesting=0).loss(
        random.key(0), {}, model, guide
    )
    log_ys = dist.Normal(1.0, 1.0).log_prob(ys)[1:].sum()
    expected_loss = -dist.Normal(0.0, 10.0).log_prob(1.0) - log_ys
    assert_equal(actual_loss, expected_loss, prec=1e-5)


def test_trace_enum_elbo_scan_with_unplated_global():
    # the dimension of `mu` has no `plate`, and it is also the time dimension of `y`
    ys = jnp.arange(5.0)

    def model():
        mu = pyro.sample("mu", dist.Normal(jnp.zeros(3), 1.0))

        def transition(carry, y):
            pyro.sample("y", dist.Normal(mu.sum(), 1.0), obs=y)
            return carry, None

        scan(transition, None, ys)

    def guide():
        pyro.sample("mu", dist.Delta(jnp.ones(3)))

    with pytest.warns(UserWarning, match="Missing a plate"):
        actual_loss = infer.TraceEnum_ELBO(max_plate_nesting=1).loss(
            random.key(0), {}, model, guide
        )
    log_mu = 3 * dist.Normal(0.0, 1.0).log_prob(1.0)
    expected_loss = -log_mu - dist.Normal(3.0, 1.0).log_prob(ys).sum()
    assert_equal(actual_loss, expected_loss, prec=1e-5)


def test_trace_enum_elbo_scan_with_unplated_guide_not_reparameterized():
    # the score function would mix up the dimension of `n` and the time dimension of `y`
    def model():
        n = pyro.sample("n", dist.Poisson(jnp.ones(3)))

        def transition(carry, y):
            pyro.sample("y", dist.Normal(n.sum(), 1.0), obs=y)
            return carry, None

        scan(transition, None, jnp.arange(4.0))

    def guide():
        pyro.sample("n", dist.Poisson(jnp.ones(3)))

    with pytest.raises(NotImplementedError, match="time dimension of .* 'y'"):
        infer.TraceEnum_ELBO(max_plate_nesting=1).loss(random.key(0), {}, model, guide)


def test_trace_enum_elbo_scan_factor_in_plate():
    # with one step left, `scan` gives the name of the time dimension to the plate
    ys = jnp.array([0.5, 1.5])

    @config_enumerate
    def model():
        def transition(carry, y):
            pyro.sample("z", dist.Categorical(jnp.ones(2) / 2))
            with pyro.plate("N", 3):
                pyro.factor("f", -y * jnp.arange(3.0))
            return carry, None

        scan(transition, None, ys)

    loss = infer.TraceEnum_ELBO(max_plate_nesting=1).loss(
        random.key(0), {}, model, lambda: None
    )
    assert_equal(loss, 3 * ys.sum(), prec=1e-5)


def test_trace_enum_elbo_mask_false():
    @config_enumerate
    def model():
        z = pyro.sample("z", dist.Categorical(jnp.array([0.3, 0.7])))
        with handlers.mask(mask=False):
            pyro.sample("y", dist.Normal(z, 1.0), obs=1.0)

    loss = infer.TraceEnum_ELBO(max_plate_nesting=0).loss(
        random.key(0), {}, model, lambda: None
    )
    assert_equal(loss, 0.0, prec=1e-5)


def test_trace_enum_elbo_scan_uses_the_minibatch_of_the_guide():
    data = jnp.arange(6.0)

    def model():
        with pyro.plate("N", 6, subsample_size=2):
            x = pyro.sample("x", dist.Normal(0.0, 1.0))

        def transition(carry, _):
            with pyro.plate("N", 6, subsample_size=2) as idx:
                pyro.sample("y", dist.Normal(x, 1.0), obs=data[idx])
            return carry, None

        scan(transition, None, None, length=3)

    def guide():
        with pyro.plate("N", 6, subsample_size=2) as idx:
            pyro.sample("x", dist.Delta(data[idx]))

    args = random.key(0), {}, model, guide
    actual_loss = infer.TraceEnum_ELBO(max_plate_nesting=1).loss(*args)
    assert_equal(actual_loss, infer.Trace_ELBO().loss(*args), prec=1e-5)
