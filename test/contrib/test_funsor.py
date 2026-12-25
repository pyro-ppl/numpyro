# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict
from functools import partial
import itertools

import numpy as np
from numpy.testing import assert_allclose
import pytest

import jax
from jax import random
import jax.numpy as jnp

from funsor import Bint, Real, Tensor
import numpyro
from numpyro.contrib.control_flow import scan
from numpyro.contrib.funsor import (
    config_enumerate,
    enum,
    infer_discrete,
    markov,
    to_data,
    to_funsor,
)
from numpyro.contrib.funsor.enum_messenger import NamedMessenger, plate as enum_plate
from numpyro.contrib.funsor.infer_util import log_density
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median
from numpyro.infer.util import potential_energy
from numpyro.ops.indexing import Vindex
from numpyro.primitives import _PYRO_STACK


def test_gaussian_mixture_model():
    K, N = 3, 1000

    @config_enumerate
    def gmm(data):
        mix_proportions = numpyro.sample("phi", dist.Dirichlet(jnp.ones(K)))
        with numpyro.plate("num_clusters", K, dim=-1):
            cluster_means = numpyro.sample(
                "cluster_means", dist.Normal(jnp.arange(K), 1.0)
            )
        with numpyro.plate("data", data.shape[0], dim=-1):
            assignments = numpyro.sample(
                "assignments", dist.Categorical(mix_proportions)
            )
            numpyro.sample(
                "obs", dist.Normal(cluster_means[assignments], 1.0), obs=data
            )

    true_cluster_means = jnp.array([1.0, 5.0, 10.0])
    true_mix_proportions = jnp.array([0.1, 0.3, 0.6])
    cluster_assignments = dist.Categorical(true_mix_proportions).sample(
        random.key(0), (N,)
    )
    data = dist.Normal(true_cluster_means[cluster_assignments], 1.0).sample(
        random.key(1)
    )

    nuts_kernel = NUTS(gmm, init_strategy=init_to_median)
    mcmc = MCMC(nuts_kernel, num_warmup=500, num_samples=500)
    mcmc.run(random.key(2), data)
    samples = mcmc.get_samples()
    assert_allclose(samples["phi"].mean(0).sort(), true_mix_proportions, atol=0.05)
    assert_allclose(
        samples["cluster_means"].mean(0).sort(), true_cluster_means, atol=0.2
    )


def test_bernoulli_latent_model():
    @config_enumerate
    def model(data):
        y_prob = numpyro.sample("y_prob", dist.Beta(1.0, 1.0))
        with numpyro.plate("data", data.shape[0]):
            y = numpyro.sample("y", dist.Bernoulli(y_prob))
            z = numpyro.sample("z", dist.Bernoulli(0.65 * y + 0.1))
            numpyro.sample("obs", dist.Normal(2.0 * z, 1.0), obs=data)

    N = 2000
    y_prob = 0.3
    y = dist.Bernoulli(y_prob).sample(random.key(0), (N,))
    z = dist.Bernoulli(0.65 * y + 0.1).sample(random.key(1))
    data = dist.Normal(2.0 * z, 1.0).sample(random.key(2))

    nuts_kernel = NUTS(model)
    mcmc = MCMC(nuts_kernel, num_warmup=500, num_samples=500)
    mcmc.run(random.key(3), data)
    samples = mcmc.get_samples()
    assert_allclose(samples["y_prob"].mean(0), y_prob, atol=0.05)


def test_change_point():
    @config_enumerate
    def model(count_data):
        n_count_data = count_data.shape[0]
        alpha = 1 / jnp.mean(count_data.astype(np.float32))
        lambda_1 = numpyro.sample("lambda_1", dist.Exponential(alpha))
        lambda_2 = numpyro.sample("lambda_2", dist.Exponential(alpha))
        # this is the same as DiscreteUniform(0, 69)
        tau = numpyro.sample("tau", dist.Categorical(logits=jnp.zeros(70)))
        idx = jnp.arange(n_count_data)
        lambda_ = jnp.where(tau > idx, lambda_1, lambda_2)
        with numpyro.plate("data", n_count_data):
            numpyro.sample("obs", dist.Poisson(lambda_), obs=count_data)

    # fmt: off
    count_data = jnp.array([
        13, 24, 8, 24, 7, 35, 14, 11, 15, 11, 22, 22, 11, 57, 11, 19, 29, 6, 19, 12, 22,
        12, 18, 72, 32, 9, 7, 13, 19, 23, 27, 20, 6, 17, 13, 10, 14, 6, 16, 15, 7, 2,
        15, 15, 19, 70, 49, 7, 53, 22, 21, 31, 19, 11, 1, 20, 12, 35, 17, 23, 17, 4, 2,
        31, 30, 13, 27, 0, 39, 37, 5, 14, 13, 22])
    # fmt: on

    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=500, num_samples=500)
    mcmc.run(random.key(0), count_data)
    samples = mcmc.get_samples()
    assert_allclose(samples["lambda_1"].mean(0), 18.0, atol=1.0)
    assert_allclose(samples["lambda_2"].mean(0), 22.5, atol=1.5)


def test_gaussian_hmm():
    dim = 4
    num_steps = 10

    @config_enumerate
    def model(data):
        with numpyro.plate("states", dim):
            transition = numpyro.sample("transition", dist.Dirichlet(jnp.ones(dim)))
            emission_loc = numpyro.sample("emission_loc", dist.Normal(0, 1))
            emission_scale = numpyro.sample("emission_scale", dist.LogNormal(0, 1))

        trans_prob = numpyro.sample("initialize", dist.Dirichlet(jnp.ones(dim)))
        for t, y in markov(enumerate(data)):
            x = numpyro.sample("x_{}".format(t), dist.Categorical(trans_prob))
            numpyro.sample(
                "y_{}".format(t), dist.Normal(emission_loc[x], emission_scale[x]), obs=y
            )
            trans_prob = transition[x]

    def _generate_data():
        transition_probs = np.random.rand(dim, dim)
        transition_probs = transition_probs / transition_probs.sum(-1, keepdims=True)
        emissions_loc = np.arange(dim)
        emissions_scale = 1.0
        state = np.random.choice(3)
        obs = [np.random.normal(emissions_loc[state], emissions_scale)]
        for _ in range(num_steps - 1):
            state = np.random.choice(dim, p=transition_probs[state])
            obs.append(np.random.normal(emissions_loc[state], emissions_scale))
        return np.stack(obs)

    data = _generate_data()
    nuts_kernel = NUTS(model)
    mcmc = MCMC(nuts_kernel, num_warmup=500, num_samples=500)
    mcmc.run(random.key(0), data)


def test_iteration():
    def testing():
        for i in markov(range(5)):
            v1 = to_data(Tensor(jnp.ones(2), OrderedDict([(str(i), Bint[2])]), "real"))
            v2 = to_data(Tensor(jnp.zeros(2), OrderedDict([("a", Bint[2])]), "real"))
            fv1 = to_funsor(v1, Real)
            fv2 = to_funsor(v2, Real)
            print(i, v1.shape)  # shapes should alternate
            if i % 2 == 0:
                assert v1.shape == (2,)
            else:
                assert v1.shape == (2, 1, 1)
            assert v2.shape == (2, 1)
            print(i, fv1.inputs)
            print("a", v2.shape)  # shapes should stay the same
            print("a", fv2.inputs)

    with NamedMessenger():
        testing()


def test_nesting():
    def testing():
        with markov():
            v1 = to_data(Tensor(jnp.ones(2), OrderedDict([("1", Bint[2])]), "real"))
            print(1, v1.shape)  # shapes should alternate
            assert v1.shape == (2,)

            with markov():
                v2 = to_data(Tensor(jnp.ones(2), OrderedDict([("2", Bint[2])]), "real"))
                print(2, v2.shape)  # shapes should alternate
                assert v2.shape == (2, 1)

                with markov():
                    v3 = to_data(
                        Tensor(jnp.ones(2), OrderedDict([("3", Bint[2])]), "real")
                    )
                    print(3, v3.shape)  # shapes should alternate
                    assert v3.shape == (2,)

                    with markov():
                        v4 = to_data(
                            Tensor(jnp.ones(2), OrderedDict([("4", Bint[2])]), "real")
                        )
                        print(4, v4.shape)  # shapes should alternate

                        assert v4.shape == (2, 1)

    with NamedMessenger():
        testing()


def test_staggered():
    def testing():
        for i in markov(range(12)):
            if i % 4 == 0:
                v2 = to_data(
                    Tensor(jnp.zeros(2), OrderedDict([("a", Bint[2])]), "real")
                )
                fv2 = to_funsor(v2, Real)
                assert v2.shape == (2,)
                print("a", v2.shape)
                print("a", fv2.inputs)

    with NamedMessenger():
        testing()


def test_nested_plate():
    with enum(first_available_dim=-3):
        with enum_plate("a", 5):
            with enum_plate("b", 2):
                x = numpyro.sample("x", dist.Normal(0, 1), rng_key=random.key(0))
                assert x.shape == (2, 5)


@pytest.mark.filterwarnings("ignore:scan\\(reverse=True\\):UserWarning")
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("history", [1, 2])
def test_scan_enum_reverse_substitute(reverse, history):
    T = 5
    y = jnp.array([0.3, -1.2, 2.0, 0.5, 1.1])
    w = jnp.array([0.5, -1.0, 2.0, 0.1, 1.2])
    y_iter = y[::-1] if reverse else y

    def model():
        def transition(carry, y_t):
            w_t = numpyro.sample("w", dist.Normal(0.0, 10.0))
            c = numpyro.sample(
                "c", dist.Bernoulli(0.5), infer={"enumerate": "parallel"}
            )
            numpyro.sample("y", dist.Normal(w_t + 0.5 * c, 1.0), obs=y_t)
            return carry, w_t

        return scan(transition, 0.0, y, length=T, reverse=reverse, history=history)

    # values substituted into a scan are indexed by iteration step, `ys` by position
    with enum(), numpyro.handlers.substitute(data={"w": w}):
        _, ys = model()
    assert_allclose(ys, w[::-1] if reverse else w)
    log_joint, _ = log_density(enum(model), (), {}, {"w": w})
    mix = jnp.logaddexp(
        dist.Normal(w, 1.0).log_prob(y_iter), dist.Normal(w + 0.5, 1.0).log_prob(y_iter)
    ) + jnp.log(0.5)
    expected = dist.Normal(0.0, 10.0).log_prob(w).sum() + mix.sum()
    assert_allclose(log_joint, expected, rtol=1e-5)
    # potential_energy reads unconstrained values through _scan_current_index
    pe = potential_energy(enum(model), (), {}, {"w": w}, enum=True)
    assert_allclose(pe, -expected, rtol=1e-5)


@pytest.mark.filterwarnings("ignore:scan\\(reverse=True\\):UserWarning")
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("history", [1, 2])
def test_scan_enum_reverse_markov_chain(reverse, history):
    P = jnp.array([[0.9, 0.1], [0.3, 0.7]])
    locs = jnp.array([-1.0, 2.0])
    y = jnp.array([0.3, 1.9, -0.8, 2.5, 0.1])
    T = y.shape[0]

    def model():
        def transition(z_prev, y_t):
            z = numpyro.sample(
                "z", dist.Categorical(P[z_prev]), infer={"enumerate": "parallel"}
            )
            numpyro.sample("y", dist.Normal(locs[z], 1.0), obs=y_t)
            return z, None

        scan(transition, 0, y, reverse=reverse, history=history)

    actual, _ = log_density(enum(config_enumerate(model), -1), (), {}, {})

    # brute force over all state sequences, which are in iteration order
    y_iter = y[::-1] if reverse else y
    total = -jnp.inf
    for states in itertools.product([0, 1], repeat=T):
        z = jnp.array(states)
        z_prev = jnp.concatenate([jnp.array([0]), z[:-1]])
        lp = dist.Categorical(P[z_prev]).log_prob(z).sum()
        lp += dist.Normal(locs[z], 1.0).log_prob(y_iter).sum()
        total = jnp.logaddexp(total, lp)
    assert_allclose(actual, total, rtol=1e-5)


@pytest.mark.parametrize("num_steps", [1, 10, 11])
def test_scan_enum_one_latent(num_steps):
    data = random.normal(random.key(0), (num_steps,))
    init_probs = jnp.array([0.6, 0.4])
    transition_probs = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    locs = jnp.array([-1.0, 1.0])

    def model(data):
        x = None
        for i, y in markov(enumerate(data)):
            probs = init_probs if x is None else transition_probs[x]
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs))
            numpyro.sample(f"y_{i}", dist.Normal(locs[x], 1), obs=y)
        return x

    def fun_model(data):
        def transition_fn(x, y):
            probs = init_probs if x is None else transition_probs[x]
            x = numpyro.sample("x", dist.Categorical(probs))
            numpyro.sample("y", dist.Normal(locs[x], 1), obs=y)
            return x, 1

        x, collections = scan(transition_fn, None, data)
        assert collections.shape == data.shape[:1]
        return x

    expected_log_joint = log_density(enum(config_enumerate(model)), (data,), {}, {})[0]
    actual_log_joint = log_density(enum(config_enumerate(fun_model)), (data,), {}, {})[
        0
    ]
    assert_allclose(actual_log_joint, expected_log_joint, rtol=1e-6)

    actual_last_x = enum(config_enumerate(fun_model))(data)
    expected_last_x = enum(config_enumerate(model))(data)
    assert_allclose(actual_last_x, expected_last_x, rtol=1e-6)


def test_scan_enum_plate():
    N, D = 10, 3
    data = random.normal(random.key(0), (N, D))
    init_probs = jnp.array([0.6, 0.4])
    transition_probs = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    locs = jnp.array([-1.0, 1.0])

    def model(data):
        x = None
        D_plate = numpyro.plate("D", D, dim=-1)
        for i, y in markov(enumerate(data)):
            with D_plate:
                probs = init_probs if x is None else transition_probs[x]
                x = numpyro.sample(f"x_{i}", dist.Categorical(probs))
                numpyro.sample(f"y_{i}", dist.Normal(locs[x], 1), obs=y)

    def fun_model(data):
        def transition_fn(x, y):
            probs = init_probs if x is None else transition_probs[x]
            with numpyro.plate("D", D, dim=-1):
                x = numpyro.sample("x", dist.Categorical(probs))
                numpyro.sample("y", dist.Normal(locs[x], 1), obs=y)
            return x, None

        scan(transition_fn, None, data)

    expected_log_joint = log_density(
        enum(config_enumerate(model), -2), (data,), {}, {}
    )[0]
    actual_log_joint = log_density(
        enum(config_enumerate(fun_model), -2), (data,), {}, {}
    )[0]
    assert_allclose(actual_log_joint, expected_log_joint)


def test_scan_enum_separated_plates_same_dim():
    N, D1, D2 = 10, 3, 4
    data = random.normal(random.key(0), (N, D1 + D2))
    data1, data2 = data[:, :D1], data[:, D1:]
    init_probs = jnp.array([0.6, 0.4])
    transition_probs = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    locs = jnp.array([-1.0, 1.0])

    def model(data1, data2):
        x = None
        D1_plate = numpyro.plate("D1", D1, dim=-1)
        D2_plate = numpyro.plate("D2", D2, dim=-1)
        for i, (y1, y2) in markov(enumerate(zip(data1, data2))):
            probs = init_probs if x is None else transition_probs[x]
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs))
            with D1_plate:
                numpyro.sample(f"y1_{i}", dist.Normal(locs[x], 1), obs=y1)
            with D2_plate:
                numpyro.sample(f"y2_{i}", dist.Normal(locs[x], 1), obs=y2)

    def fun_model(data1, data2):
        def transition_fn(x, y):
            y1, y2 = y
            probs = init_probs if x is None else transition_probs[x]
            x = numpyro.sample("x", dist.Categorical(probs))
            with numpyro.plate("D1", D1, dim=-1):
                numpyro.sample("y1", dist.Normal(locs[x], 1), obs=y1)
            with numpyro.plate("D2", D2, dim=-1):
                numpyro.sample("y2", dist.Normal(locs[x], 1), obs=y2)
            return x, None

        scan(transition_fn, None, (data1, data2))

    actual_log_joint = log_density(
        enum(config_enumerate(fun_model), -2), (data1, data2), {}, {}
    )[0]
    expected_log_joint = log_density(
        enum(config_enumerate(model), -2), (data1, data2), {}, {}
    )[0]
    assert_allclose(actual_log_joint, expected_log_joint)


def test_scan_enum_separated_plate_discrete():
    N, D = 10, 3
    data = random.normal(random.key(0), (N, D))
    transition_probs = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    locs = jnp.array([[-1.0, 1.0], [2.0, 3.0]])

    def model(data):
        x = 0
        D_plate = numpyro.plate("D", D, dim=-1)
        for i, y in markov(enumerate(data)):
            probs = transition_probs[x]
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs))
            with D_plate:
                w = numpyro.sample(f"w_{i}", dist.Bernoulli(0.6))
                numpyro.sample(f"y_{i}", dist.Normal(Vindex(locs)[x, w], 1), obs=y)

    def fun_model(data):
        def transition_fn(x, y):
            probs = transition_probs[x]
            x = numpyro.sample("x", dist.Categorical(probs))
            with numpyro.plate("D", D, dim=-1):
                w = numpyro.sample("w", dist.Bernoulli(0.6))
                numpyro.sample("y", dist.Normal(Vindex(locs)[x, w], 1), obs=y)
            return x, None

        scan(transition_fn, 0, data)

    actual_log_joint = log_density(
        enum(config_enumerate(fun_model), -2), (data,), {}, {}
    )[0]
    expected_log_joint = log_density(
        enum(config_enumerate(model), -2), (data,), {}, {}
    )[0]
    assert_allclose(actual_log_joint, expected_log_joint)


def test_scan_enum_discrete_outside():
    data = random.normal(random.key(0), (10,))
    probs = jnp.array([[[0.8, 0.2], [0.1, 0.9]], [[0.7, 0.3], [0.6, 0.4]]])
    locs = jnp.array([-1.0, 1.0])

    def model(data):
        w = numpyro.sample("w", dist.Bernoulli(0.6))
        x = 0
        for i, y in markov(enumerate(data)):
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs[w, x]))
            numpyro.sample(f"y_{i}", dist.Normal(locs[x], 1), obs=y)

    def fun_model(data):
        w = numpyro.sample("w", dist.Bernoulli(0.6))

        def transition_fn(x, y):
            x = numpyro.sample("x", dist.Categorical(probs[w, x]))
            numpyro.sample("y", dist.Normal(locs[x], 1), obs=y)
            return x, None

        scan(transition_fn, 0, data)

    actual_log_joint = log_density(enum(config_enumerate(fun_model)), (data,), {}, {})[
        0
    ]
    expected_log_joint = log_density(enum(config_enumerate(model)), (data,), {}, {})[0]
    assert_allclose(actual_log_joint, expected_log_joint)


def test_scan_enum_two_latents():
    num_steps = 11
    data = random.normal(random.key(0), (num_steps,))
    probs_x = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    probs_w = jnp.array([[0.7, 0.3], [0.6, 0.4]])
    locs = jnp.array([[-1.0, 1.0], [2.0, 3.0]])

    def model(data):
        x = w = 0
        for i, y in markov(enumerate(data)):
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs_x[x]))
            w = numpyro.sample(f"w_{i}", dist.Categorical(probs_w[w]))
            numpyro.sample(f"y_{i}", dist.Normal(locs[w, x], 1), obs=y)

    def fun_model(data):
        def transition_fn(carry, y):
            x, w = carry
            x = numpyro.sample("x", dist.Categorical(probs_x[x]))
            w = numpyro.sample("w", dist.Categorical(probs_w[w]))
            numpyro.sample("y", dist.Normal(locs[w, x], 1), obs=y)
            # also test if scan's `ys` are recorded corrected
            return (x, w), x

        scan(transition_fn, (0, 0), data)

    actual_log_joint = log_density(enum(config_enumerate(fun_model)), (data,), {}, {})[
        0
    ]
    expected_log_joint = log_density(enum(config_enumerate(model)), (data,), {}, {})[0]
    assert_allclose(actual_log_joint, expected_log_joint)


def test_scan_enum_scan_enum():
    num_steps = 11
    data_x = random.normal(random.key(0), (num_steps,))
    data_w = data_x[:-1] + 1
    probs_x = jnp.array([[0.8, 0.2], [0.1, 0.9]])
    probs_w = jnp.array([[0.7, 0.3], [0.6, 0.4]])
    locs_x = jnp.array([-1.0, 1.0])
    locs_w = jnp.array([2.0, 3.0])

    def model(data_x, data_w):
        x = w = 0
        for i, y in markov(enumerate(data_x)):
            x = numpyro.sample(f"x_{i}", dist.Categorical(probs_x[x]))
            numpyro.sample(f"y_x_{i}", dist.Normal(locs_x[x], 1), obs=y)

        for i, y in markov(enumerate(data_w)):
            w = numpyro.sample(f"w{i}", dist.Categorical(probs_w[w]))
            numpyro.sample(f"y_w_{i}", dist.Normal(locs_w[w], 1), obs=y)

    def fun_model(data_x, data_w):
        def transition_fn(name, probs, locs, x, y):
            x = numpyro.sample(name, dist.Categorical(probs[x]))
            numpyro.sample("y_" + name, dist.Normal(locs[x], 1), obs=y)
            return x, None

        scan(partial(transition_fn, "x", probs_x, locs_x), 0, data_x)
        scan(partial(transition_fn, "w", probs_w, locs_w), 0, data_w)

    actual_log_joint = log_density(
        enum(config_enumerate(fun_model)), (data_x, data_w), {}, {}
    )[0]
    expected_log_joint = log_density(
        enum(config_enumerate(model)), (data_x, data_w), {}, {}
    )[0]
    assert_allclose(actual_log_joint, expected_log_joint)


@pytest.mark.parametrize("history", [2, 3])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 10, 11, 12, 13])
def test_scan_history(history, T):
    def model():
        p = numpyro.param("p", 0.25 * jnp.ones((2, 2, 2)))
        q = numpyro.param("q", 0.25 * jnp.ones(2))
        z = numpyro.sample("z", dist.Bernoulli(0.5))
        x_prev = 0
        x_curr = 0
        for t in markov(range(T), history=history):
            probs = p[x_prev, x_curr, z]
            x_prev, x_curr = (
                x_curr,
                numpyro.sample("x_{}".format(t), dist.Bernoulli(probs)),
            )
            numpyro.sample("y_{}".format(t), dist.Bernoulli(q[x_curr]), obs=0)
        return x_prev, x_curr

    def fun_model():
        p = numpyro.param("p", 0.25 * jnp.ones((2, 2, 2)))
        q = numpyro.param("q", 0.25 * jnp.ones(2))
        z = numpyro.sample("z", dist.Bernoulli(0.5))

        def transition_fn(carry, y):
            x_prev, x_curr = carry
            probs = p[x_prev, x_curr, z]
            x_prev, x_curr = x_curr, numpyro.sample("x", dist.Bernoulli(probs))
            numpyro.sample("y", dist.Bernoulli(q[x_curr]), obs=y)
            return (x_prev, x_curr), None

        (x_prev, x_curr), _ = scan(transition_fn, (0, 0), jnp.zeros(T), history=history)
        return x_prev, x_curr

    expected_log_joint = log_density(enum(config_enumerate(model)), (), {}, {})[0]
    actual_log_joint = log_density(enum(config_enumerate(fun_model)), (), {}, {})[0]
    assert_allclose(actual_log_joint, expected_log_joint, rtol=1e-6)

    expected_x_prev, expected_x_curr = enum(config_enumerate(model))()
    actual_x_prev, actual_x_curr = enum(config_enumerate(fun_model))()
    assert_allclose(actual_x_prev, expected_x_prev)
    assert_allclose(actual_x_curr, expected_x_curr)


def test_scan_enum_history_0():
    def model(ys):
        z = numpyro.sample("z", dist.Bernoulli(0.2), infer={"enumerate": "parallel"})

        def transition_fn(c, y):
            numpyro.sample("y", dist.Normal(z, 1), obs=y)
            return None, None

        scan(transition_fn, None, ys)

    actual, trace = log_density(
        model=enum(model, first_available_dim=-1),
        model_args=(jnp.arange(3),),
        model_kwargs={},
        params={},
    )
    z_factor = trace["z"]["fn"].log_prob(trace["z"]["value"])
    prev_y_factor = trace["_PREV_y"]["fn"].log_prob(trace["_PREV_y"]["value"])
    y_factor = trace["y"]["fn"].log_prob(trace["y"]["value"]).sum(0)
    expected = jax.nn.logsumexp(z_factor + prev_y_factor + y_factor)
    assert_allclose(actual, expected)


def test_missing_plate(monkeypatch):
    K, N = 3, 1000

    @config_enumerate
    def gmm(data):
        mix_proportions = numpyro.sample("phi", dist.Dirichlet(jnp.ones(K)))
        # plate/to_event is missing here
        cluster_means = numpyro.sample("cluster_means", dist.Normal(jnp.arange(K), 1.0))

        with numpyro.plate("data", data.shape[0], dim=-1):
            assignments = numpyro.sample(
                "assignments", dist.Categorical(mix_proportions)
            )
            numpyro.sample(
                "obs", dist.Normal(cluster_means[assignments], 1.0), obs=data
            )

    true_cluster_means = jnp.array([1.0, 5.0, 10.0])
    true_mix_proportions = jnp.array([0.1, 0.3, 0.6])
    cluster_assignments = dist.Categorical(true_mix_proportions).sample(
        random.key(0), (N,)
    )
    data = dist.Normal(true_cluster_means[cluster_assignments], 1.0).sample(
        random.key(1)
    )

    nuts_kernel = NUTS(gmm)
    mcmc = MCMC(nuts_kernel, num_warmup=500, num_samples=500)
    with pytest.raises(ValueError, match="Missing a plate statement"):
        mcmc.run(random.key(2), data)

    monkeypatch.setattr(numpyro.infer.util, "_validate_model", lambda model_trace: None)
    with pytest.raises(Exception):
        mcmc.run(random.key(2), data)
    assert len(_PYRO_STACK) == 0


@pytest.mark.parametrize(
    "i_size, j_size, k_size", [(1, 1, 1), (1, 2, 1), (2, 1, 1), (1, 1, 2)]
)
def test_singleton_plate_works(i_size, j_size, k_size):
    def model():
        with numpyro.plate("i", i_size, dim=-3):
            with numpyro.plate("j", j_size, dim=-2):
                with numpyro.plate("k", k_size, dim=-1):
                    numpyro.sample("a", dist.Normal())

    model = enum(numpyro.handlers.seed(model, rng_seed=0), first_available_dim=-4)

    log_density(model, (), {}, {})


def test_shifted_discrete_uniform_enumeration():
    @config_enumerate
    def model():
        x = numpyro.sample("x", dist.DiscreteUniform(3, 7))
        numpyro.sample("y", dist.Bernoulli(jnp.where(x == 7, 0.9, 0.1)), obs=1)
        return x

    actual = log_density(enum(model, first_available_dim=-1), (), {}, {})[0]
    assert_allclose(actual, np.log(0.26), rtol=1e-6)
    assert_allclose(infer_discrete(model, first_available_dim=-1, temperature=0)(), 7)


def test_discrete_uniform_float_bounds_enum_indices():
    locations = jnp.arange(4.0)

    @config_enumerate
    def model():
        x = numpyro.sample("x", dist.DiscreteUniform(0.0, 3.0))
        numpyro.sample("y", dist.Normal(locations[x], 1.0), obs=2.9)
        return x

    expected = jnp.log(jnp.mean(jnp.exp(dist.Normal(locations, 1.0).log_prob(2.9))))
    actual = log_density(enum(model, first_available_dim=-1), (), {}, {})[0]
    assert_allclose(actual, expected, rtol=1e-6)
    result = infer_discrete(model, first_available_dim=-1, temperature=0)()
    assert result == 3
    assert result.dtype == jnp.result_type(int)


@pytest.mark.parametrize("temperature", [0, 1])
def test_custom_expanded_support_enumeration(temperature):
    values = np.arange(5)[:, None] + np.array([3, 10, 20])

    class ExpandedUniform(dist.Distribution):
        arg_constraints = {}
        support = dist.constraints.positive_integer
        has_enumerate_support = True

        def __init__(self):
            super().__init__((3,))

        def enumerate_support(self, expand=True):
            return jnp.asarray(values)

        def log_prob(self, value):
            valid = jnp.any(value[..., None] == jnp.asarray(values.T), axis=-1)
            return jnp.where(valid, -jnp.log(5.0), -jnp.inf)

    @config_enumerate
    def model():
        with numpyro.plate("batch", 3):
            x = numpyro.sample("x", ExpandedUniform())
            numpyro.sample(
                "y", dist.Bernoulli(jnp.where(x == values[-1], 0.9, 0.1)), obs=1
            )
        return x

    actual = log_density(enum(model, first_available_dim=-2), (), {}, {})[0]
    assert_allclose(actual, 3 * np.log(0.26), rtol=1e-6)
    result = infer_discrete(
        model, first_available_dim=-2, temperature=temperature, rng_key=random.key(0)
    )()
    assert result.shape == (3,)
    assert jnp.all(jnp.any(result[None, :] == values, axis=0))
    if temperature == 0:
        assert_allclose(result, values[-1])


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_zero_inflated_shifted_support_enumeration(logits, batch_size):
    gates = np.array([0.4, 0.8])[:batch_size]
    kwargs = {"gate_logits": np.log(gates / (1 - gates))} if logits else {"gate": gates}

    @config_enumerate
    def model():
        with numpyro.plate("batch", batch_size):
            x = numpyro.sample(
                "x", dist.ZeroInflatedDistribution(dist.DiscreteUniform(3, 7), **kwargs)
            )
            numpyro.sample("y", dist.Bernoulli(jnp.where(x == 7, 0.9, 0.1)), obs=1)
        return x

    actual = log_density(enum(model, first_available_dim=-2), (), {}, {})[0]
    expected = np.log(0.1 * gates + 0.26 * (1 - gates)).sum()
    assert_allclose(actual, expected, rtol=1e-6)
    actual_map = infer_discrete(model, first_available_dim=-2, temperature=0)()
    assert_allclose(actual_map, np.array([7, 0])[:batch_size])
