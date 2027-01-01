# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import logsumexp
from scipy.stats import genpareto

import jax
from jax import random
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist
from numpyro.infer import (
    SVI,
    PSISResult,
    Trace_ELBO,
    init_to_value,
    psis_diagnostic,
    psis_weights,
)
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, AutoNormal
from numpyro.infer.importance import (
    _fit_generalized_pareto,
    _gpd_icdf,
    _psis_fit,
    _psis_khat,
)

# --- Model/guide helpers ---


def normal_model(zdim):
    numpyro.sample("z", dist.Normal(jnp.zeros(zdim), 1.0).to_event(1))


def normal_guide_factory(zdim, scale):
    def guide(d):
        numpyro.sample(
            "z",
            dist.Normal(jnp.zeros(d), scale * jnp.ones(d)).to_event(1),
        )

    return guide


def _synthetic_log_weights(scale, zdim=3, n=50_000, seed=42):
    """Generate synthetic log importance weights from Normal model/guide."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, scale, size=(n, zdim))
    log_model = -0.5 * np.sum(z**2, axis=1) - 0.5 * zdim * np.log(2 * np.pi)
    log_guide = -0.5 * np.sum(z**2 / scale**2, axis=1) - 0.5 * zdim * np.log(
        2 * np.pi * scale**2
    )
    return log_model - log_guide


# --- Model/guide diagnostic tests ---


@pytest.mark.parametrize("zdim", [1, 5])
@pytest.mark.parametrize(
    "scale, khat_range",
    [
        (0.5, (0.4, 1.2)),
        (0.95, (-0.1, 0.35)),
    ],
)
def test_psis_diagnostic_normal_model(zdim, scale, khat_range):
    """PSIS k-hat should reflect guide quality for Normal model/guide pairs."""
    guide = normal_guide_factory(zdim, scale)
    khat = psis_diagnostic(
        random.key(0),
        {},
        normal_model,
        guide,
        zdim,
        num_particles=20_000,
    )
    lo, hi = khat_range
    assert lo < khat < hi, f"k-hat={khat:.3f} not in ({lo}, {hi})"


# --- Cross-implementation comparison via precomputed reference values ---

# Reference k-hat values computed using both Vehtari's gpdfitnew (BSD-3, psis.py)
# and Pyro 1.9.1 psis_diagnostic pipeline on identical synthetic log weights.
# Both agree with our implementation to ~1e-15.
_PIPELINE_REFERENCE_KHAT = {
    # scale: k_hat (from Vehtari reference; Pyro agrees to ~1e-15)
    0.5: 0.9080815512205151,
    0.7: 0.6371459500343336,
    0.9: 0.27494481323913184,
    0.99: 0.08018355166699344,
}


@pytest.mark.parametrize("scale", [0.5, 0.7, 0.9, 0.99])
def test_psis_khat_matches_reference_pipeline(scale):
    """Full k-hat pipeline matches precomputed reference from Vehtari/Pyro."""
    lw = _synthetic_log_weights(scale=scale, n=50_000)
    k_ours = _psis_khat(lw)
    k_ref = _PIPELINE_REFERENCE_KHAT[scale]
    assert_allclose(k_ours, k_ref, atol=1e-10)


# --- Paper-aligned validation ---


@pytest.mark.parametrize(
    "scale, expected_regime",
    [
        (0.3, "unreliable"),  # k >= 0.7
        (0.5, "unreliable"),  # k >= 0.7 (narrow guide, high dim mismatch)
        (0.7, "marginal"),  # 0.5 <= k < 0.7
        (0.95, "good"),  # k < 0.5
        (0.99, "good"),  # k < 0.5
    ],
)
def test_psis_khat_regime_classification(scale, expected_regime):
    """Verify k-hat regimes match paper thresholds (Vehtari et al. 2024).

    Uses deterministic synthetic log weights (large n) so regime boundaries
    are stable without needing expensive model/guide evaluation.
    """
    lw = _synthetic_log_weights(scale=scale, zdim=3, n=100_000)
    khat = _psis_khat(lw)

    if expected_regime == "good":
        assert khat < 0.5, f"Expected good (k<0.5), got k={khat:.3f}"
    elif expected_regime == "marginal":
        assert 0.5 <= khat < 0.7, f"Expected marginal (0.5<=k<0.7), got k={khat:.3f}"
    elif expected_regime == "unreliable":
        assert khat >= 0.7, f"Expected unreliable (k>=0.7), got k={khat:.3f}"


# --- Batching tests ---


def test_psis_diagnostic_batching():
    """chunk_size should produce the same k-hat as no batching."""
    zdim = 2
    scale = 0.8
    guide = normal_guide_factory(zdim, scale)

    khat_full = psis_diagnostic(
        random.key(42),
        {},
        normal_model,
        guide,
        zdim,
        num_particles=10_000,
    )
    khat_batched = psis_diagnostic(
        random.key(42),
        {},
        normal_model,
        guide,
        zdim,
        num_particles=10_000,
        chunk_size=2_000,
    )
    assert_allclose(khat_full, khat_batched, atol=1e-6)


def test_psis_diagnostic_batching_non_divisible():
    """Non-evenly-divisible batch size should produce the same k-hat."""
    zdim = 2
    scale = 0.8
    guide = normal_guide_factory(zdim, scale)

    khat_full = psis_diagnostic(
        random.key(42),
        {},
        normal_model,
        guide,
        zdim,
        num_particles=1_000,
    )
    khat_batched = psis_diagnostic(
        random.key(42),
        {},
        normal_model,
        guide,
        zdim,
        num_particles=1_000,
        chunk_size=300,
    )
    assert_allclose(khat_full, khat_batched, atol=1e-6)


# --- Input validation tests ---


@pytest.mark.parametrize("fn", [psis_diagnostic, psis_weights])
@pytest.mark.parametrize("num_particles", [0, 1])
def test_psis_diagnostic_rejects_num_particles_below_2(fn, num_particles):
    """num_particles < 2 should raise ValueError."""
    guide = normal_guide_factory(1, 0.5)
    with pytest.raises(ValueError, match="num_particles must be at least 2"):
        fn(random.key(0), {}, normal_model, guide, 1, num_particles=num_particles)


def test_psis_khat_float32_extreme_tail_matches_float64():
    """float32 log-weights spanning > 104 nats should not underflow to a false good k-hat."""
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 1.0, size=(2000, 2))
    mu2 = np.array([2.2, 2.2])
    log_p = np.logaddexp(
        -0.5 * np.sum(z**2, axis=1),
        160.0 - 0.5 * np.sum((z - mu2) ** 2 / 0.12**2, axis=1),
    )
    log_q = -0.5 * np.sum(z**2, axis=1)
    lw_f64 = log_p - log_q
    lw_f32 = lw_f64.astype(np.float32)

    k_f64 = _psis_khat(lw_f64)
    k_f32 = _psis_khat(lw_f32)
    assert k_f64 >= 0.7
    assert_allclose(k_f32, k_f64, rtol=1e-4)


def test_psis_diagnostic_miscentered_svi_float32():
    """Miscentered SVI guide should report unreliable k-hat in float32."""

    def target_model():
        numpyro.sample("z", dist.Normal(100.0, 1.0))

    guide = AutoNormal(
        target_model,
        init_loc_fn=init_to_value(values={"z": jnp.array(0.0)}),
        init_scale=1.0,
    )
    svi = SVI(target_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    svi_result = svi.run(random.key(0), 10, progress_bar=False)

    khat = psis_diagnostic(
        random.key(1),
        svi_result.params,
        target_model,
        guide,
        num_particles=5_000,
    )
    assert khat >= 0.7


# --- Degenerate tail tests ---


def test_psis_diagnostic_perfect_guide_returns_inf():
    """A perfect guide (model == guide) returns inf (no tail to fit).

    This matches both Vehtari's reference and Pyro's behavior: when all
    importance weights are identical, there is no tail variance and
    the GPD fit is undefined.
    """

    def model():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    def guide():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.warns(match="Not enough tail samples"):
        khat = psis_diagnostic(random.key(0), {}, model, guide, num_particles=1_000)
    assert khat == float("inf")


# --- Model with observations and trained params ---


def test_psis_diagnostic_with_observations():
    """psis_diagnostic works with models that have observed data."""

    def model(x):
        loc = numpyro.sample("loc", dist.Normal(0.0, 10.0))
        numpyro.sample("obs", dist.Normal(loc, 1.0), obs=x)

    def guide(x):
        loc_mean = numpyro.param("loc_mean", 0.0)
        loc_scale = numpyro.param(
            "loc_scale", 1.0, constraint=dist.constraints.positive
        )
        numpyro.sample("loc", dist.Normal(loc_mean, loc_scale))

    x_obs = jnp.array(3.0)

    # Train briefly so param_map is non-empty
    optimizer = numpyro.optim.Adam(0.1)
    svi = SVI(model, guide, optimizer, Trace_ELBO())
    svi_result = svi.run(random.key(0), 500, x_obs)
    params = svi_result.params

    khat = psis_diagnostic(
        random.key(1),
        params,
        model,
        guide,
        x_obs,
        num_particles=5_000,
    )
    assert np.isfinite(khat)
    # Trained guide should be reasonable
    assert khat < 1.0


# --- GPD fitting tests ---


@pytest.mark.parametrize("k", [0.1, 0.5, 1.0])
def test_fit_generalized_pareto_recovers_shape(k):
    """Fit GPD to synthetic samples and verify recovered shape parameter."""
    rng = np.random.default_rng(42)
    x = genpareto.rvs(c=k, scale=1.0, size=5000, random_state=rng)
    k_hat, sigma_hat = _fit_generalized_pareto(x)
    assert_allclose(k_hat, k, atol=0.15)


@pytest.mark.parametrize("k", [0.1, 0.5, 1.0])
def test_fit_generalized_pareto_recovers_scale(k):
    """Fit GPD to synthetic samples and verify recovered scale parameter."""
    rng = np.random.default_rng(42)
    x = genpareto.rvs(c=k, scale=2.0, size=5000, random_state=rng)
    k_hat, sigma_hat = _fit_generalized_pareto(x)
    assert_allclose(sigma_hat, 2.0, atol=0.5)


# Reference values (precomputed from Vehtari gpdfitnew + Pyro 1.9.1)
_REFERENCE_VALUES = {
    # k_true: (k_ref, sigma_ref) — independent rng(123) per k
    0.1: (0.11030538299874189, 0.9689311464171625),
    0.5: (0.5035203992870904, 0.966373900167903),
    1.0: (0.9891947607352517, 0.9688794540950301),
}


@pytest.mark.parametrize("k_true", [0.1, 0.5, 1.0])
def test_fit_generalized_pareto_matches_reference(k_true):
    """Cross-check against precomputed reference values from Vehtari's gpdfitnew."""
    rng = np.random.default_rng(123)
    x = genpareto.rvs(c=k_true, scale=1.0, size=3000, random_state=rng)
    k_ours, sigma_ours = _fit_generalized_pareto(x)
    k_ref, sigma_ref = _REFERENCE_VALUES[k_true]
    assert_allclose(k_ours, k_ref, atol=1e-10)
    assert_allclose(sigma_ours, sigma_ref, atol=1e-10)


def test_fit_generalized_pareto_rejects_2d():
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2 elements"):
        _fit_generalized_pareto(np.ones((5, 2)))


def test_fit_generalized_pareto_rejects_empty():
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2 elements"):
        _fit_generalized_pareto(np.array([]))


def test_fit_generalized_pareto_rejects_scalar():
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2 elements"):
        _fit_generalized_pareto(np.array(1.0))


def test_fit_generalized_pareto_rejects_length_one():
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2 elements"):
        _fit_generalized_pareto(np.array([1.0]))


def test_fit_generalized_pareto_n2():
    """n=2 is the minimum valid input; should produce finite results."""
    k, sigma = _fit_generalized_pareto(np.array([1.0, 2.0]))
    assert np.isfinite(k)
    assert np.isfinite(sigma)


def test_fit_generalized_pareto_small_sample():
    """n=20 should produce finite results."""
    rng = np.random.default_rng(42)
    x = genpareto.rvs(c=0.5, scale=1.0, size=20, random_state=rng)
    k_hat, sigma_hat = _fit_generalized_pareto(x)
    assert np.isfinite(k_hat)
    assert np.isfinite(sigma_hat)
    assert sigma_hat > 0


def test_fit_generalized_pareto_zeros_in_input():
    """Input containing zeros produces nan sigma (matching reference behavior)."""
    k, sigma = _fit_generalized_pareto(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    # k is still finite (prior regularization), sigma is nan (division by zero
    # in the internal computation). This matches Vehtari's gpdfitnew exactly.
    assert np.isfinite(k)
    assert np.isnan(sigma)


def test_fit_generalized_pareto_all_identical():
    """All-identical positive values produce nan sigma (matching reference)."""
    k, sigma = _fit_generalized_pareto(np.ones(100))
    assert np.isfinite(k)
    assert np.isnan(sigma)


# Reference sorted smoothed log-weight values (min, cutoff, first tail,
# 5th-largest, max) matching ArviZ psislw / scipy genpareto.ppf on
# _synthetic_log_weights(scale, n=50_000). scale=0.99 exercises max truncation.
_PIPELINE_REFERENCE_PSIS_QUANTILES = {
    0.5: (
        -12.961937246955603,
        -8.940835120760212,
        -8.940232937390283,
        -4.511870104175612,
        -2.5177496727045474,
    ),
    0.7: (
        -11.912474348637042,
        -9.178124902824177,
        -9.177715078920144,
        -6.130389907319333,
        -4.7353538458651485,
    ),
    0.9: (
        -11.138808907579605,
        -10.120129702276772,
        -10.119976718759611,
        -8.954264102941513,
        -8.386642702799866,
    ),
    0.99: (
        -10.850159552567053,
        -10.743466309485333,
        -10.743450233041568,
        -10.618773745134034,
        -10.555597371043007,
    ),
}


class TestPsisWeights:
    @pytest.mark.parametrize("k", [-0.4, 0.0, 1e-17, 0.5, 1.2])
    @pytest.mark.parametrize("sigma", [0.3, 2.5])
    def test_gpd_icdf_matches_scipy(self, k, sigma):
        p = (np.arange(50) + 0.5) / 50.0
        assert_allclose(
            _gpd_icdf(p, k, sigma), genpareto.ppf(p, c=k, scale=sigma), atol=1e-12
        )

    @pytest.mark.parametrize("scale", [0.5, 0.7, 0.9, 0.99])
    def test_psis_fit_matches_reference(self, scale):
        lw = _synthetic_log_weights(scale=scale, n=50_000)
        smoothed_lw, khat = _psis_fit(lw)

        assert smoothed_lw.dtype == np.float64
        assert smoothed_lw.shape == lw.shape
        assert_allclose(khat, _PIPELINE_REFERENCE_KHAT[scale], atol=1e-10)
        assert_allclose(logsumexp(smoothed_lw), 0.0, atol=1e-12)

        order = np.argsort(lw)
        slw = smoothed_lw[order]
        assert np.all(np.diff(slw) >= 0)

        M = math.ceil(min(0.2 * len(lw), 3 * math.sqrt(len(lw))))
        observed = (slw[0], slw[-(M + 1)], slw[-M], slw[-5], slw[-1])
        assert_allclose(observed, _PIPELINE_REFERENCE_PSIS_QUANTILES[scale], atol=1e-12)

    def test_psis_fit_edge_cases(self):
        for bad in (
            np.array([0.0, np.nan, -1.0]),
            np.array([0.0, np.inf, -1.0]),
            np.array([-np.inf, -np.inf, -np.inf]),
        ):
            sm, k = _psis_fit(bad)
            assert np.all(np.isnan(sm))
            assert k == float("inf")

        # Partial -inf (zero-weight particles outside support) still fits finite tail
        finite = _synthetic_log_weights(scale=0.7, n=90).astype(np.float32)
        partial = np.concatenate([np.full(10, -np.inf, dtype=np.float32), finite])
        sm_inf, k_inf = _psis_fit(partial)
        assert np.all(sm_inf[:10] == -np.inf)
        assert np.isfinite(k_inf)
        assert_allclose(logsumexp(sm_inf), 0.0, atol=1e-12)

        # Large-magnitude float32 log-weights must not be misclassified as constant
        large_lw = (-1e6 + _synthetic_log_weights(scale=0.5, n=1_000)).astype(
            np.float32
        )
        _, k_large = _psis_fit(large_lw)
        assert np.isfinite(k_large) and k_large > 0.4

        # Identical upper tail (sigma=nan in GPD fit) must report k=inf, not prior pull
        deg_tail = np.concatenate([np.full(1900, -math.log(2.0)), np.zeros(100)])
        _, k_deg = _psis_fit(deg_tail)
        assert k_deg == float("inf")

        # Large k overflow in _gpd_icdf must not emit warnings
        assert np.isinf(_gpd_icdf(np.array([0.99]), 500.0, 1.0)[0])

    def test_matches_diagnostic_and_batching(self):
        zdim = 2
        guide = normal_guide_factory(zdim, 0.95)

        khat_diag = psis_diagnostic(
            random.key(42), {}, normal_model, guide, zdim, num_particles=1_000
        )
        res_full = psis_weights(
            random.key(42), {}, normal_model, guide, zdim, num_particles=1_000
        )
        res_batched = psis_weights(
            random.key(42),
            {},
            normal_model,
            guide,
            zdim,
            num_particles=1_000,
            chunk_size=300,
        )

        assert isinstance(res_full, PSISResult)
        assert isinstance(res_full.log_weights, np.ndarray)
        assert res_full.log_weights.dtype == np.float64
        assert_allclose(res_full.khat, khat_diag, atol=1e-6)
        assert_allclose(res_full.khat, res_batched.khat, atol=1e-6)
        assert_allclose(res_full.log_weights, res_batched.log_weights, atol=1e-6)
        assert_allclose(res_full.samples["z"], res_batched.samples["z"], atol=1e-6)
        assert_allclose(logsumexp(res_full.log_weights), 0.0, atol=1e-12)
        assert res_full.samples["z"].shape == (1_000, zdim)

    def test_improves_posterior_moments(self):
        y_obs = jnp.array([2.0, 2.5, 1.8, 2.2])
        # Exact conjugate posterior for Normal(0, 2) prior and 4 Normal(mu, 1) obs:
        # precision = 1/4 + 4 = 4.25, mean = sum(y)/4.25 = 2.0, sd = 1/sqrt(4.25)
        true_mean = float(jnp.sum(y_obs)) / 4.25
        true_sd = 1.0 / np.sqrt(4.25)

        def model(y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
            numpyro.sample("obs", dist.Normal(mu, 1.0), obs=y)

        def guide(y):
            # Biased and underdispersed approximation (k-hat stays well below 0.7)
            numpyro.sample("mu", dist.Normal(1.70, 0.42))

        res = psis_weights(random.key(0), {}, model, guide, y_obs, num_particles=6_000)
        assert res.khat < 0.7

        draws = np.asarray(res.samples["mu"], dtype=np.float64)
        weights = np.exp(res.log_weights)

        raw_mean = float(np.mean(draws))
        raw_sd = float(np.std(draws))
        psis_mean = float(np.sum(weights * draws))
        psis_sd = float(np.sqrt(np.sum(weights * (draws - psis_mean) ** 2)))

        assert abs(psis_mean - true_mean) < 0.04
        assert abs(psis_mean - true_mean) < 0.25 * abs(raw_mean - true_mean)
        assert abs(psis_sd - true_sd) < 0.04
        assert abs(psis_sd - true_sd) < 0.5 * abs(raw_sd - true_sd)

    def test_autoguide_constrained_and_deterministic(self):
        def model(y=None):
            z = numpyro.sample("z", dist.LogNormal(0.0, 0.5))
            numpyro.deterministic("z_sq", z**2)
            numpyro.sample("obs", dist.LogNormal(jnp.log(z), 0.5), obs=y)

        y_obs = jnp.array(1.5)
        trained_guide = AutoLowRankMultivariateNormal(model)
        svi = SVI(model, trained_guide, numpyro.optim.Adam(0.02), Trace_ELBO())
        svi_result = svi.run(random.key(0), 500, y_obs, progress_bar=False)

        fresh_guide = AutoLowRankMultivariateNormal(model)
        with jax.checking_leaks():
            res = psis_weights(
                random.key(1),
                svi_result.params,
                model,
                fresh_guide,
                y_obs,
                num_particles=1_000,
            )
        assert set(res.samples.keys()) == {"z", "z_sq"}
        assert "_auto_latent" not in res.samples
        assert "obs" not in res.samples
        assert jnp.all(res.samples["z"] > 0.0)
        assert_allclose(res.samples["z_sq"], res.samples["z"] ** 2, rtol=1e-5)
        assert res.khat < min(1.0 - 1.0 / np.log10(1_000), 0.7)

    @pytest.mark.parametrize("num_particles", [100, 1_000])
    def test_constant_weights_uniform_no_warning(self, num_particles):
        def perfect_model():
            numpyro.sample("z", dist.Normal(0.0, 1.0))

        expected_lw = np.full(num_particles, -np.log(num_particles))

        res_eq = psis_weights(
            random.key(0),
            {},
            perfect_model,
            perfect_model,
            num_particles=num_particles,
        )
        assert res_eq.khat == float("inf")
        assert_allclose(res_eq.log_weights, expected_lw, atol=1e-12)

        def conj_model(x):
            w = numpyro.sample("w", dist.Normal(0.0, 1.0))
            numpyro.sample("x", dist.Normal(w, 1.0), obs=x)

        def exact_guide(x):
            numpyro.sample("w", dist.Normal(1.0, jnp.sqrt(0.5)))

        res_conj = psis_weights(
            random.key(0), {}, conj_model, exact_guide, 2.0, num_particles=num_particles
        )
        assert res_conj.khat == float("inf")
        assert_allclose(res_conj.log_weights, expected_lw, atol=1e-12)

    @pytest.mark.parametrize(
        "num_particles, expected_threshold",
        [(100, "0.50"), (2_500, "0.70")],
    )
    def test_khat_threshold_warning(self, num_particles, expected_threshold):
        def shifted_model():
            numpyro.sample("z", dist.Normal(5.0, 1.0))

        def zero_guide():
            numpyro.sample("z", dist.Normal(0.0, 1.0))

        with pytest.warns(match=rf"exceeds threshold \({expected_threshold}\)"):
            res = psis_weights(
                random.key(0),
                {},
                shifted_model,
                zero_guide,
                num_particles=num_particles,
            )
        assert res.khat >= float(expected_threshold)
        assert_allclose(logsumexp(res.log_weights), 0.0, atol=1e-12)

    def test_insufficient_tail_warning(self):
        guide = normal_guide_factory(1, 0.5)
        with pytest.warns(match="Not enough tail samples"):
            res = psis_weights(
                random.key(0), {}, normal_model, guide, 1, num_particles=20
            )
        assert res.khat == float("inf")
        assert_allclose(logsumexp(res.log_weights), 0.0, atol=1e-12)

    @pytest.mark.parametrize("fn", [psis_diagnostic, psis_weights])
    def test_rejects_missing_model_latents(self, fn):
        def model(x):
            numpyro.sample("z", dist.Normal(0.0, 1.0))
            w = numpyro.sample("w", dist.Normal(0.0, 1.0))
            numpyro.sample("x", dist.Normal(w, 1.0), obs=x)

        def guide_missing_w(x):
            numpyro.sample("z", dist.Normal(0.0, 1.0))

        with pytest.raises(ValueError, match="missing from the guide.*'w'"):
            fn(random.key(0), {}, model, guide_missing_w, 2.0, num_particles=20)

        def enum_model():
            numpyro.sample("z", dist.Normal(0.0, 1.0))
            numpyro.sample("c", dist.Bernoulli(0.5), infer={"enumerate": "parallel"})

        def guide_missing_c():
            numpyro.sample("z", dist.Normal(0.0, 1.0))

        with pytest.raises(ValueError, match="missing from the guide.*'c'"):
            fn(random.key(0), {}, enum_model, guide_missing_c, num_particles=20)

    @pytest.mark.parametrize("fn", [psis_diagnostic, psis_weights])
    def test_rejects_subsampled_plates(self, fn):
        data = jnp.arange(10.0)

        def model(y):
            loc = numpyro.sample("loc", dist.Normal(0.0, 1.0))
            with numpyro.plate("data", len(y), subsample_size=4) as idx:
                numpyro.sample("obs", dist.Normal(loc, 1.0), obs=y[idx])

        def guide(y):
            numpyro.sample("loc", dist.Normal(0.0, 1.0))

        with pytest.raises(ValueError, match="subsampled plates.*'data'"):
            fn(random.key(0), {}, model, guide, data, num_particles=20)
