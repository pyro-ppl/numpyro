# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import logsumexp
from scipy.stats import genpareto

from jax import random
import jax.numpy as jnp

import numpyro
from numpyro.diagnostics import print_summary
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


@pytest.mark.parametrize("num_particles", [0, 1])
def test_psis_diagnostic_rejects_num_particles_below_2(num_particles):
    """num_particles < 2 should raise ValueError."""
    guide = normal_guide_factory(1, 0.5)
    with pytest.raises(ValueError, match="num_particles must be at least 2"):
        psis_diagnostic(
            random.key(0), {}, normal_model, guide, 1, num_particles=num_particles
        )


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


# --- PSIS smoothed log-weights tests ---


@pytest.mark.parametrize("scale", [0.5, 0.7, 0.9, 0.99])
def test_psis_fit_matches_khat_and_normalizes(scale):
    """Smoothed log weights preserve k-hat, normalize to 1, and match GPD quantiles."""
    lw = _synthetic_log_weights(scale=scale, n=50_000)
    smoothed_lw, khat, status = _psis_fit(lw, smooth=True)

    assert status == "ok"
    assert smoothed_lw is not None
    assert_allclose(khat, _psis_khat(lw), atol=1e-14)
    assert_allclose(logsumexp(smoothed_lw), 0.0, atol=1e-13)
    assert smoothed_lw.dtype == np.float64
    assert smoothed_lw.shape == lw.shape

    # Verify exact Vehtari et al. (2024) Algorithm 1 tail order-statistic formula
    shifted = lw - lw.max()
    S = len(shifted)
    M = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S))))
    order = np.argsort(shifted, kind="mergesort")
    sorted_lw = shifted[order]
    lw_cutoff = max(np.log(np.finfo(float).tiny), float(sorted_lw[-(M + 1)]))
    tail_mask = sorted_lw > lw_cutoff
    tail_lw = sorted_lw[tail_mask]
    n_tail = len(tail_lw)
    k_fit, sigma_fit = _fit_generalized_pareto(np.exp(tail_lw) - np.exp(lw_cutoff))
    p = (np.arange(1, n_tail + 1, dtype=np.float64) - 0.5) / n_tail
    expected_tail = np.minimum(
        np.log(np.exp(lw_cutoff) + _gpd_icdf(p, k_fit, sigma_fit)), 0.0
    )
    expected = shifted.copy()
    expected[order[tail_mask]] = expected_tail
    expected -= logsumexp(expected)

    assert_allclose(smoothed_lw, expected, atol=1e-12)
    # Tail ordering is monotonically non-decreasing
    smoothed_tail = smoothed_lw[order[tail_mask]]
    assert np.all(np.diff(smoothed_tail) >= -1e-15)


def test_psis_fit_float32_matches_float64():
    """float32 heavy-tailed log weights smooth cleanly without underflow."""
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

    sm_f64, k_f64, status_f64 = _psis_fit(lw_f64, smooth=True)
    sm_f32, k_f32, status_f32 = _psis_fit(lw_f32, smooth=True)
    assert status_f64 == "ok" and status_f32 == "ok"
    assert sm_f64 is not None and sm_f32 is not None
    assert_allclose(k_f32, k_f64, rtol=1e-4)
    assert_allclose(logsumexp(sm_f32), 0.0, atol=1e-13)
    assert_allclose(sm_f32, sm_f64, atol=1e-3)


def test_psis_fit_invalid_inputs():
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2"):
        _psis_fit(np.array([0.0]), smooth=True)
    with pytest.raises(ValueError, match="Expected 1-D array with at least 2"):
        _psis_fit(np.zeros((2, 2)), smooth=True)
    sm, khat, status = _psis_fit(np.array([0.0, np.nan, -1.0]), smooth=True)
    assert status == "insufficient_tail"
    assert sm is not None and np.all(np.isnan(sm))
    assert khat == float("inf")


def test_psis_weights_matches_diagnostic_and_batching():
    """psis_weights matches psis_diagnostic k-hat and is invariant to chunk_size."""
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
    assert_allclose(logsumexp(res_full.log_weights), 0.0, atol=1e-13)
    assert res_full.samples["z"].shape == (1_000, zdim)


def test_psis_weights_improves_posterior_moments():
    """PSIS reweighting corrects bias and underdispersion in a mismatched VI guide."""
    y_obs = jnp.array([2.0, 2.5, 1.8, 2.2])
    # Exact conjugate posterior for Normal(0, 2) prior and 4 Normal(mu, 1) obs:
    # precision = 1/4 + 4 = 4.25, mean = sum(y)/4.25 = 2.0, sd = 1/sqrt(4.25)
    true_mean = float(jnp.sum(y_obs)) / 4.25
    true_sd = 1.0 / np.sqrt(4.25)

    def model(y):
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, 1.0), obs=y)

    def guide(y):
        # Biased and underdispersed approximation (k-hat stays < 0.7)
        numpyro.sample("mu", dist.Normal(1.65, 0.35))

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


def test_psis_weights_autoguides_constrained_and_deterministic(capsys):
    """psis_weights handles fresh AutoContinuous guides, deterministics, and print_summary."""

    def model(y=None):
        z = numpyro.sample("z", dist.LogNormal(0.0, 0.5))
        numpyro.deterministic("z_sq", z**2)
        numpyro.sample("obs", dist.LogNormal(jnp.log(z), 0.5), obs=y)

    y_obs = jnp.array(1.5)
    trained_guide = AutoLowRankMultivariateNormal(model)
    svi = SVI(model, trained_guide, numpyro.optim.Adam(0.02), Trace_ELBO())
    svi_result = svi.run(random.key(0), 500, y_obs, progress_bar=False)

    # Fresh uninitialized AutoGuide exercises _maybe_init_guide outside jax.vmap
    fresh_guide = AutoLowRankMultivariateNormal(model)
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

    # Returned samples and log_weights work directly with print_summary
    print_summary(res.samples, group_by_chain=False, log_weights=res.log_weights)
    captured = capsys.readouterr().out
    assert "z" in captured and "z_sq" in captured


def test_psis_weights_constant_weights_uniform_no_warning():
    """Exact posterior guide returns uniform weights without an unreliability warning."""

    def perfect_model():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    # Identical model and guide -> zero spread; must not warn
    res_eq = psis_weights(
        random.key(0), {}, perfect_model, perfect_model, num_particles=500
    )
    assert res_eq.khat == float("inf")
    assert_allclose(res_eq.log_weights, np.full(500, -np.log(500)), atol=1e-13)

    # Exact conjugate posterior guide -> constant weights up to floating-point rounding
    def conj_model(x):
        w = numpyro.sample("w", dist.Normal(0.0, 1.0))
        numpyro.sample("x", dist.Normal(w, 1.0), obs=x)

    def exact_guide(x):
        numpyro.sample("w", dist.Normal(1.0, jnp.sqrt(0.5)))

    res_conj = psis_weights(
        random.key(0), {}, conj_model, exact_guide, 2.0, num_particles=1_000
    )
    assert_allclose(logsumexp(res_conj.log_weights), 0.0, atol=1e-13)
    assert_allclose(res_conj.log_weights, np.full(1_000, -np.log(1_000)), atol=1e-4)


def test_psis_weights_sample_size_threshold_and_validation():
    """psis_weights warns above min(1 - 1/log10(S), 0.7) and validates inputs."""

    def shifted_model():
        numpyro.sample("z", dist.Normal(5.0, 1.0))

    def zero_guide():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.warns(UserWarning, match="exceeds threshold"):
        res_bad = psis_weights(
            random.key(0), {}, shifted_model, zero_guide, num_particles=2_500
        )
    assert res_bad.khat >= 0.7
    assert_allclose(logsumexp(res_bad.log_weights), 0.0, atol=1e-13)

    # At S=100, Vehtari et al. (2024) threshold is 1 - 1/log10(100) = 0.50 (< 0.7).
    # Verify a guide with 0.5 <= k < 0.7 triggers the warning at S=100.
    guide_marginal = normal_guide_factory(3, 0.48)
    with pytest.warns(UserWarning, match="0.50"):
        res_small_s = psis_weights(
            random.key(0), {}, normal_model, guide_marginal, 3, num_particles=100
        )
    assert 0.5 <= res_small_s.khat < 0.7

    # Non-constant degenerate weights (< 5 tail samples) should still warn
    def extreme_model():
        mix = dist.MixtureSameFamily(
            dist.Categorical(logits=jnp.array([0.0, 1000.0])),
            dist.Normal(jnp.array([0.0, 4.0]), jnp.array([1.0, 0.1])),
        )
        numpyro.sample("z", mix)

    def minor_guide():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.warns(UserWarning, match="Not enough tail samples"):
        res_deg = psis_weights(
            random.key(0), {}, extreme_model, minor_guide, num_particles=20
        )
    assert res_deg.khat == float("inf")
    assert_allclose(logsumexp(res_deg.log_weights), 0.0, atol=1e-13)

    def simple_model():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="num_particles must be at least 2"):
        psis_weights(random.key(0), {}, simple_model, simple_model, num_particles=1)
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        psis_weights(
            random.key(0),
            {},
            simple_model,
            simple_model,
            num_particles=10,
            chunk_size=0,
        )
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        psis_diagnostic(
            random.key(0),
            {},
            simple_model,
            simple_model,
            num_particles=10,
            chunk_size=0,
        )


def test_psis_rejects_missing_model_latents():
    """Both psis_diagnostic and psis_weights reject model latents absent from guide."""

    def model(x):
        numpyro.sample("z", dist.Normal(0.0, 1.0))
        w = numpyro.sample("w", dist.Normal(0.0, 1.0))
        numpyro.sample("x", dist.Normal(w, 1.0), obs=x)

    def guide_missing_w(x):
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="missing from the guide.*'w'"):
        psis_diagnostic(
            random.key(0), {}, model, guide_missing_w, 2.0, num_particles=20
        )
    with pytest.raises(ValueError, match="missing from the guide.*'w'"):
        psis_weights(random.key(0), {}, model, guide_missing_w, 2.0, num_particles=20)

    def enum_model():
        numpyro.sample("z", dist.Normal(0.0, 1.0))
        numpyro.sample("c", dist.Bernoulli(0.5), infer={"enumerate": "parallel"})

    def guide_missing_c():
        numpyro.sample("z", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="missing from the guide.*'c'"):
        psis_diagnostic(
            random.key(0), {}, enum_model, guide_missing_c, num_particles=20
        )
    with pytest.raises(ValueError, match="missing from the guide.*'c'"):
        psis_weights(random.key(0), {}, enum_model, guide_missing_c, num_particles=20)


def test_psis_rejects_subsampled_plates():
    """Both psis_diagnostic and psis_weights reject subsampled plates."""
    data = jnp.arange(10.0)

    def model(y):
        loc = numpyro.sample("loc", dist.Normal(0.0, 1.0))
        with numpyro.plate("data", len(y), subsample_size=4) as idx:
            numpyro.sample("obs", dist.Normal(loc, 1.0), obs=y[idx])

    def guide(y):
        numpyro.sample("loc", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="subsampled plates.*'data'"):
        psis_diagnostic(random.key(0), {}, model, guide, data, num_particles=20)
    with pytest.raises(ValueError, match="subsampled plates.*'data'"):
        psis_weights(random.key(0), {}, model, guide, data, num_particles=20)
