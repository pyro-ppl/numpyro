# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

"""
Pareto Smoothed Importance Sampling (PSIS) diagnostics for variational inference.

Implements the k-hat diagnostic from:
    Yao, Y., Vehtari, A., Simpson, D., and Gelman, A. (2018).
    Yes, but Did It Work?: Evaluating Variational Inference.
    International Conference on Machine Learning.

    Vehtari, A., Simpson, D., Gelman, A., Yao, Y., and Gabry, J. (2024).
    Pareto smoothed importance sampling.
    Journal of Machine Learning Research, 25(72):1-58.
"""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Callable
import math
import warnings

import numpy as np

import jax
from jax import device_get, random
import jax.numpy as jnp

from numpyro.handlers import seed, substitute, trace
from numpyro.infer.util import get_importance_trace

__all__ = ["PSISResult", "psis_diagnostic", "psis_weights"]


PSISResult = namedtuple("PSISResult", ["samples", "log_weights", "khat"])
r"""
A :func:`~collections.namedtuple` returned by :func:`psis_weights` with fields:
 - **samples** - dict mapping unobserved model sample site names and model
   deterministic site names to JAX arrays of shape
   ``(num_particles, *site_shape)`` (excluding observed sites and guide-only
   auxiliary sites such as ``_auto_latent``).
 - **log_weights** - 1-D ``float64`` :class:`numpy.ndarray` of shape
   ``(num_particles,)`` containing normalized Pareto-smoothed log importance
   weights (``logsumexp(log_weights) == 0``). A NumPy array is returned so
   ``float64`` precision is preserved even when JAX defaults to ``float32``.
 - **khat** - scalar Pareto :math:`\hat{k}` diagnostic estimated from the upper
   tail of the importance weights.
"""


def _fit_generalized_pareto(x: np.ndarray) -> tuple[float, float]:
    """Estimate parameters of the Generalized Pareto Distribution (GPD).

    Returns empirical Bayes estimates for the shape (k) and scale (sigma)
    parameters of the two-parameter GPD, using the method of Zhang and
    Stephens (2009) with the prior regularization from Vehtari et al. (2024).

    References:
        Zhang, J. and Stephens, M.A. (2009). A new and efficient estimation
        method for the generalized Pareto distribution. Technometrics,
        51(3):316-325.

        Vehtari, A., Simpson, D., Gelman, A., Yao, Y., and Gabry, J. (2024).
        Pareto smoothed importance sampling. Journal of Machine Learning
        Research, 25(72):1-58.

    :param numpy.ndarray x: one-dimensional array of positive exceedances (tail samples).
    :return: tuple of (k, sigma) where k is the shape parameter and sigma
        is the scale parameter.
    """
    if x.ndim != 1 or len(x) <= 1:
        raise ValueError(
            f"Expected 1-D array with at least 2 elements, got shape {x.shape}."
        )

    # Broad errstate is needed because degenerate inputs (e.g. zeros or
    # identical values) cause cascading numerical issues at multiple points:
    #   divide: 1/x[quartile], 1/x[-1], -k/b when tail values are zero
    #   over:   exp(L - L') when profile log-likelihood differences are large
    #   invalid: downstream ops on nan/inf from earlier divide-by-zero
    # The resulting nan/inf propagate correctly through the algorithm,
    # matching the reference implementation behavior.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _fit_generalized_pareto_impl(x)


def _fit_generalized_pareto_impl(x: np.ndarray) -> tuple[float, float]:
    x = np.sort(x)
    n = len(x)
    PRIOR = 3
    m = 30 + int(np.sqrt(n))

    # Candidate shape parameters (Zhang & Stephens grid)
    bs = np.arange(1, m + 1, dtype=float)
    bs -= 0.5
    np.divide(m, bs, out=bs)
    np.sqrt(bs, out=bs)
    np.subtract(1, bs, out=bs)
    bs /= PRIOR * x[int(n / 4 + 0.5) - 1]
    bs += 1 / x[-1]

    # Profile log-likelihood for each candidate
    ks = np.negative(bs)
    temp = ks[:, None] * x
    np.log1p(temp, out=temp)
    np.mean(temp, axis=1, out=ks)

    L = bs / ks
    np.negative(L, out=L)
    np.log(L, out=L)
    L -= ks
    L -= 1
    L *= n

    # Posterior weights (overflow in exp is expected and harmless;
    # overflowed values get negligible weight after normalization)
    temp = L - L[:, None]
    np.exp(temp, out=temp)
    w = np.sum(temp, axis=1)
    np.divide(1, w, out=w)

    # Remove negligible weights
    dii = w >= 10 * np.finfo(float).eps
    if not np.all(dii):
        w = w[dii]
        bs = bs[dii]
    w /= w.sum()

    # Posterior mean for b
    b = np.sum(bs * w)

    # Estimate for k (note: negated relative to Zhang & Stephens)
    temp = (-b) * x
    np.log1p(temp, out=temp)
    k = np.mean(temp)

    # Estimate for sigma
    sigma = -k / b

    # Weakly informative prior for k (Vehtari et al. 2024, Appendix G)
    # Prior: mean=0.5, effective sample size a=10
    a = 10
    k = k * n / (n + a) + a * 0.5 / (n + a)

    return float(k), float(sigma)


def _logsumexp(x: np.ndarray) -> float:
    """Numerically stable logsumexp over a 1-D float64 NumPy array."""
    max_x = float(np.max(x))
    if not np.isfinite(max_x):
        return max_x
    return max_x + float(np.log(np.sum(np.exp(x - max_x))))


def _gpd_icdf(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """Inverse CDF of the two-parameter GPD (location 0) for p in (0, 1)."""
    if abs(k) < np.finfo(float).eps:
        return -sigma * np.log1p(-p)
    with np.errstate(over="ignore"):
        return sigma * np.expm1(-k * np.log1p(-p)) / k


def _maybe_init_guide(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    guide: Callable,
    args: tuple,
    kwargs: dict,
) -> None:
    """Initialize uninitialized AutoGuide prototypes outside jax.vmap."""
    if getattr(guide, "prototype_trace", True) is None:
        _ = trace(substitute(seed(guide, rng_key), param_map)).get_trace(
            *args, **kwargs
        )


def _validate_importance_traces(model_tr: dict, guide_tr: dict) -> None:
    """Validate that model/guide traces are valid for PSIS importance weighting."""
    model_latents = {
        name
        for name, site in model_tr.items()
        if site["type"] == "sample" and not site.get("is_observed", False)
    }
    guide_latents = {
        name
        for name, site in guide_tr.items()
        if site["type"] == "sample"
        and not site.get("is_observed", False)
        and not site.get("infer", {}).get("is_auxiliary", False)
    }
    missing_latents = sorted(model_latents - guide_latents)
    if missing_latents:
        raise ValueError(
            f"Model latent sample sites are missing from the guide: {missing_latents}."
        )

    subsampled_plates = sorted(
        {
            name
            for tr in (model_tr, guide_tr)
            for name, site in tr.items()
            if site["type"] == "plate"
            and site["args"][1] is not None
            and site["args"][1] != site["args"][0]
        }
    )
    if subsampled_plates:
        raise ValueError(
            "PSIS does not support subsampled plates because importance "
            "weights and local latents are not comparable across minibatches. "
            f"Found subsampled plates: {subsampled_plates}."
        )


def _evaluate_particle(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    args: tuple,
    kwargs: dict,
) -> tuple[dict, jax.Array]:
    """Trace one model/guide particle and compute raw log importance weight."""
    # Separate seeds: guide needs its own randomness for sampling latent sites;
    # model gets an independent seed in case it has stochastic structure beyond
    # the latent sites replayed from the guide (e.g. stochastic control flow).
    model_seed, guide_seed = random.split(rng_key)
    model_tr, guide_tr = get_importance_trace(
        seed(model, model_seed),
        seed(guide, guide_seed),
        args,
        kwargs,
        param_map,
    )
    _validate_importance_traces(model_tr, guide_tr)
    model_lps = [
        site["log_prob"].sum() for site in model_tr.values() if site["type"] == "sample"
    ]
    guide_lps = [
        site["log_prob"].sum() for site in guide_tr.values() if site["type"] == "sample"
    ]
    log_model = sum(model_lps[1:], model_lps[0]) if model_lps else jnp.array(0.0)
    log_guide = sum(guide_lps[1:], guide_lps[0]) if guide_lps else jnp.array(0.0)
    return model_tr, log_model - log_guide


def _trace_importance_particles(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    args: tuple,
    kwargs: dict,
    *,
    num_particles: int,
    chunk_size: int | None,
    return_samples: bool,
) -> tuple[dict[str, jax.Array] | None, np.ndarray]:
    """Draw batched importance particles and optionally collect model draws."""
    if num_particles < 2:
        raise ValueError("num_particles must be at least 2.")

    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")

    effective_chunk_size = num_particles if chunk_size is None else chunk_size

    _maybe_init_guide(rng_key, param_map, guide, args, kwargs)

    rng_keys = random.split(rng_key, num_particles)

    if return_samples:

        def compute_with_samples(key):
            model_tr, lw = _evaluate_particle(
                key, param_map, model, guide, args, kwargs
            )
            draws = {
                name: site["value"]
                for name, site in model_tr.items()
                if (
                    site["type"] == "sample"
                    and not site.get("is_observed", False)
                    and not site.get("infer", {}).get("is_auxiliary", False)
                )
                or site["type"] == "deterministic"
            }
            return draws, lw

        samples_batches: list[dict[str, jax.Array]] = []
        lw_batches: list[jax.Array] = []
        for batch_start in range(0, num_particles, effective_chunk_size):
            batch_keys = rng_keys[batch_start : batch_start + effective_chunk_size]
            batch_samples, batch_lw = jax.vmap(compute_with_samples)(batch_keys)
            samples_batches.append(batch_samples)
            lw_batches.append(batch_lw)

        if len(samples_batches) == 1:
            samples = samples_batches[0]
        else:
            site_names = samples_batches[0].keys()
            samples = {
                name: jnp.concatenate([b[name] for b in samples_batches], axis=0)
                for name in site_names
            }
        raw_log_weights = np.concatenate(
            [np.asarray(device_get(lw)) for lw in lw_batches]
        )
        return samples, raw_log_weights

    def compute_lw_only(key):
        _, lw = _evaluate_particle(key, param_map, model, guide, args, kwargs)
        return lw

    lw_batches_only: list[jax.Array] = []
    for batch_start in range(0, num_particles, effective_chunk_size):
        batch_keys = rng_keys[batch_start : batch_start + effective_chunk_size]
        lw_batches_only.append(jax.vmap(compute_lw_only)(batch_keys))

    raw_log_weights = np.concatenate(
        [np.asarray(device_get(lw)) for lw in lw_batches_only]
    )
    return None, raw_log_weights


def _psis_fit(
    log_weights: np.ndarray,
    *,
    smooth: bool,
) -> tuple[np.ndarray | None, float, str]:
    """Fit PSIS GPD tail and optionally return normalized smoothed log weights.

    Returns ``(smoothed_log_weights, khat, status)`` where ``status`` is one of
    ``"ok"``, ``"constant"`` (all log weights equal up to float64 rounding), or
    ``"insufficient_tail"`` (non-finite weights or fewer than 5 tail samples).
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.ndim != 1 or len(lw) < 2:
        raise ValueError(
            f"Expected 1-D array with at least 2 elements, got shape {lw.shape}."
        )

    S = len(lw)
    if np.isnan(lw).any() or np.isposinf(lw).any() or not np.isfinite(lw.max()):
        nan_lw = np.full(S, np.nan, dtype=np.float64) if smooth else None
        return nan_lw, float("inf"), "insufficient_tail"

    lw = lw - lw.max()

    # S matches notation in Vehtari et al. (2024), Algorithm 1
    M = math.ceil(min(0.2 * S, 3 * math.sqrt(S)))
    cutoff_ind = -(M + 1)

    if smooth:
        sort_idx: np.ndarray | None = np.argsort(lw, kind="mergesort")
        lw_sorted = lw[sort_idx]
    else:
        sort_idx = None
        lw_sorted = np.sort(lw)

    # Constant log weights (e.g. exact posterior guide, up to float64 rounding)
    if float(lw_sorted[-1] - lw_sorted[0]) <= 1e-12:
        uniform_lw = np.full(S, -math.log(S), dtype=np.float64) if smooth else None
        return uniform_lw, float("inf"), "constant"

    lw_cutoff = max(np.log(np.finfo(float).tiny), float(lw_sorted[cutoff_ind]))
    tail_mask = lw_sorted > lw_cutoff
    lw_tail = lw_sorted[tail_mask]
    n_tail = len(lw_tail)

    if n_tail < 5:
        lw_norm = (lw - _logsumexp(lw)) if smooth else None
        return lw_norm, float("inf"), "insufficient_tail"

    exp_cutoff = np.exp(lw_cutoff)
    tail = np.exp(lw_tail) - exp_cutoff
    k, sigma = _fit_generalized_pareto(tail)

    if not smooth:
        return None, float(k), "ok"

    lw_out = lw.copy()
    if np.isfinite(k) and np.isfinite(sigma) and sigma > 0:
        p = (np.arange(1, n_tail + 1, dtype=np.float64) - 0.5) / n_tail
        q = _gpd_icdf(p, k, sigma)
        with np.errstate(over="ignore"):
            smoothed_tail = np.log(exp_cutoff + q)
        # Truncate smoothed values at the largest raw shifted log-weight (0.0)
        smoothed_tail = np.minimum(smoothed_tail, 0.0)
        assert sort_idx is not None
        lw_out[sort_idx[tail_mask]] = smoothed_tail

    lw_out = lw_out - _logsumexp(lw_out)
    return lw_out, float(k), "ok"


def _psis_khat(log_weights: np.ndarray) -> float:
    """Compute PSIS k-hat from an array of raw log importance weights."""
    _, khat, status = _psis_fit(log_weights, smooth=False)
    if status != "ok":
        warnings.warn(
            "Not enough tail samples for reliable PSIS diagnostic.",
            stacklevel=3,
        )
    return khat


def psis_diagnostic(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    *args,
    num_particles: int = 1000,
    chunk_size: int | None = None,
    **kwargs,
) -> float:
    r"""Compute the PSIS k-hat diagnostic for a model/guide pair.

    The k-hat statistic measures the reliability of importance sampling
    estimates. It is the shape parameter of a Generalized Pareto Distribution
    (GPD) fitted to the upper tail of the importance weights.

    Interpretation (Vehtari et al. 2024):

    - k < 0.5: finite variance, classical CLT applies
    - 0.5 <= k < 0.7: finite mean, generalized CLT may apply
    - k >= 0.7: unreliable importance sampling estimates

    **Example usage**::

        >>> from jax import random
        >>> from numpyro.infer import SVI, Trace_ELBO, psis_diagnostic
        >>> svi = SVI(model, guide, optimizer, Trace_ELBO())
        >>> svi_result = svi.run(random.key(0), num_steps, *args)
        >>> khat = psis_diagnostic(
        ...     random.key(1), svi_result.params, model, guide, *args
        ... )

    .. note::

        For reliable results, use at least several hundred particles
        (the default of 1000 is usually sufficient). Very few particles
        may not provide enough tail samples for GPD fitting.

    :param jax.random.key rng_key: random number generator key.
    :param dict param_map: dictionary of current parameter values
        (e.g. ``svi_result.params``).
    :param Callable model: NumPyro model.
    :param Callable guide: NumPyro guide.
    :param args: positional arguments to model and guide.
    :param int num_particles: number of importance weight samples to draw.
    :param int chunk_size: maximum particles to evaluate at once (for memory
        control). If None, all particles are evaluated together.
    :param kwargs: keyword arguments to model and guide.
    :return: the estimated k-hat statistic.
    :rtype: float
    """
    _, log_weights = _trace_importance_particles(
        rng_key,
        param_map,
        model,
        guide,
        args,
        kwargs,
        num_particles=num_particles,
        chunk_size=chunk_size,
        return_samples=False,
    )
    return _psis_khat(log_weights)


def psis_weights(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    *args,
    num_particles: int = 1000,
    chunk_size: int | None = None,
    **kwargs,
) -> PSISResult:
    r"""Draw guide samples and compute Pareto-smoothed log importance weights.

    Implements Algorithm 1 of Vehtari et al. (2024) and Section 2 of
    Yao et al. (2018): draws ``num_particles`` latent proposals from ``guide``,
    evaluates the raw log importance weights :math:`\log p(x, z) - \log q(z)`,
    fits a Generalized Pareto Distribution (GPD) to the upper tail, replaces
    tail weights with GPD order-statistic quantiles truncated at the largest
    raw weight, and returns normalized smoothed log weights paired with the
    corresponding model draws.

    Returned ``samples`` include unobserved ``sample`` sites and
    ``deterministic`` sites from the model trace, leaving out observed sites
    and guide-only auxiliary sites (such as ``_auto_latent``). Returned
    ``log_weights`` is a 1-D ``float64`` :class:`numpy.ndarray` rather than a
    JAX array so ``float64`` precision is preserved when JAX defaults to
    ``float32``.

    If :math:`\hat{k}` exceeds the sample-size-dependent threshold
    :math:`\min(1 - 1 / \log_{10}(S), 0.7)` (Vehtari et al. 2024, Section
    3.2.4), a warning is emitted. When all log weights are constant (for
    example, when the guide matches the posterior exactly), uniform normalized
    weights ``-log(num_particles)`` are returned without warning.

    **Example usage**::

        >>> from jax import random
        >>> from numpyro.diagnostics import print_summary
        >>> from numpyro.infer import SVI, Trace_ELBO, psis_weights
        >>> svi = SVI(model, guide, optimizer, Trace_ELBO())
        >>> svi_result = svi.run(random.key(0), num_steps, *args)
        >>> res = psis_weights(
        ...     random.key(1), svi_result.params, model, guide, *args
        ... )
        >>> print_summary(
        ...     res.samples, group_by_chain=False, log_weights=res.log_weights
        ... )

    :param jax.random.key rng_key: random number generator key.
    :param dict param_map: dictionary of current parameter values
        (e.g. ``svi_result.params``).
    :param Callable model: NumPyro model. All unobserved latent sites in
        ``model`` must also appear in ``guide``, and subsampled plates are not
        supported.
    :param Callable guide: NumPyro guide.
    :param args: positional arguments to model and guide.
    :param int num_particles: number of importance-weighted particles to draw.
    :param int chunk_size: maximum particles to evaluate at once (for memory
        control). If None, all particles are evaluated together.
    :param kwargs: keyword arguments to model and guide.
    :return: a :data:`PSISResult` namedtuple ``(samples, log_weights, khat)``.
    :rtype: PSISResult
    """
    samples, raw_log_weights = _trace_importance_particles(
        rng_key,
        param_map,
        model,
        guide,
        args,
        kwargs,
        num_particles=num_particles,
        chunk_size=chunk_size,
        return_samples=True,
    )
    assert samples is not None

    smoothed_log_weights, khat, status = _psis_fit(raw_log_weights, smooth=True)
    assert smoothed_log_weights is not None

    if status == "insufficient_tail":
        warnings.warn(
            "Not enough tail samples for reliable PSIS weights.",
            UserWarning,
            stacklevel=2,
        )
    elif status == "ok":
        khat_threshold = min(1.0 - 1.0 / math.log10(num_particles), 0.7)
        if not np.isfinite(khat) or khat >= khat_threshold:
            warnings.warn(
                f"Pareto k-hat ({khat:.2f}) exceeds threshold "
                f"({khat_threshold:.2f}); PSIS importance weights may be "
                "unreliable.",
                UserWarning,
                stacklevel=2,
            )

    return PSISResult(
        samples=samples,
        log_weights=smoothed_log_weights,
        khat=khat,
    )
