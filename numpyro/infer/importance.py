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
from numpyro.infer.gibbs import subsample_plate_sizes
from numpyro.infer.util import get_importance_trace

__all__ = ["PSISResult", "psis_diagnostic", "psis_weights"]


PSISResult = namedtuple("PSISResult", ["samples", "log_weights", "khat"])
r"""
A :func:`~collections.namedtuple` consisting of the following fields:
 - **samples** - dict of unobserved ``sample`` and ``deterministic`` model sites,
   each with shape ``(num_particles, *site_shape)``.
 - **log_weights** - 1-D ``float64`` :class:`numpy.ndarray` of normalized
   Pareto-smoothed log weights (keeps ``float64`` precision when JAX defaults to
   ``float32``).
 - **khat** - Pareto :math:`\hat{k}` tail diagnostic; ``inf`` when weights are
   constant, non-finite, or have too few tail samples to fit.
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


def _gpd_icdf(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """Inverse CDF of the two-parameter GPD (location 0) for p in (0, 1)."""
    if abs(k) < np.finfo(float).eps:
        return -sigma * np.log1p(-p)
    with np.errstate(over="ignore"):
        return sigma * np.expm1(-k * np.log1p(-p)) / k


def _is_constant_weights(log_weights: np.ndarray) -> bool:
    """Whether all log weights are equal within input floating-point rounding."""
    arr = np.asarray(log_weights)
    eps = (
        float(np.finfo(arr.dtype).eps) if np.issubdtype(arr.dtype, np.floating) else 0.0
    )
    lw = np.asarray(arr, dtype=np.float64)
    lw_min, lw_max = float(lw.min()), float(lw.max())
    if not (math.isfinite(lw_min) and math.isfinite(lw_max)):
        return False
    tol = min(100.0 * eps * max(1.0, abs(lw_min), abs(lw_max)), 1e-3)
    return lw_max - lw_min <= tol


def _evaluate_particle(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    args: tuple,
    kwargs: dict,
) -> tuple[dict[str, jax.Array], jax.Array]:
    """Draw one particle: model draws and raw log weight log p(x,z) - log q(z)."""
    # Separate seeds: guide needs its own randomness for sampling latent sites;
    # model gets an independent seed in case it has stochastic structure beyond
    # the latent sites replayed from the guide (e.g. stochastic control flow).
    model_seed, guide_seed = random.split(rng_key)
    model_tr, guide_tr = get_importance_trace(
        seed(model, model_seed), seed(guide, guide_seed), args, kwargs, param_map
    )
    # replay draws missing sites from the prior, leaving their log_prob uncanceled in the weight
    missing = [
        name
        for name, site in model_tr.items()
        if site["type"] == "sample" and not site["is_observed"] and name not in guide_tr
    ]
    if missing:
        raise ValueError(
            f"Model latent sample sites are missing from the guide: {missing}."
        )
    subsampled = sorted(
        subsample_plate_sizes(model_tr) | subsample_plate_sizes(guide_tr)
    )
    if subsampled:
        raise ValueError(
            "PSIS does not support subsampled plates because importance "
            "weights and local latents are not comparable across minibatches. "
            f"Found subsampled plates: {subsampled}."
        )
    log_model, log_guide = (
        sum(site["log_prob"].sum() for site in tr.values() if site["type"] == "sample")
        for tr in (model_tr, guide_tr)
    )
    draws = {
        name: site["value"]
        for name, site in model_tr.items()
        if site["type"] == "deterministic"
        or (site["type"] == "sample" and not site["is_observed"])
    }
    return draws, log_model - log_guide


def _importance_particles(
    rng_key: jax.Array,
    param_map: dict[str, jax.Array],
    model: Callable,
    guide: Callable,
    args: tuple,
    kwargs: dict,
    num_particles: int,
    chunk_size: int | None,
) -> tuple[dict[str, jax.Array], np.ndarray]:
    """Draw model samples and raw log importance weights for all particles."""
    if num_particles < 2:
        raise ValueError("num_particles must be at least 2.")
    if chunk_size is None:
        chunk_size = num_particles

    # Initialize a fresh AutoGuide here so vmap tracers do not leak into its state.
    if getattr(guide, "prototype_trace", True) is None:
        trace(substitute(seed(guide, rng_key), param_map)).get_trace(*args, **kwargs)

    rng_keys = random.split(rng_key, num_particles)

    def compute_fn(key):
        return _evaluate_particle(key, param_map, model, guide, args, kwargs)

    batches = [
        jax.vmap(compute_fn)(rng_keys[start : start + chunk_size])
        for start in range(0, num_particles, chunk_size)
    ]
    samples, log_weights = (
        batches[0]
        if len(batches) == 1
        else jax.tree.map(lambda *xs: jnp.concatenate(xs), *batches)
    )
    return samples, np.asarray(device_get(log_weights))


def _psis_fit(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Pareto-smooth raw log weights (Vehtari et al. 2024, Algorithm 1).

    Returns the normalized smoothed log weights and k-hat. k-hat is ``inf`` when
    there is no tail to fit: non-finite weights, constant weights, or fewer than
    5 tail samples.
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    if not np.isfinite(lw.max()):
        return np.full_like(lw, np.nan), float("inf")
    if _is_constant_weights(log_weights):
        return np.full_like(lw, -math.log(len(lw))), float("inf")
    lw = lw - lw.max()
    order = np.argsort(lw)

    # S matches notation in Vehtari et al. (2024), Algorithm 1
    S = len(lw)
    M = math.ceil(min(0.2 * S, 3 * math.sqrt(S)))
    lw_cutoff = max(np.log(np.finfo(float).tiny), lw[order[-(M + 1)]])
    tail = order[lw[order] > lw_cutoff]

    khat = float("inf")
    if len(tail) >= 5:
        k_fit, sigma = _fit_generalized_pareto(np.expm1(lw[tail] - lw_cutoff))
        if np.isfinite(k_fit) and 0 < sigma < np.inf:
            khat = k_fit
            p = (np.arange(len(tail)) + 0.5) / len(tail)
            smoothed = lw_cutoff + np.log1p(_gpd_icdf(p, khat, sigma))
            # Truncate at the largest raw weight (0 after the shift)
            lw[tail] = np.minimum(smoothed, 0.0)
    return lw - np.logaddexp.reduce(lw), khat


def _psis_khat(log_weights: np.ndarray) -> float:
    """Compute PSIS k-hat from an array of raw log importance weights."""
    khat = _psis_fit(log_weights)[1]
    if khat == float("inf"):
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
    :raises ValueError: if ``num_particles < 2``, if unobserved model sample
        sites are missing from ``guide``, or if subsampled plates are present.
    """
    _, log_weights = _importance_particles(
        rng_key, param_map, model, guide, args, kwargs, num_particles, chunk_size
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
    evaluates raw log importance weights :math:`\log p(x, z) - \log q(z)`,
    fits a Generalized Pareto Distribution (GPD) to the upper tail, replaces
    tail weights with GPD order-statistic quantiles truncated at the largest
    raw weight, and returns normalized smoothed log weights paired with the
    corresponding model draws.

    If :math:`\hat{k}` exceeds the sample-size-dependent threshold
    :math:`\min(1 - 1 / \log_{10}(S), 0.7)` (where :math:`S` is
    ``num_particles``; Vehtari et al. 2024, Section 3.2.4), a warning is
    emitted. When all log weights are constant (for example, when the guide
    matches the posterior exactly), uniform normalized weights
    ``-log(num_particles)`` are returned without warning.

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
    :param Callable model: NumPyro model.
    :param Callable guide: NumPyro guide.
    :param args: positional arguments to model and guide.
    :param int num_particles: number of importance-weighted particles to draw.
    :param int chunk_size: maximum particles to evaluate at once (for memory
        control). If None, all particles are evaluated together.
    :param kwargs: keyword arguments to model and guide.
    :return: a :data:`PSISResult` namedtuple.
    :rtype: PSISResult
    :raises ValueError: if ``num_particles < 2``, if unobserved model sample
        sites are missing from ``guide``, or if subsampled plates are present.
    """
    samples, raw_log_weights = _importance_particles(
        rng_key, param_map, model, guide, args, kwargs, num_particles, chunk_size
    )
    log_weights, khat = _psis_fit(raw_log_weights)
    if khat == float("inf"):
        # Constant weights (e.g. an exact guide) have no tail and need no warning.
        if not _is_constant_weights(raw_log_weights):
            warnings.warn(
                "Not enough tail samples for reliable PSIS weights.", stacklevel=2
            )
    else:
        khat_threshold = min(1.0 - 1.0 / math.log10(num_particles), 0.7)
        if not khat < khat_threshold:
            warnings.warn(
                f"Pareto k-hat ({khat:.2f}) exceeds threshold ({khat_threshold:.2f}); "
                "PSIS importance weights may be unreliable.",
                stacklevel=2,
            )
    return PSISResult(samples, log_weights, khat)
