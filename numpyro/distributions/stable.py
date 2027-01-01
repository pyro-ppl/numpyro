# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from functools import cache
from typing import Callable, Optional

import numpy as np

import jax
from jax import Array, lax
import jax.numpy as jnp
import jax.random as random
from jax.scipy.special import gammaln, logsumexp
from jax.typing import ArrayLike

from numpyro.distributions import constraints
from numpyro.distributions.distribution import Distribution
from numpyro.distributions.util import promote_shapes, validate_sample
from numpyro.util import is_prng_key

_HALF_PI = np.pi / 2
# Half-widths of the bands around stability=1 where the closed-form expressions
# are numerically unstable and we interpolate between the two band edges instead.
_SAMPLE_HOLE_RADIUS = 0.01
_LOG_PROB_HOLE_RADIUS = 0.05
# Half-width of the band around the S coords origin, Z = 0, where the
# quadrature is unreliable, as in Pyro. The band shrinks quadratically once
# stability is further than _ZERO_TOL_RADIUS from 1.
_ZERO_TOL_ALPHA = 0.01
_ZERO_TOL_DENSITY = 0.1
_ZERO_TOL_RADIUS = 0.1
# Gauss-Legendre points on each side of the integrand peak.
_NUM_QUADRATURE_POINTS = 251
_NUM_BISECTIONS = 40
_PEAK_MARGIN = 1e-3
# The tail series replaces the quadrature beyond |Z| = _TAIL_THRESHOLD wherever
# its last term is below _TAIL_RTOL of its sum.
_NUM_TAIL_TERMS = 10
_TAIL_THRESHOLD = 10.0
_TAIL_RTOL = 1e-3


def _sin_cos_half_pi(alpha: ArrayLike) -> tuple[Array, Array]:
    # sin and cos of pi * alpha / 2, reflected about alpha = 1 so that they stay
    # accurate as alpha -> 2; in float32, sin(pi) is not 0.
    reflect = jnp.asarray(alpha) > 1
    angle = _HALF_PI * jnp.where(reflect, 2 - alpha, alpha)
    return jnp.sin(angle), jnp.where(reflect, -1.0, 1.0) * jnp.cos(angle)


def _tan_half_pi(alpha: ArrayLike) -> Array:
    sin, cos = _sin_cos_half_pi(alpha)
    return sin / cos


def _unsafe_standard_stable(alpha: Array, beta: ArrayLike, V: Array, W: Array) -> Array:
    # Chambers-Mallows-Stuck sampler as corrected by Weron and simplified by
    # Nolan, returning a standard S0 variate. This fails for alpha close to 1.
    eps = jnp.finfo(jnp.result_type(V)).eps
    # make V belong to the open interval (-pi/2, pi/2)
    V = jnp.clip(V, 2 * eps - _HALF_PI, _HALF_PI - 2 * eps)
    ha = _HALF_PI * alpha
    b = beta * _tan_half_pi(alpha)
    # +/- `ha` keeps the precision of alpha * (V + pi/2) when V ~ -pi/2
    v = jnp.arctan(b) - ha + alpha * (V + _HALF_PI)
    inv_alpha = 1 / alpha
    Z = (
        jnp.sin(v)
        / (lax.rsqrt(1 + b * b) * jnp.cos(V)) ** inv_alpha
        * (jnp.maximum(jnp.cos(v - V), eps) / W) ** (inv_alpha - 1)
    )
    Z = jnp.where(jnp.isnan(Z), 0.0, Z)  # drop occasional NaNs
    return Z - b


def _standard_stable(
    alpha: ArrayLike, beta: ArrayLike, V: Array, W: Array, coords: str = "S0"
) -> Array:
    """
    Differentiably transform ``V ~ Uniform(-pi/2, pi/2)`` and ``W ~ Exponential(1)``
    into a standard ``Stable(alpha, beta)`` variate.
    """
    alpha = jnp.asarray(alpha)
    z = _interpolate_hole(
        lambda a: _unsafe_standard_stable(a, beta, V, W), alpha, _SAMPLE_HOLE_RADIUS
    )
    if coords == "S":
        z = z + jnp.where(alpha == 1, 0.0, beta * _tan_half_pi(alpha))
    return z


def _interpolate_hole(
    fn: Callable[[Array], Array], alpha: ArrayLike, radius: float
) -> Array:
    # Evaluate fn(alpha), except within `radius` of the hole at alpha=1, where
    # fn is unstable and we interpolate linearly between fn(1 - radius) and
    # fn(1 + radius). The weight is differentiable in alpha so that gradients
    # match the returned values.
    alpha = jnp.asarray(alpha)
    near = jnp.abs(alpha - 1) <= radius
    lo = jnp.where(near, 1 - radius, alpha)
    f_lo = fn(lo)
    f_hi = fn(jnp.where(near, 1 + radius, alpha))
    weight = (alpha - lo) / (2 * radius)
    return jnp.where(near, f_lo + weight * (f_hi - f_lo), f_lo)


def _positive_stable(alpha: ArrayLike, V: Array, W: Array) -> Array:
    # Kanter's representation of a positive stable variate P with Laplace
    # transform E[exp(-s * P)] = exp(-s**alpha), for 0 < alpha <= 1. Unlike the
    # Chambers-Mallows-Stuck form, it involves no tan(pi * alpha / 2), which
    # loses its sign in float32 as alpha -> 1.
    alpha = jnp.asarray(alpha)
    eps = jnp.finfo(jnp.result_type(V)).eps
    U = jnp.clip(V + _HALF_PI, 2 * eps, np.pi - 2 * eps)
    one = alpha == 1
    a = jnp.where(one, 0.5, alpha)
    log_p = (
        jnp.log(jnp.sin(a * U))
        - jnp.log(jnp.sin(U)) / a
        + (1 - a) / a * (jnp.log(jnp.sin((1 - a) * U)) - jnp.log(W))
    )
    return jnp.where(one, 1.0, jnp.exp(log_p))


@cache
def _gauss_legendre(num_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Nodes on (0, 1), their complements 1 - t (exact, so that distances to
    # either end stay accurate), and log weights for an interval of width 2.
    nodes, weights = np.polynomial.legendre.leggauss(num_points)
    return 0.5 + 0.5 * nodes, 0.5 - 0.5 * nodes, np.log(weights)


def _log_W(
    d_lo: Array, d_hi: Array, alpha: Array, Z: Array, domain: tuple[Array, ...]
) -> Array:
    # log W of the Chambers-Mallows-Stuck exponential variable W that maps the
    # uniform variable V to Z > 0 (S coords). V enters through its distances
    # to the ends of the integration domain [-atan_b / alpha, pi/2], of length
    # L, so V = pi/2 - d_hi and v = alpha * d_lo. Each sine below is evaluated
    # at whichever of x and pi - x is smaller, which keeps it accurate next to
    # both ends. This fails for alpha close to 1 or Z close to 0.
    atan_b, _, pi_minus_L, pi_minus_alpha_L = domain
    tiny = jnp.finfo(jnp.result_type(d_lo)).tiny
    k = 1 / (alpha - 1)

    def log_sin(x: Array, pi_minus_x: Array) -> Array:
        # The sines are positive inside the domain; the floor only catches rounding.
        sin = jnp.sin(jnp.where(x <= _HALF_PI, x, pi_minus_x))
        return jnp.log(jnp.maximum(sin, tiny))

    log_cos_V = log_sin(d_hi, pi_minus_L + d_lo)
    log_sin_v = log_sin(alpha * d_lo, pi_minus_alpha_L + alpha * d_hi)
    # cos(v - V) = sin(alpha * d_lo + d_hi), with pi minus its argument written
    # relative to the closer end.
    log_cos_v_V = log_sin(
        alpha * d_lo + d_hi,
        jnp.where(
            d_lo < d_hi,
            pi_minus_L + (1 - alpha) * d_lo,
            pi_minus_alpha_L + (alpha - 1) * d_hi,
        ),
    )
    return (
        jnp.log(jnp.cos(atan_b)) * k
        + (jnp.log(Z) + log_cos_V - log_sin_v) * alpha * k
        + log_cos_v_V
        - log_cos_V
    )


# Recomputing the integrand in the backward pass halves the memory of gradients.
@jax.checkpoint
def _log_prob_given_uniform(
    d_lo: Array, d_hi: Array, alpha: Array, Z: Array, domain: tuple[Array, ...]
) -> Array:
    # Log density of Z > 0 (S coords) given the uniform variable, see _log_W.
    finfo = jnp.finfo(jnp.result_type(d_lo))
    # Bounds in natural log keep exp(log_W) and its gradient finite. They only
    # matter where the density is below exp(-sqrt(finfo.max)).
    log_W = jnp.clip(
        _log_W(d_lo, d_hi, alpha, Z, domain),
        np.log(finfo.tiny),
        0.5 * np.log(finfo.max),
    )
    return -jnp.exp(log_W) + log_W + jnp.log(jnp.abs(alpha / (alpha - 1))) - jnp.log(Z)


def _log_W_at(s: Array, alpha: Array, Z: Array, domain: tuple[Array, ...]) -> Array:
    # log W at the fraction s of the way along the integration domain.
    length = domain[1]
    return _log_W(length * s, length * (1 - s), alpha, Z, domain)


# The functions given to lax.fori_loop and lax.cond live at module level: a
# closure is a new function on every call, so each eager log_prob call would
# recompile it.
def _bisect(_: int, state: tuple) -> tuple:
    lo, hi, (alpha, Z, domain) = state
    mid = 0.5 * (lo + hi)
    left = (_log_W_at(mid, alpha, Z, domain) > 0) == (alpha < 1)
    return jnp.where(left, lo, mid), jnp.where(left, mid, hi), (alpha, Z, domain)


def _split_fractions(
    alpha: Array, Z: Array, domain: tuple[Array, ...]
) -> tuple[Array, Array]:
    # Fractions s and r = 1 - s of the domain to the left and right of the
    # integrand peak. The integrand W * exp(-W) peaks where W = 1, and W is
    # monotone in V (Nolan 1997): increasing for alpha < 1, decreasing for
    # alpha > 1, so we bisect for it.
    args = (alpha, Z, domain)
    zero = jnp.zeros_like(domain[1])
    state = (zero, zero + 1, jax.tree.map(lax.stop_gradient, args))
    lo, hi, _ = lax.fori_loop(0, _NUM_BISECTIONS, _bisect, state)
    # Keep both sides wide enough for their nodes to resolve the peak.
    s = jnp.clip(0.5 * (lo + hi), _PEAK_MARGIN, 1 - _PEAK_MARGIN)

    # The quadrature error depends on s, so for gradients to match values s
    # must follow the peak: by the implicit function theorem on log W(s) = 0,
    # ds = -d(log W) / (d log W / ds).
    g, g_s = jax.jvp(lambda s: _log_W_at(s, *args), (s,), (jnp.ones_like(s),))
    g_s = lax.stop_gradient(g_s)
    free = (s > _PEAK_MARGIN) & (s < 1 - _PEAK_MARGIN) & (g_s != 0) & jnp.isfinite(g_s)
    s = s - jnp.where(free, (g - lax.stop_gradient(g)) / jnp.where(free, g_s, 1), 0)
    return s, 1 - s


def _integration_domain(alpha: Array, beta: Array) -> tuple[Array, ...]:
    # Nolan's integral runs over V in [-atan_b / alpha, pi/2], where
    # atan_b = arctan(beta * tan(pi * alpha / 2)). Returns atan_b, the length L
    # of the domain, pi - L and pi - alpha * L, in atan2 forms that stay
    # accurate when any of them is small.
    sin_ha, cos_ha = _sin_cos_half_pi(alpha)
    b = beta * sin_ha / cos_ha
    length = jnp.arctan2(sin_ha * (1 + beta), cos_ha - b * sin_ha) / alpha
    pi_minus_L = jnp.arctan2(sin_ha * (1 - beta), cos_ha + b * sin_ha) / alpha
    pi_minus_alpha_L = jnp.arctan2(sin_ha * (1 + beta), b * sin_ha - cos_ha)
    return jnp.arctan(b), length, pi_minus_L, pi_minus_alpha_L


def _log_quadrature(alpha: Array, beta: Array, Z: Array) -> Array:
    # Nolan's integral representation of the log density of Z > 0 (S coords),
    # by Gauss-Legendre rules on either side of the integrand peak.
    domain = _integration_domain(alpha, beta)
    length = domain[1]
    s, r = _split_fractions(alpha, Z, domain)
    nodes, complements, log_weights = _gauss_legendre(_NUM_QUADRATURE_POINTS)
    dtype = jnp.result_type(length)
    shape = (-1,) + (1,) * jnp.ndim(length)
    t, t_c, log_weights = (
        jnp.asarray(c, dtype=dtype).reshape(shape)
        for c in (nodes, complements, log_weights)
    )

    def side(d_lo: Array, d_hi: Array, width: Array) -> Array:
        log_f = _log_prob_given_uniform(d_lo, d_hi, alpha, Z, domain)
        return logsumexp(log_f + log_weights, axis=0) + jnp.log(width / 2)

    left = side(length * s * t, length * (r + s * t_c), length * s)
    right = side(length * (s + r * t_c), length * r * t, length * r)
    return jnp.logaddexp(left, right) - np.log(np.pi)


def _tail_log_prob(alpha: Array, beta: Array, Z: Array) -> tuple[Array, Array]:
    # Bergstrom series for the density of Z > 0 (S coords): convergent for
    # alpha < 1 and asymptotic for alpha > 1. Returns the log density and a
    # mask of where the truncated series is positive and converged.
    sin_ha, cos_ha = _sin_cos_half_pi(alpha)
    b = beta * sin_ha / cos_ha
    # phi = pi * alpha / 2 + arctan(b) = atan2(y, x) with y >= 0. For x < 0 we
    # use sin(k * phi) = (-1)**(k + 1) * sin(k * (pi - phi)) so that sin(k * phi)
    # stays accurate as phi -> 0 or pi, i.e. as beta -> -1.
    y = sin_ha * (1 + beta)
    x = cos_ha - b * sin_ha
    psi = jnp.arctan2(y, jnp.abs(x))
    k = jnp.arange(1, _NUM_TAIL_TERMS + 1, dtype=jnp.result_type(Z))
    k = k.reshape((-1,) + (1,) * jnp.ndim(Z))
    log_magnitude = (
        gammaln(k * alpha + 1)
        - gammaln(k + 1)
        + 0.5 * k * jnp.log1p(b * b)
        - (k - 1) * alpha * jnp.log(Z)
    )
    sign = jnp.where((k % 2 == 1) | (x < 0), 1.0, -1.0)
    terms = sign * jnp.exp(log_magnitude) * jnp.sin(k * psi)
    total = jnp.sum(terms, axis=0)
    converged = (total > 0) & (jnp.abs(terms[-1]) <= _TAIL_RTOL * total)
    log_prob = (
        jnp.log(jnp.where(converged, total, 1.0))
        - (alpha + 1) * jnp.log(Z)
        - np.log(np.pi)
    )
    return log_prob, converged


def _unsafe_log_prob(alpha: Array, beta: Array, Z: Array) -> Array:
    # Log density of a standard stable variate at Z in S coords. This fails
    # for alpha close to 1 or Z close to 0.
    flip = Z < 0
    beta = jnp.where(flip, -beta, beta)
    Z = jnp.abs(Z)
    # For alpha < 1 and beta = -1 the density vanishes on Z > 0.
    outside = (alpha < 1) & (beta == -1)
    beta = jnp.where(outside, 0.0, beta)

    # The quadrature cannot resolve the integrand far in the tails, where the
    # series is accurate instead.
    tail_log_prob, converged = _tail_log_prob(
        alpha, beta, jnp.maximum(Z, _TAIL_THRESHOLD)
    )
    use_tail = (Z > _TAIL_THRESHOLD) & converged & (alpha < 2)
    Z = jnp.where(use_tail, _TAIL_THRESHOLD, Z)

    log_prob = jnp.where(use_tail, tail_log_prob, _log_quadrature(alpha, beta, Z))
    return jnp.where(outside, -jnp.inf, log_prob)


def _log_prob_at_zero(alpha: Array, beta: Array) -> Array:
    # Closed-form log density at Z = 0 in S coords (Nolan 1997, Theorem 1). It
    # is zero at the support boundary, for alpha < 1 and |beta| = 1.
    boundary = (alpha < 1) & (jnp.abs(beta) == 1)
    atan_b, length, pi_minus_L, _ = _integration_domain(alpha, beta)
    # cos(atan_b / alpha) = sin(L), at whichever of L and pi - L is smaller.
    cos_xi = jnp.sin(jnp.where(length <= _HALF_PI, length, pi_minus_L))
    cos_xi = jnp.where(boundary, 1.0, cos_xi)
    log_prob = (
        gammaln(1 + 1 / alpha)
        + jnp.log(cos_xi)
        + jnp.log(jnp.cos(atan_b)) / alpha
        - np.log(np.pi)
    )
    return jnp.where(boundary, -jnp.inf, log_prob)


def _unsafe_alpha_log_prob(alpha: Array, beta: Array, x: Array) -> Array:
    # Log density of a standard S0 variate at x. This fails for alpha close to 1.
    Z = x + beta * _tan_half_pi(alpha)
    tol = jnp.minimum(
        _ZERO_TOL_ALPHA * alpha / jnp.abs(1 - alpha),
        _ZERO_TOL_DENSITY * np.pi * jnp.exp(-gammaln(1 + 1 / alpha)),
    )
    # Away from alpha=1 the quadrature stays accurate much closer to Z=0.
    tol = tol * jnp.minimum(1.0, (_ZERO_TOL_RADIUS / jnp.abs(1 - alpha)) ** 2)
    near = jnp.abs(Z) < tol
    # Near Z=0, interpolate in probability space between the exact density at 0
    # and the quadrature at the edge of the band, on the side of Z. Inputs are
    # masked outside the band so that its gradients stay finite.
    log_prob = _unsafe_log_prob(
        alpha, beta, jnp.where(near, jnp.where(Z < 0, -tol, tol), Z)
    )
    edge = jnp.where(near, log_prob, 0.0)
    zero = jnp.where(near, _log_prob_at_zero(alpha, beta), 0.0)
    weight = jnp.where(near, jnp.abs(Z) / tol, 0.5)
    m = jnp.maximum(edge, zero)
    outside = m == -jnp.inf  # beyond the support boundary
    m, edge, zero = (jnp.where(outside, 0.0, t) for t in (m, edge, zero))
    interpolated = m + jnp.log(
        (1 - weight) * jnp.exp(zero - m) + weight * jnp.exp(edge - m)
    )
    interpolated = jnp.where(outside, -jnp.inf, interpolated)
    return jnp.where(near, interpolated, log_prob)


def _interpolate_near_one(
    log_prob_hi: Array, near: Array, alpha: Array, beta: Array, x: Array
) -> Array:
    # Interpolate between the band edges in probability space. Module-level for
    # the same reason as _bisect.
    log_prob_lo = _unsafe_alpha_log_prob(
        jnp.where(near, 1 - _LOG_PROB_HOLE_RADIUS, alpha), beta, x
    )
    weight = jnp.where(near, (alpha - 1) / (2 * _LOG_PROB_HOLE_RADIUS) + 0.5, 0.5)
    interpolated = jnp.logaddexp(
        log_prob_hi + jnp.log(weight), log_prob_lo + jnp.log1p(-weight)
    )
    return jnp.where(near, interpolated, log_prob_hi)


def _keep_upper_edge(log_prob_hi: Array, *_: Array) -> Array:
    return log_prob_hi


def _stable_log_prob(
    alpha: ArrayLike, beta: ArrayLike, x: ArrayLike, coords: str
) -> Array:
    # Log density of a standard Stable(alpha, beta) variate at x.
    alpha, beta, x = jnp.broadcast_arrays(alpha, beta, x)
    if coords == "S":
        x = jnp.where(alpha == 1, x, x - beta * _tan_half_pi(alpha))

    # Near alpha=1, the unsafe density is evaluated at the upper band edge.
    near = jnp.abs(alpha - 1) < _LOG_PROB_HOLE_RADIUS
    log_prob_hi = _unsafe_alpha_log_prob(
        jnp.where(near, 1 + _LOG_PROB_HOLE_RADIUS, alpha), beta, x
    )
    # Only pay for the second quadrature when some alpha is inside the band.
    operands = (log_prob_hi, near, alpha, beta, x)
    return lax.cond(jnp.any(near), _interpolate_near_one, _keep_upper_edge, *operands)


class Stable(Distribution):
    r"""Lévy :math:`\alpha`-stable distribution [1].

    The density has no closed form in general, so the distribution is defined
    by its characteristic function. In Nolan's :math:`S^0` parametrization [2]
    (``coords="S0"``, the default) with stability :math:`\alpha`, skew
    :math:`\beta`, scale :math:`\sigma` and location :math:`\mu_0`,

    .. math::
        \log \mathbb{E}\left[e^{itX}\right] = \begin{cases}
            -\sigma^\alpha |t|^\alpha \left[1 + i\beta\,\operatorname{sign}(t)
            \tan\frac{\pi\alpha}{2}\left((\sigma|t|)^{1-\alpha} - 1\right)\right]
            + i\mu_0 t, & \alpha \neq 1, \\
            -\sigma |t| \left[1 + i\beta\,\frac{2}{\pi}\operatorname{sign}(t)
            \log(\sigma|t|)\right] + i\mu_0 t, & \alpha = 1.
        \end{cases}

    The support is :math:`\mathbb{R}`, except for :math:`\alpha < 1` and
    :math:`\beta = \pm 1`, where it is a half line. The :math:`S^0`
    parametrization is continuous in all parameters, which inference needs.
    ``coords="S"`` instead uses the classical location
    :math:`\mu = \mu_0 - \beta\sigma\tan(\pi\alpha/2)` (SciPy's ``"S1"``), which
    is discontinuous at :math:`\alpha = 1`.

    The mean exists only for :math:`\alpha > 1` and equals
    :math:`\mu_0 - \beta\sigma\tan(\pi\alpha/2)` (:math:`\mu` in ``"S"``
    coords). The variance is :math:`2\sigma^2` for :math:`\alpha = 2` and
    infinite otherwise. For :math:`\alpha < 2` the density has power-law tails,
    :math:`f(x) \sim \alpha\Gamma(\alpha)\sin(\pi\alpha/2)(1 + \beta)\,\sigma^\alpha
    x^{-1-\alpha} / \pi` as :math:`x \to \infty`. Special cases are
    :math:`\mathrm{Stable}(2, \beta, \sigma, \mu_0) = \mathcal{N}(\mu_0, \sqrt{2}\sigma)`
    and :math:`\mathrm{Stable}(1, 0, \sigma, \mu_0) = \mathrm{Cauchy}(\mu_0, \sigma)`.

    :param stability: Stability :math:`\alpha \in (0, 2]`.
    :param skew: Skewness :math:`\beta \in [-1, 1]`.
    :param scale: Scale :math:`\sigma > 0`. Defaults to 1.
    :param loc: Location :math:`\mu_0` in ``"S0"`` coords, or :math:`\mu` in
        ``"S"`` coords. Defaults to 0.
    :param str coords: ``"S0"`` (default) or ``"S"``.

    .. note::
        ``sample`` uses the reparametrized Chambers-Mallows-Stuck method [3, 4].
        ``log_prob`` integrates Nolan's integral representation [2] with
        Gauss-Legendre rules split at the peak of the integrand, and switches
        to the Bergström series in the tails. It evaluates about 500
        intermediate values per element of ``value`` (about 1000 when a
        stability is within 0.05 of 1), so it is much slower than closed-form
        densities, and its gradients take about 40 KB of memory per element in
        float32.

        The log-density error is below about 1e-4 for
        :math:`|\alpha - 1| \geq 0.2` and :math:`\alpha \geq 0.5` (about 5e-4
        for smaller :math:`\alpha`) and below about 2e-3 for
        :math:`0.1 \leq |\alpha - 1| < 0.2`. Within 0.1 of :math:`\alpha = 1` it
        is below about 0.04 for :math:`|\beta| \leq 0.9`, about 0.5 for
        :math:`|\beta|` close to 1, and a few nats in the short tail of
        :math:`|\beta| = 1` where the density is below :math:`e^{-5}`. Within
        0.05 of :math:`\alpha = 1`, ``log_prob`` interpolates between
        :math:`\alpha = 0.95` and :math:`\alpha = 1.05`, and for
        :math:`0.9 \lesssim \alpha < 0.95` it ripples by about 0.01 near
        :math:`x = \mu_0 - \beta\sigma\tan(\pi\alpha/2)`, so gradients with
        respect to :math:`\alpha` are less reliable there.

        For latent variables, or for faster inference, reparameterize the site
        with
        :class:`~numpyro.infer.reparam.LatentStableReparam`,
        :class:`~numpyro.infer.reparam.SymmetricStableReparam` or
        :class:`~numpyro.infer.reparam.StableReparam`.

    **References**

    [1] S. Borak, W. Härdle, R. Weron (2005). *Stable distributions*.
    https://edoc.hu-berlin.de/bitstream/handle/18452/4526/8.pdf

    [2] J. P. Nolan (1997). *Numerical calculation of stable densities and
    distribution functions*. Communications in Statistics. Stochastic Models
    13(4), 759-774.

    [3] R. Weron (1996). *On the Chambers-Mallows-Stuck method for simulating
    skewed stable random variables*. Statistics & Probability Letters 28(2),
    165-171.

    [4] J. P. Nolan (2020). *Univariate Stable Distributions: Models for Heavy
    Tailed Data*. Springer.
    """

    arg_constraints = {
        "stability": constraints.interval(0.0, 2.0),
        "skew": constraints.interval(-1.0, 1.0),
        "scale": constraints.positive,
        "loc": constraints.real,
    }
    support = constraints.real
    reparametrized_params = ["stability", "skew", "scale", "loc"]
    pytree_aux_fields = ("coords",)

    def __init__(
        self,
        stability: ArrayLike,
        skew: ArrayLike,
        scale: ArrayLike = 1.0,
        loc: ArrayLike = 0.0,
        coords: str = "S0",
        *,
        validate_args: Optional[bool] = None,
    ) -> None:
        if coords not in ("S", "S0"):
            raise ValueError(f"coords must be 'S' or 'S0', but got {coords!r}.")
        self.coords = coords
        self.stability, self.skew, self.scale, self.loc = promote_shapes(
            stability, skew, scale, loc
        )
        batch_shape = lax.broadcast_shapes(
            jnp.shape(stability), jnp.shape(skew), jnp.shape(scale), jnp.shape(loc)
        )
        super(Stable, self).__init__(batch_shape, validate_args=validate_args)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        assert is_prng_key(key)
        assert key is not None
        key_uniform, key_exponential = random.split(key)
        shape = sample_shape + self.batch_shape
        aux_uniform = random.uniform(
            key_uniform, shape, minval=-_HALF_PI, maxval=_HALF_PI
        )
        aux_exponential = random.exponential(key_exponential, shape)
        x = _standard_stable(
            self.stability, self.skew, aux_uniform, aux_exponential, self.coords
        )
        return self.loc + self.scale * x

    @validate_sample
    def log_prob(self, value: ArrayLike) -> Array:
        x = (value - self.loc) / self.scale
        return _stable_log_prob(self.stability, self.skew, x, self.coords) - jnp.log(
            self.scale
        )

    @property
    def mean(self) -> Array:
        mean = self.loc
        if self.coords == "S0":
            mean = mean - self.scale * self.skew * _tan_half_pi(self.stability)
        mean = jnp.where(self.stability > 1, mean, jnp.nan)
        return jnp.broadcast_to(mean, self.batch_shape)

    @property
    def variance(self) -> Array:
        variance = jnp.where(self.stability == 2, 2 * self.scale**2, jnp.inf)
        return jnp.broadcast_to(variance, self.batch_shape)
