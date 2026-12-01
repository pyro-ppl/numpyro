# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

# The implementation follows the design in PyTorch: torch.distributions.kl.py
#
# Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
# Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
# Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
# Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
# Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
# Copyright (c) 2011-2013 NYU                      (Clement Farabet)
# Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
# Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
# Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from multipledispatch import dispatch
import numpy as np

from jax import lax, nn
import jax.numpy as jnp
from jax.scipy.special import betaln, digamma, gammaln

from numpyro.distributions.continuous import (
    Beta,
    CirculantNormal,
    Dirichlet,
    Gamma,
    Kumaraswamy,
    MultivariateNormal,
    Normal,
    Weibull,
    _batch_solve_triangular,
    _batch_trace_from_cholesky,
)
from numpyro.distributions.discrete import CategoricalProbs
from numpyro.distributions.distribution import (
    Delta,
    Distribution,
    ExpandedDistribution,
    Independent,
    MaskedDistribution,
)
from numpyro.distributions.util import scale_and_mask, sum_rightmost


def kl_divergence(p, q):
    r"""
    Compute Kullback-Leibler divergence :math:`KL(p \| q)` between two distributions.
    """
    raise NotImplementedError


################################################################################
# KL Divergence Implementations
################################################################################


@dispatch(Distribution, ExpandedDistribution)
def kl_divergence(p, q):
    kl = kl_divergence(p, q.base_dist)
    shape = lax.broadcast_shapes(p.batch_shape, q.batch_shape)
    return jnp.broadcast_to(kl, shape)


@dispatch(ExpandedDistribution, Distribution)
def kl_divergence(p, q):
    kl = kl_divergence(p.base_dist, q)
    shape = lax.broadcast_shapes(p.batch_shape, q.batch_shape)
    return jnp.broadcast_to(kl, shape)


@dispatch(ExpandedDistribution, ExpandedDistribution)
def kl_divergence(p, q):
    kl = kl_divergence(p.base_dist, q.base_dist)
    shape = lax.broadcast_shapes(p.batch_shape, q.batch_shape)
    return jnp.broadcast_to(kl, shape)


@dispatch(Delta, Distribution)
def kl_divergence(p, q):
    return -q.log_prob(p.v) + p.log_density


@dispatch(Delta, ExpandedDistribution)
def kl_divergence(p, q):
    return -q.log_prob(p.v) + p.log_density


@dispatch(Independent, Independent)
def kl_divergence(p, q):
    shared_ndims = min(p.reinterpreted_batch_ndims, q.reinterpreted_batch_ndims)
    p_ndims = p.reinterpreted_batch_ndims - shared_ndims
    q_ndims = q.reinterpreted_batch_ndims - shared_ndims
    p = Independent(p.base_dist, p_ndims) if p_ndims else p.base_dist
    q = Independent(q.base_dist, q_ndims) if q_ndims else q.base_dist
    kl = kl_divergence(p, q)
    if shared_ndims:
        kl = sum_rightmost(kl, shared_ndims)
    return kl


@dispatch(MaskedDistribution, MaskedDistribution)
def kl_divergence(p, q):
    if p._mask is False or q._mask is False:
        mask = False
    elif p._mask is True:
        mask = q._mask
    elif q._mask is True:
        mask = p._mask
    elif p._mask is q._mask:
        mask = p._mask
    else:
        mask = p._mask & q._mask

    if mask is False:
        return 0.0
    if mask is True:
        return kl_divergence(p.base_dist, q.base_dist)
    kl = kl_divergence(p.base_dist, q.base_dist)
    return scale_and_mask(kl, mask=mask)


@dispatch(Normal, Normal)
def kl_divergence(p, q):
    var_ratio = jnp.square(p.scale / q.scale)
    t1 = jnp.square((p.loc - q.loc) / q.scale)
    return 0.5 * (var_ratio + t1 - 1 - jnp.log(var_ratio))


@dispatch(MultivariateNormal, MultivariateNormal)
def kl_divergence(p: MultivariateNormal, q: MultivariateNormal):
    # cf https://statproofbook.github.io/P/mvn-kl.html

    def _shapes_are_broadcastable(first_shape, second_shape):
        try:
            jnp.broadcast_shapes(first_shape, second_shape)
            return True
        except ValueError:
            return False

    if p.event_shape != q.event_shape:
        raise ValueError(
            "Distributions must have the same event shape, but are"
            f" {p.event_shape} and {q.event_shape} for p and q, respectively."
        )

    try:
        result_batch_shape = jnp.broadcast_shapes(p.batch_shape, q.batch_shape)
    except ValueError as ve:
        raise ValueError(
            "Distributions must have broadcastble batch shapes, "
            f"but have {p.batch_shape} and {q.batch_shape} for p and q,"
            "respectively."
        ) from ve

    assert len(p.event_shape) == 1, "event_shape must be one-dimensional"
    D = p.event_shape[0]

    p_half_log_det = jnp.log(jnp.diagonal(p.scale_tril, axis1=-2, axis2=-1)).sum(-1)
    q_half_log_det = jnp.log(jnp.diagonal(q.scale_tril, axis1=-2, axis2=-1)).sum(-1)

    log_det_ratio = 2 * (p_half_log_det - q_half_log_det)
    assert _shapes_are_broadcastable(log_det_ratio.shape, result_batch_shape)

    Lq_inv = _batch_solve_triangular(q.scale_tril, jnp.eye(D))

    tr = _batch_trace_from_cholesky(Lq_inv @ p.scale_tril)
    assert _shapes_are_broadcastable(tr.shape, result_batch_shape)

    t1 = jnp.square(Lq_inv @ (p.loc - q.loc)[..., jnp.newaxis]).sum((-2, -1))
    assert _shapes_are_broadcastable(t1.shape, result_batch_shape)

    return 0.5 * (tr + t1 - D - log_det_ratio)


@dispatch(Independent, CirculantNormal)
def kl_divergence(p: Independent, q: CirculantNormal):
    # We can only calculate the KL divergence if the base distribution is normal.
    if not isinstance(p.base_dist, Normal) or p.reinterpreted_batch_ndims != 1:
        raise NotImplementedError

    residual = q.mean - p.mean
    n = residual.shape[-1]
    log_covariance_rfft = jnp.log(q.covariance_rfft)
    return (
        jnp.vecdot(
            residual, jnp.fft.irfft(jnp.fft.rfft(residual) / q.covariance_rfft, n)
        )
        + jnp.fft.irfft(1 / q.covariance_rfft, n)[..., 0] * jnp.sum(p.variance, axis=-1)
        + log_covariance_rfft.sum(axis=-1)
        + log_covariance_rfft[..., 1 : (n + 1) // 2].sum(axis=-1)
        - jnp.log(p.variance).sum(axis=-1)
        - n
    ) / 2


@dispatch(Beta, Beta)
def kl_divergence(p, q):
    # From https://en.wikipedia.org/wiki/Beta_distribution#Quantities_of_information_(entropy)
    a, b = p.concentration1, p.concentration0
    alpha, beta = q.concentration1, q.concentration0
    a_diff = alpha - a
    b_diff = beta - b
    t1 = betaln(alpha, beta) - betaln(a, b)
    t2 = a_diff * digamma(a) + b_diff * digamma(b)
    t3 = (a_diff + b_diff) * digamma(a + b)
    return t1 - t2 + t3


@dispatch(CategoricalProbs, CategoricalProbs)
def kl_divergence(p, q):
    t = p.probs * (p.logits - q.logits)
    t = jnp.where(q.probs == 0, jnp.inf, t)
    t = jnp.where(p.probs == 0, 0.0, t)
    return t.sum(-1)


@dispatch(Dirichlet, Dirichlet)
def kl_divergence(p, q):
    # From http://bariskurt.com/kullback-leibler-divergence-between-two-dirichlet-and-beta-distributions/
    sum_p_concentration = p.concentration.sum(-1)
    sum_q_concentration = q.concentration.sum(-1)
    t1 = gammaln(sum_p_concentration) - gammaln(sum_q_concentration)
    t2 = (gammaln(p.concentration) - gammaln(q.concentration)).sum(-1)
    t3 = p.concentration - q.concentration
    t4 = digamma(p.concentration) - digamma(sum_p_concentration)[..., None]
    return t1 - t2 + (t3 * t4).sum(-1)


@dispatch(Gamma, Gamma)
def kl_divergence(p, q):
    # From https://en.wikipedia.org/wiki/Gamma_distribution#Kullback%E2%80%93Leibler_divergence
    a, b = p.concentration, p.rate
    alpha, beta = q.concentration, q.rate
    b_ratio = beta / b
    t1 = gammaln(alpha) - gammaln(a)
    t2 = (a - alpha) * digamma(a)
    t3 = alpha * jnp.log(b_ratio)
    t4 = a * (b_ratio - 1)
    return t1 + t2 - t3 + t4


@dispatch(Weibull, Gamma)
def kl_divergence(p, q):
    # From https://arxiv.org/abs/1401.6853 Formula (28)
    a, b = p.concentration, p.scale
    alpha, beta = q.concentration, q.rate
    a_reciprocal = 1 / a
    b_beta = b * beta
    t1 = jnp.log(a) + gammaln(alpha)
    t2 = alpha * (jnp.euler_gamma * a_reciprocal - jnp.log(b_beta))
    t3 = b_beta * jnp.exp(gammaln(a_reciprocal + 1))
    return t1 + t2 + t3 - (jnp.euler_gamma + 1)


# Tanh-sinh quadrature on (0, 1): u = sigmoid(pi * sinh(t)) on a uniform grid of t.
# The weights decay double exponentially, so endpoint singularities of the
# integrand that are integrable (such as log u) are handled accurately.
_TANH_SINH_STEP = 1.0 / 12.0
_TANH_SINH_T = np.arange(-3.25, 3.25 + _TANH_SINH_STEP / 2, _TANH_SINH_STEP)


def _kumaraswamy_mean_log1m(a, b):
    """Return E[log(1 - X)] for X ~ Kumaraswamy(a, b).

    With the inverse CDF X = (1 - U^(1/b))^(1/a) and U ~ Uniform(0, 1), the
    expectation is the integral of log(1 - (1 - u^(1/b))^(1/a)) over (0, 1),
    which is computed in log space with tanh-sinh quadrature.
    """
    a = jnp.expand_dims(a, -1)
    b = jnp.expand_dims(b, -1)
    t = jnp.asarray(_TANH_SINH_T, dtype=jnp.result_type(a, b, float))
    s = jnp.pi * jnp.sinh(t)
    log_u = nn.log_sigmoid(s)
    weight = _TANH_SINH_STEP * jnp.pi * jnp.cosh(t) * nn.sigmoid(s) * nn.sigmoid(-s)
    log_v = log_u / b  # log u^(1/b)
    # log(1 - v), i.e. log(x^a), computed stably for v near 0 and near 1. Each
    # branch gets an input that is safe for it, so that the branch which is
    # not selected cannot produce a non-finite gradient.
    near_one = log_v > -jnp.log(2.0)
    log_xa = jnp.where(
        near_one,
        jnp.log(-jnp.expm1(jnp.where(near_one, log_v, -1.0))),
        jnp.log1p(-jnp.exp(jnp.where(near_one, -1.0, log_v))),
    )
    # log(1 - x) = log(-expm1(log(x^a) / a)). If v is below machine precision,
    # 1 - x rounds to 0 although 1 - x = v / a to first order, so use that.
    tiny = log_v < jnp.log(jnp.finfo(log_v.dtype).eps)
    safe_log_xa = jnp.where(tiny, -1.0, log_xa)
    log1m_x = jnp.where(tiny, log_v - jnp.log(a), jnp.log(-jnp.expm1(safe_log_xa / a)))
    return jnp.sum(weight * log1m_x, axis=-1)


@dispatch(Kumaraswamy, Beta)
def kl_divergence(p, q):
    # KL = E_p[log p(X)] - E_p[log q(X)]. With Y = X^a ~ Beta(1, b):
    #   E[log X] = (digamma(1) - digamma(b + 1)) / a and E[log(1 - X^a)] = -1 / b,
    # see also https://arxiv.org/abs/1605.06197 Formula (12). E[log(1 - X)] has
    # no closed form. The paper expands it in a series whose terms decay like
    # m^-(1 + b), so a truncated series can be far off for small b; it is
    # integrated numerically instead.
    a, b = p.concentration1, p.concentration0
    alpha, beta = q.concentration1, q.concentration0
    b_reciprocal = jnp.reciprocal(b)
    t1 = (alpha / a - 1) * (jnp.euler_gamma + digamma(b) + b_reciprocal)
    t2 = jnp.log(a * b) + betaln(alpha, beta) + (b_reciprocal - 1)
    t3 = -(beta - 1) * _kumaraswamy_mean_log1m(a, b)
    return t1 + t2 + t3
