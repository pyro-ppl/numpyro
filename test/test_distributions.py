# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


from collections import namedtuple
from functools import partial
import inspect
from itertools import product
import math
import os
import sys
from typing import Callable, get_args, get_origin, get_type_hints

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
import scipy.integrate as osp_integrate
from scipy.sparse import csr_matrix
import scipy.special
import scipy.stats as osp

import jax
from jax import Array, grad, lax, vmap
import jax.numpy as jnp
import jax.random as random
from jax.scipy.special import expit, logsumexp
from jax.scipy.stats import norm as jax_norm, truncnorm as jax_truncnorm
from jax.typing import ArrayLike

import numpyro
import numpyro.distributions as dist
from numpyro.distributions import (
    SineBivariateVonMises,
    constraints,
    kl_divergence,
    transforms,
)
from numpyro.distributions.batch_util import promote_batch_shape, vmap_over
from numpyro.distributions.censored import (
    IntervalCensoredDistribution,
    LeftCensoredDistribution,
    RightCensoredDistribution,
)
from numpyro.distributions.discrete import _to_probs_bernoulli, _to_probs_multinom
from numpyro.distributions.flows import InverseAutoregressiveTransform
from numpyro.distributions.transforms import (
    LowerCholeskyAffine,
    PermuteTransform,
    PowerTransform,
    SimplexToOrderedTransform,
    SoftplusTransform,
    biject_to,
)
from numpyro.distributions.util import (
    matrix_to_tril_vec,
    multinomial,
    signed_stick_breaking_tril,
    studentt_log_cdf,
    sum_rightmost,
    vec_to_tril_matrix,
)
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.nn import AutoregressiveNN


def my_kron(A, B):
    D = A[..., :, None, :, None] * B[..., None, :, None, :]
    ds = D.shape
    newshape = (*ds[:-4], ds[-4] * ds[-3], ds[-2] * ds[-1])
    return D.reshape(newshape)


def _identity(x):
    return x


def _circ_mean(angles):
    return jnp.arctan2(
        jnp.mean(jnp.sin(angles), axis=0), jnp.mean(jnp.cos(angles), axis=0)
    )


def sde_fn1(x, _):
    lam = 0.1
    sigma2 = 0.1
    return lam * x, sigma2


def sde_fn2(xy, _):
    tau, a = 2.0, 1.1
    x, y = xy[0], xy[1]
    dx = tau * (x - x**3.0 / 3.0 + y)
    dy = (1.0 / tau) * (a - x)
    dxy = jnp.vstack([dx, dy]).reshape(xy.shape)

    sigma2 = 0.1
    return dxy, sigma2


class T(namedtuple("TestCase", ["jax_dist", "sp_dist", "params"])):
    def __new__(cls, jax_dist, *params):
        sp_dist = get_sp_dist(jax_dist)
        return super(cls, T).__new__(cls, jax_dist, sp_dist, params)


def _mvn_to_scipy(loc, cov, prec, tril):
    jax_dist = dist.MultivariateNormal(loc, cov, prec, tril)
    mean = jax_dist.mean
    cov = jax_dist.covariance_matrix
    return osp.multivariate_normal(mean=mean, cov=cov)


def _multivariate_t_to_scipy(df, loc, tril):
    jax_dist = dist.MultivariateStudentT(df, loc, tril)
    mean = jax_dist.mean
    cov = jax_dist.covariance_matrix
    return osp.multivariate_t(loc=mean, shape=cov, df=df)


def _lowrank_mvn_to_scipy(loc, cov_fac, cov_diag):
    jax_dist = dist.LowRankMultivariateNormal(loc, cov_fac, cov_diag)
    mean = jax_dist.mean
    cov = jax_dist.covariance_matrix
    return osp.multivariate_normal(mean=mean, cov=cov)


def _truncnorm_to_scipy(loc, scale, low, high):
    if low is None:
        a = -np.inf
    else:
        a = (low - loc) / scale
    if high is None:
        b = np.inf
    else:
        b = (high - loc) / scale
    return osp.truncnorm(a, b, loc=loc, scale=scale)


def _wishart_to_scipy(conc, scale, rate, tril):
    jax_dist = dist.Wishart(conc, scale, rate, tril)
    if not jnp.isscalar(jax_dist.concentration):
        pytest.skip("scipy Wishart only supports a single scalar concentration")
    # Cast to float explicitly because np.isscalar returns False on scalar jax arrays.
    return osp.wishart(float(jax_dist.concentration), jax_dist.scale_matrix)


def _invwishart_to_scipy(conc, scale, rate, tril):
    jax_dist = dist.InverseWishart(conc, scale, rate, tril)
    if not jnp.isscalar(jax_dist.concentration):
        pytest.skip("scipy invwishart only supports a single scalar concentration")
    # Cast to float explicitly because np.isscalar returns False on scalar jax arrays.
    return osp.invwishart(float(jax_dist.concentration), jax_dist.scale_matrix)


def _circulant_to_scipy(loc, covariance_row, covariance_rfft):
    jax_dist = dist.CirculantNormal(loc, covariance_row, covariance_rfft)
    return osp.multivariate_normal(mean=jax_dist.mean, cov=jax_dist.covariance_matrix)


def _TruncatedNormal(loc, scale, low, high):
    return dist.TruncatedNormal(loc=loc, scale=scale, low=low, high=high)


def _TruncatedCauchy(loc, scale, low, high):
    return dist.TruncatedCauchy(loc=loc, scale=scale, low=low, high=high)


def _TruncatedGamma(concentration, rate, low, high):
    return dist.TruncatedGamma(concentration, rate, low=low, high=high)


def _LeftCensoredHalfNormal(scale, censored):
    base_dist = dist.HalfNormal(scale)
    return LeftCensoredDistribution(base_dist, censored)


def _RightCensoredWeibull(scale, concentration, censored):
    base_dist = dist.Weibull(scale, concentration)
    return RightCensoredDistribution(base_dist, censored)


def _LeftCensoredNormal(loc, scale, censored):
    base_dist = dist.Normal(loc, scale)
    return LeftCensoredDistribution(base_dist, censored)


def _RightCensoredNormal(loc, scale, censored):
    base_dist = dist.Normal(loc, scale)
    return RightCensoredDistribution(base_dist, censored)


def _LeftCensoredPoisson(rate, censored):
    base_dist = dist.Poisson(rate)
    return LeftCensoredDistribution(base_dist, censored)


def _RightCensoredPoisson(rate, censored):
    base_dist = dist.Poisson(rate)
    return RightCensoredDistribution(base_dist, censored)


def _IntervalCensoredNormal(loc, scale, left_censored, right_censored):
    base_dist = dist.Normal(loc, scale)
    return IntervalCensoredDistribution(base_dist, left_censored, right_censored)


def _IntervalCensoredPoisson(rate, left_censored, right_censored):
    base_dist = dist.Poisson(rate)
    return IntervalCensoredDistribution(base_dist, left_censored, right_censored)


def _IntervalCensoredWeibull(scale, concentration, left_censored, right_censored):
    base_dist = dist.Weibull(scale, concentration)
    return IntervalCensoredDistribution(base_dist, left_censored, right_censored)


_TruncatedNormal.arg_constraints = {}
_TruncatedNormal.reparametrized_params = []
_TruncatedNormal.infer_shapes = lambda *args: (lax.broadcast_shapes(*args), ())

_TruncatedGamma.arg_constraints = {}
_TruncatedGamma.reparametrized_params = []
_TruncatedGamma.infer_shapes = lambda *args: (lax.broadcast_shapes(*args), ())


class SineSkewedUniform(dist.SineSkewed):
    def __init__(self, skewness, **kwargs):
        lower, upper = (np.array([-math.pi, -math.pi]), np.array([math.pi, math.pi]))
        base_dist = dist.Uniform(lower, upper, **kwargs).to_event(lower.ndim)
        super().__init__(base_dist, skewness, **kwargs)


@vmap_over.register
def _vmap_over_sine_skewed_uniform(self: SineSkewedUniform, skewness=None):
    return vmap_over.dispatch(dist.SineSkewed)(self, base_dist=None, skewness=skewness)


class SineSkewedVonMises(dist.SineSkewed):
    def __init__(self, skewness, **kwargs):
        von_loc, von_conc = (np.array([0.0]), np.array([1.0]))
        base_dist = dist.VonMises(von_loc, von_conc, **kwargs).to_event(von_loc.ndim)
        super().__init__(base_dist, skewness, **kwargs)


@vmap_over.register
def _vmap_over_sine_skewed_von_mises(self: SineSkewedVonMises, skewness=None):
    return vmap_over.dispatch(dist.SineSkewed)(self, base_dist=None, skewness=skewness)


class SineSkewedVonMisesBatched(dist.SineSkewed):
    def __init__(self, skewness, **kwargs):
        von_loc, von_conc = (np.array([0.0, -1.234]), np.array([1.0, 10.0]))
        base_dist = dist.VonMises(von_loc, von_conc, **kwargs).to_event(von_loc.ndim)
        super().__init__(base_dist, skewness, **kwargs)


@vmap_over.register
def _vmap_over_sine_skewed_von_mises_batched(
    self: SineSkewedVonMisesBatched, skewness=None
):
    return vmap_over.dispatch(dist.SineSkewed)(self, base_dist=None, skewness=skewness)


class _GaussianMixture(dist.MixtureSameFamily):
    arg_constraints = {}
    reparametrized_params = []

    def __init__(self, mixing_probs, loc, scale):
        component_dist = dist.Normal(loc=loc, scale=scale)
        mixing_distribution = dist.Categorical(probs=mixing_probs)
        super().__init__(
            mixing_distribution=mixing_distribution,
            component_distribution=component_dist,
        )

    @property
    def loc(self):
        return self.component_distribution.loc

    @property
    def scale(self):
        return self.component_distribution.scale


@vmap_over.register
def _vmap_over_gaussian_mixture(self: _GaussianMixture, loc=None, scale=None):
    component_distribution = vmap_over(
        self.component_distribution, loc=loc, scale=scale
    )
    return vmap_over.dispatch(dist.MixtureSameFamily)(
        self, _component_distribution=component_distribution
    )


class _Gaussian2DMixture(dist.MixtureSameFamily):
    arg_constraints = {}
    reparametrized_params = []

    def __init__(self, mixing_probs, loc, covariance_matrix):
        component_dist = dist.MultivariateNormal(
            loc=loc, covariance_matrix=covariance_matrix
        )
        mixing_distribution = dist.Categorical(probs=mixing_probs)
        super().__init__(
            mixing_distribution=mixing_distribution,
            component_distribution=component_dist,
        )

    @property
    def loc(self):
        return self.component_distribution.loc

    @property
    def covariance_matrix(self):
        return self.component_distribution.covariance_matrix


@vmap_over.register
def _vmap_over_gaussian_2d_mixture(self: _Gaussian2DMixture, loc=None):
    component_distribution = vmap_over(self.component_distribution, loc=loc)
    return vmap_over.dispatch(dist.MixtureSameFamily)(
        self, _component_distribution=component_distribution
    )


class _GeneralMixture(dist.MixtureGeneral):
    arg_constraints = {}
    reparametrized_params = []

    def __init__(self, mixing_probs, locs, scales):
        component_dists = [
            dist.Normal(loc=loc_, scale=scale_) for loc_, scale_ in zip(locs, scales)
        ]
        mixing_distribution = dist.Categorical(probs=mixing_probs)
        return super().__init__(
            mixing_distribution=mixing_distribution,
            component_distributions=component_dists,
        )

    @property
    def locs(self):
        # hotfix for vmapping tests, which cannot easily check non-array attributes
        return self.component_distributions[0].loc

    @property
    def scales(self):
        return self.component_distributions[0].scale


@vmap_over.register
def _vmap_over_general_mixture(self: _GeneralMixture, locs=None, scales=None):
    component_distributions = [
        vmap_over(d, loc=locs, scale=scales) for d in self.component_distributions
    ]
    return vmap_over.dispatch(dist.MixtureGeneral)(
        self, _component_distributions=component_distributions
    )


class _General2DMixture(dist.MixtureGeneral):
    arg_constraints = {}
    reparametrized_params = []

    def __init__(self, mixing_probs, locs, covariance_matrices):
        component_dists = [
            dist.MultivariateNormal(loc=loc_, covariance_matrix=covariance_matrix)
            for loc_, covariance_matrix in zip(locs, covariance_matrices)
        ]
        mixing_distribution = dist.Categorical(probs=mixing_probs)
        return super().__init__(
            mixing_distribution=mixing_distribution,
            component_distributions=component_dists,
        )

    @property
    def locs(self):
        # hotfix for vmapping tests, which cannot easily check non-array attributes
        return self.component_distributions[0].loc

    @property
    def covariance_matrices(self):
        return self.component_distributions[0].covariance_matrix


@vmap_over.register
def _vmap_over_general_2d_mixture(self: _General2DMixture, locs=None):
    component_distributions = [
        vmap_over(d, loc=locs) for d in self.component_distributions
    ]
    return vmap_over.dispatch(dist.MixtureGeneral)(
        self, _component_distributions=component_distributions
    )


class _ImproperWrapper(dist.ImproperUniform):
    def sample(self, key, sample_shape=()) -> Array:
        transform = biject_to(self.support)
        prototype_value = jnp.zeros(self.event_shape)
        unconstrained_event_shape = jnp.shape(transform.inv(prototype_value))
        shape = sample_shape + self.batch_shape + unconstrained_event_shape
        unconstrained_samples = random.uniform(key, shape, minval=-2, maxval=2)
        return transform(unconstrained_samples)


class ZeroInflatedPoissonLogits(dist.discrete.ZeroInflatedLogits):
    arg_constraints = {
        "rate": constraints.positive,
        "gate_logits": constraints.extended_real,
    }
    pytree_data_fields = ("rate",)

    def __init__(self, rate, gate_logits, *, validate_args=None):
        self.rate = rate
        super().__init__(dist.Poisson(rate), gate_logits, validate_args=validate_args)


@vmap_over.register
def _vmap_over_zero_inflated_poisson_logits(
    self: ZeroInflatedPoissonLogits, rate=None, gate_logits=None
):
    dist_axes = vmap_over.dispatch(dist.discrete.ZeroInflatedLogits)(
        self,
        base_dist=vmap_over(self.base_dist, rate=rate),
        gate_logits=gate_logits,
        gate=gate_logits,
    )
    dist_axes.rate = rate
    return dist_axes


class SparsePoisson(dist.Poisson):
    def __init__(self, rate, *, validate_args=None):
        super().__init__(rate, is_sparse=True, validate_args=validate_args)


class FoldedNormal(dist.FoldedDistribution):
    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}

    def __init__(self, loc, scale, validate_args=None):
        self.loc = loc
        self.scale = scale
        super().__init__(dist.Normal(loc, scale), validate_args=validate_args)


@vmap_over.register
def _vmap_over_folded_normal(self: "FoldedNormal", loc=None, scale=None):
    d = vmap_over.dispatch(dist.FoldedDistribution)(
        self, base_dist=vmap_over(self.base_dist, loc=loc, scale=scale)
    )
    d.loc = loc
    d.scale = scale
    return d


class _SparseCAR(dist.CAR):
    reparametrized_params = ["loc", "correlation", "conditional_precision"]

    def __init__(
        self,
        loc,
        correlation,
        conditional_precision,
        adj_matrix,
        *,
        is_sparse=True,
        validate_args=None,
    ):
        super().__init__(
            loc,
            correlation,
            conditional_precision,
            adj_matrix,
            is_sparse=True,
            validate_args=validate_args,
        )


_DIST_MAP = {
    dist.AsymmetricLaplace: lambda loc, scale, asymmetry: osp.laplace_asymmetric(
        asymmetry, loc=loc, scale=scale
    ),
    dist.BernoulliProbs: lambda probs: osp.bernoulli(p=probs),
    dist.BernoulliLogits: lambda logits: osp.bernoulli(p=_to_probs_bernoulli(logits)),
    dist.Beta: lambda con1, con0: osp.beta(con1, con0),
    dist.BetaProportion: lambda mu, kappa: osp.beta(mu * kappa, (1 - mu) * kappa),
    dist.BinomialProbs: lambda probs, total_count: osp.binom(n=total_count, p=probs),
    dist.BinomialLogits: lambda logits, total_count: osp.binom(
        n=total_count, p=_to_probs_bernoulli(logits)
    ),
    dist.Cauchy: lambda loc, scale: osp.cauchy(loc=loc, scale=scale),
    dist.Chi2: lambda df: osp.chi2(df),
    dist.CirculantNormal: _circulant_to_scipy,
    dist.Dirichlet: lambda conc: osp.dirichlet(conc),
    dist.DiscreteUniform: lambda low, high: osp.randint(low, high + 1),
    dist.Exponential: lambda rate: osp.expon(scale=jnp.reciprocal(rate)),
    dist.Gamma: lambda conc, rate: osp.gamma(conc, scale=1.0 / rate),
    dist.GeometricProbs: lambda probs: osp.geom(p=probs, loc=-1),
    dist.GeometricLogits: lambda logits: osp.geom(
        p=_to_probs_bernoulli(logits), loc=-1
    ),
    dist.Gumbel: lambda loc, scale: osp.gumbel_r(loc=loc, scale=scale),
    dist.HalfCauchy: lambda scale: osp.halfcauchy(scale=scale),
    dist.HalfNormal: lambda scale: osp.halfnorm(scale=scale),
    dist.InverseGamma: lambda conc, rate: osp.invgamma(conc, scale=rate),
    dist.Laplace: lambda loc, scale: osp.laplace(loc=loc, scale=scale),
    dist.LogNormal: lambda loc, scale: osp.lognorm(s=scale, scale=jnp.exp(loc)),
    dist.LogUniform: lambda a, b: osp.loguniform(a, b),
    dist.MultinomialProbs: lambda probs, total_count: osp.multinomial(
        n=total_count, p=probs
    ),
    dist.MultinomialLogits: lambda logits, total_count: osp.multinomial(
        n=total_count, p=_to_probs_multinom(logits)
    ),
    dist.MultivariateNormal: _mvn_to_scipy,
    dist.MultivariateStudentT: _multivariate_t_to_scipy,
    dist.LowRankMultivariateNormal: _lowrank_mvn_to_scipy,
    dist.Normal: lambda loc, scale: osp.norm(loc=loc, scale=scale),
    dist.Pareto: lambda scale, alpha: osp.pareto(alpha, scale=scale),
    dist.Poisson: lambda rate: osp.poisson(rate),
    dist.StudentT: lambda df, loc, scale: osp.t(df=df, loc=loc, scale=scale),
    dist.Uniform: lambda a, b: osp.uniform(a, b - a),
    dist.Logistic: lambda loc, scale: osp.logistic(loc=loc, scale=scale),
    dist.VonMises: lambda loc, conc: osp.vonmises(
        loc=np.array(loc, dtype=np.float64), kappa=np.array(conc, dtype=np.float64)
    ),
    dist.Weibull: lambda scale, conc: osp.weibull_min(
        c=conc,
        scale=scale,
    ),
    dist.Wishart: _wishart_to_scipy,
    dist.InverseWishart: _invwishart_to_scipy,
    _TruncatedNormal: _truncnorm_to_scipy,
    dist.Levy: lambda loc, scale: osp.levy(loc=loc, scale=scale),
}


def get_sp_dist(jax_dist):
    classes = jax_dist.mro() if isinstance(jax_dist, type) else [jax_dist]
    for cls in classes:
        if cls in _DIST_MAP:
            return _DIST_MAP[cls]


CONTINUOUS = [
    T(dist.AsymmetricLaplace, 1.0, 0.5, 1.0),
    T(dist.AsymmetricLaplace, np.array([1.0, 2.0]), 2.0, 2.0),
    T(dist.AsymmetricLaplace, np.array([[1.0], [2.0]]), 2.0, np.array([3.0, 5.0])),
    T(dist.AsymmetricLaplaceQuantile, 0.0, 1.0, 0.5),
    T(dist.AsymmetricLaplaceQuantile, np.array([1.0, 2.0]), 2.0, 0.7),
    T(
        dist.AsymmetricLaplaceQuantile,
        np.array([[1.0], [2.0]]),
        2.0,
        np.array([0.2, 0.8]),
    ),
    T(dist.Beta, 0.2, 1.1),
    T(dist.Beta, 1.0, np.array([2.0, 2.0])),
    T(dist.Beta, 1.0, np.array([[1.0, 1.0], [2.0, 2.0]])),
    T(dist.BetaProportion, 0.2, 10.0),
    T(dist.BetaProportion, 0.51, np.array([2.0, 1.0])),
    T(dist.BetaProportion, 0.5, np.array([[4.0, 4.0], [2.0, 2.0]])),
    T(dist.Chi2, 2.0),
    T(dist.Chi2, np.array([0.3, 1.3])),
    T(dist.Cauchy, 0.0, 1.0),
    T(dist.Cauchy, 0.0, np.array([1.0, 2.0])),
    T(dist.Cauchy, np.array([0.0, 1.0]), np.array([[1.0], [2.0]])),
    T(_RightCensoredWeibull, 1.0, 1.0, 0),
    T(_RightCensoredWeibull, 1.0, 1.0, 1),
    T(_LeftCensoredHalfNormal, 1.0, 0),
    T(_LeftCensoredHalfNormal, 1.0, 1),
    T(_LeftCensoredNormal, 0.0, 1.0, 0),
    T(_LeftCensoredNormal, 0.0, 1.0, 1),
    T(_RightCensoredNormal, 0.0, 1.0, 0),
    T(_RightCensoredNormal, 0.0, 1.0, 1),
    T(_IntervalCensoredNormal, 0.0, 1.0, 0, 0),
    T(_IntervalCensoredNormal, 0.0, 1.0, 0, 1),
    T(_IntervalCensoredNormal, 0.0, 1.0, 1, 0),
    T(_IntervalCensoredNormal, 0.0, 1.0, 1, 1),
    T(_IntervalCensoredWeibull, 1.0, 1.0, 0, 1),
    T(_IntervalCensoredWeibull, 1.0, 1.0, 1, 0),
    T(_IntervalCensoredWeibull, 1.0, 1.0, 1, 1),
    T(_IntervalCensoredWeibull, 1.0, 1.0, 1, 1),
    T(dist.CirculantNormal, np.zeros((3, 4)), np.array([0.9, 0.2, 0.1, 0.2]), None),
    T(
        dist.CirculantNormal,
        np.zeros((7, 5)),
        np.array([0.9, 0.2, 0.1, 0.1, 0.2]),
        None,
    ),
    T(
        dist.CirculantNormal,
        np.zeros(4),
        np.broadcast_to(np.array([0.9, 0.2, 0.1, 0.2]), (3, 4)),
        None,
    ),
    T(
        dist.CirculantNormal,
        np.zeros(5),
        np.broadcast_to(np.array([0.9, 0.2, 0.1, 0.1, 0.2]), (7, 5)),
        None,
    ),
    T(dist.Dirichlet, np.array([1.7])),
    T(dist.Dirichlet, np.array([0.2, 1.1])),
    T(dist.Dirichlet, np.array([[0.2, 1.1], [2.0, 2.0]])),
    T(
        dist.EulerMaruyama,
        np.array([0.0, 0.1, 0.2]),
        sde_fn1,
        dist.Normal(0.1, 1.0),
    ),
    T(
        dist.EulerMaruyama,
        np.array([0.0, 0.1, 0.2]),
        sde_fn2,
        dist.Normal(np.array([0.0, 1.0]), 1e-3).to_event(1),
    ),
    T(
        dist.EulerMaruyama,
        np.array([[0.0, 0.1, 0.2], [10.0, 10.1, 10.2]]),
        sde_fn2,
        dist.Normal(np.array([0.0, 1.0]), 1e-3).to_event(1),
    ),
    T(
        dist.EulerMaruyama,
        np.array([[0.0, 0.1, 0.2], [10.0, 10.1, 10.2]]),
        sde_fn2,
        dist.Normal(np.array([[0.0, 1.0], [2.0, 3.0]]), 1e-2).to_event(1),
    ),
    T(dist.Exponential, 2.0),
    T(dist.Exponential, np.array([4.0, 2.0])),
    T(dist.Gamma, np.array([1.7]), np.array([[2.0], [3.0]])),
    T(dist.Gamma, np.array([0.5, 1.3]), np.array([[1.0], [3.0]])),
    T(dist.GaussianRandomWalk, 0.1, 10),
    T(dist.GaussianRandomWalk, np.array([0.1, 0.3, 0.25]), 10),
    T(
        dist.GaussianStateSpace,
        10,
        np.array([[0.8, 0.2], [-0.1, 1.1]]),
        np.array([[0.8, 0.2], [0.2, 0.7]]),
    ),
    T(
        dist.GaussianStateSpace,
        5,
        np.array([[0.8, 0.2], [-0.1, 1.1]]),
        np.array([0.1, 0.3, 0.25])[:, None, None] * np.array([[0.8, 0.2], [0.2, 0.7]]),
    ),
    T(
        dist.GaussianStateSpace,
        5,
        np.array([[0.8, 0.2], [-0.1, 1.1]]),
        np.array([[0.1, 0.3, 0.25], [0.5, 0.2, 0.4]])[..., None, None]
        * np.array([[0.8, 0.2], [0.2, 0.7]]),
    ),
    T(
        dist.GaussianStateSpace,
        5,
        np.array([[0.8, 0.1], [-0.1, 0.9]]),
        None,
        None,
        np.array([[0.5, 0.0], [0.0, 0.5]]),
        np.array([1.0, 2.0]),
    ),
    T(
        dist.GaussianStateSpace,
        5,
        np.array([[0.8, 0.1], [-0.1, 0.9]]),
        None,
        None,
        np.array([[0.5, 0.0], [0.0, 0.5]]),
        np.array([[1.0, 2.0], [0.5, 1.5], [-1.0, 0.0]]),
    ),
    T(
        dist.GaussianStateSpace,
        4,
        np.array([[0.9, 0.0], [0.0, 0.9]]),
        None,
        None,
        np.array([[0.3, 0.0], [0.0, 0.3]]),
        np.array([[[1.0, 0.0]], [[0.0, 1.0]]]),
    ),
    pytest.param(
        *T(
            dist.GaussianCopulaBeta,
            np.array([7.0, 2.0]),
            np.array([4.0, 10.0]),
            np.array([[1.0, 0.75], [0.75, 1.0]]),
        ),
        marks=pytest.mark.xfail(reason="Beta copula does not work with jax 0.7.0"),
    ),
    pytest.param(
        *T(dist.GaussianCopulaBeta, 2.0, 1.5, np.eye(3)),
        marks=pytest.mark.xfail(reason="Beta copula does not work with jax 0.7.0"),
    ),
    pytest.param(
        *T(dist.GaussianCopulaBeta, 2.0, 1.5, np.full((5, 3, 3), np.eye(3))),
        marks=pytest.mark.xfail(reason="Beta copula does not work with jax 0.7.0"),
    ),
    T(dist.Gompertz, np.array([1.7]), np.array([[2.0], [3.0]])),
    T(dist.Gompertz, np.array([0.5, 1.3]), np.array([[1.0], [3.0]])),
    T(dist.Gumbel, 0.0, 1.0),
    T(dist.Gumbel, 0.5, 2.0),
    T(dist.Gumbel, np.array([0.0, 0.5]), np.array([1.0, 2.0])),
    T(FoldedNormal, 2.0, 4.0),
    T(FoldedNormal, np.array([2.0, 50.0]), np.array([4.0, 100.0])),
    T(dist.HalfCauchy, 1.0),
    T(dist.HalfCauchy, np.array([1.0, 2.0])),
    T(dist.HalfNormal, 1.0),
    T(dist.HalfNormal, np.array([1.0, 2.0])),
    T(_ImproperWrapper, constraints.positive, (), (3,)),
    T(dist.InverseGamma, np.array([3.1]), np.array([[2.0], [3.0]])),
    T(dist.InverseGamma, np.array([1.7]), np.array([[2.0], [3.0]])),
    T(dist.InverseGamma, np.array([0.5, 1.3]), np.array([[1.0], [3.0]])),
    T(dist.Kumaraswamy, 10.0, np.array([2.0, 3.0])),
    T(dist.Kumaraswamy, np.array([1.7]), np.array([[2.0], [3.0]])),
    T(dist.Kumaraswamy, 0.6, 0.5),
    T(dist.Laplace, 0.0, 1.0),
    T(dist.Laplace, 0.5, np.array([1.0, 2.5])),
    T(dist.Laplace, np.array([1.0, -0.5]), np.array([2.3, 3.0])),
    T(dist.Laplace, np.array([1.0, -0.5]), 2.0),
    T(dist.LKJ, 2, 0.5, "onion"),
    T(dist.LKJ, 5, np.array([0.5, 1.0, 2.0]), "cvine"),
    T(dist.LKJCholesky, 2, 0.5, "onion"),
    T(dist.LKJCholesky, 2, 0.5, "cvine"),
    T(dist.LKJCholesky, 5, np.array([0.5, 1.0, 2.0]), "onion"),
    pytest.param(
        *T(dist.LKJCholesky, 5, np.array([0.5, 1.0, 2.0]), "cvine"),
        marks=pytest.mark.skipif("CI" in os.environ, reason="reduce time for CI"),
    ),
    pytest.param(
        *T(dist.LKJCholesky, 3, np.array([[3.0, 0.6], [0.2, 5.0]]), "onion"),
        marks=pytest.mark.skipif("CI" in os.environ, reason="reduce time for CI"),
    ),
    T(dist.LKJCholesky, 3, np.array([[3.0, 0.6], [0.2, 5.0]]), "cvine"),
    T(dist.Logistic, 0.0, 1.0),
    T(dist.Logistic, 1.0, np.array([1.0, 2.0])),
    T(dist.Logistic, np.array([0.0, 1.0]), np.array([[1.0], [2.0]])),
    T(dist.LogNormal, 1.0, 0.2),
    T(dist.LogNormal, -1.0, np.array([0.5, 1.3])),
    T(dist.LogNormal, np.array([0.5, -0.7]), np.array([[0.1, 0.4], [0.5, 0.1]])),
    T(dist.LogUniform, 1.0, 2.0),
    T(dist.LogUniform, 1.0, np.array([2.0, 3.0])),
    T(dist.LogUniform, np.array([1.0, 2.0]), np.array([[3.0], [4.0]])),
    T(
        dist.MatrixNormal,
        1.0 * np.arange(6).reshape(3, 2),
        np.array([[1.0, 0, 0], [0.3, 0.36, 0], [0.4, 0.49, 4]]),
        np.array([[1.0, 0], [0.4, 1]]),
    ),
    T(
        dist.MatrixNormal,
        1.0 * np.arange(12).reshape((2, 3, 2)),
        np.array([[1.0, 0, 0], [0.3, 0.36, 0], [0.4, 0.49, 4]]) * np.ones((2, 3, 3)),
        np.array([[1.0, 0], [0.4, 0.5]]) * np.ones((2, 2, 2)),
    ),
    T(
        dist.MatrixNormal,
        1.0 * np.arange(36).reshape((2, 3, 3, 2)),
        np.identity(3),
        np.identity(2),
    ),
    T(dist.MultivariateNormal, 0.0, np.array([[1.0, 0.5], [0.5, 1.0]]), None, None),
    T(
        dist.MultivariateNormal,
        np.array([1.0, 3.0]),
        None,
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        None,
    ),
    T(
        dist.MultivariateNormal,
        np.array([1.0, 3.0]),
        None,
        np.array([[[1.0, 0.5], [0.5, 1.0]]]),
        None,
    ),
    T(
        dist.MultivariateNormal,
        np.array([2.0]),
        None,
        None,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.MultivariateNormal,
        np.arange(6, dtype=np.float32).reshape((3, 2)),
        None,
        None,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    ),
    T(
        dist.MultivariateNormal,
        0.0,
        None,
        np.broadcast_to(np.identity(3), (2, 3, 3)),
        None,
    ),
    T(
        dist.CAR,
        1.2,
        np.array([-0.2, 0.3]),
        0.1,
        np.array(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        ),
    ),
    T(
        dist.CAR,
        np.array([0.0, 1.0, 3.0, 4.0]),
        0.1,
        np.array([0.3, 0.7]),
        np.array(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        ),
    ),
    T(
        _SparseCAR,
        np.array([[0.0, 1.0, 3.0, 4.0], [2.0, -1.0, -3.0, 2.0]]),
        0.0,
        0.1,
        np.array(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        ),
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        0.0,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        np.array([1.0, 3.0]),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        np.array([1.0, 3.0]),
        np.array([[[1.0, 0.0], [0.5, 1.0]]]),
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        np.array([3.0]),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.SkewMultivariateStudentT,
        15.0,
        0.0,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
        np.array([2.0, -1.0]),
    ),
    T(
        dist.SkewMultivariateStudentT,
        np.array([12.0, 15.0, 18.0, 20.0]),
        np.ones(3),
        np.broadcast_to(np.identity(3), (2, 1, 3, 3)),
        np.arange(12, dtype=np.float32).reshape((4, 3)) - 5.0,
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        np.arange(6, dtype=np.float32).reshape((3, 2)),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.MultivariateStudentT,
        15.0,
        np.ones(3),
        np.broadcast_to(np.identity(3), (2, 3, 3)),
    ),
    T(
        dist.MultivariateStudentT,
        np.array(7.0),
        np.array([1.0, 3.0]),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.MultivariateStudentT,
        np.arange(20, 22, dtype=jnp.float32),
        np.ones(3),
        np.broadcast_to(np.identity(3), (2, 3, 3)),
    ),
    T(
        dist.MultivariateStudentT,
        np.arange(20, 26, dtype=jnp.float32).reshape((3, 2)),
        np.ones(2),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.SkewMultivariateNormal,
        np.arange(6, dtype=np.float32).reshape((3, 2)),
        np.array([[1.0, 0.0], [0.5, 1.0]]),
        np.array([[2.0, -1.0], [0.0, 0.0], [-4.0, 3.0]]),
    ),
    T(
        dist.SkewMultivariateNormal,
        np.ones(3),
        np.broadcast_to(np.identity(3), (2, 1, 3, 3)),
        np.arange(12, dtype=np.float32).reshape((4, 3)) - 5.0,
    ),
    T(
        dist.LowRankMultivariateNormal,
        np.zeros(2),
        np.array([[1.0], [0.0]]),
        np.array([1.0, 1.0]),
    ),
    T(
        dist.LowRankMultivariateNormal,
        np.arange(6, dtype=np.float32).reshape((2, 3)),
        np.arange(6, dtype=np.float32).reshape((3, 2)),
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
    ),
    T(
        dist.LowRankMultivariateNormal,
        np.zeros(2),
        np.array([[[1.0], [0.0]], [[0.5], [1.0]]]),
        np.array([1.0, 1.0]),
    ),
    T(dist.Normal, 0.0, 1.0),
    T(dist.Normal, 1.0, np.array([1.0, 2.0])),
    T(dist.Normal, np.array([0.0, 1.0]), np.array([[1.0], [2.0]])),
    T(dist.Pareto, 1.0, 2.0),
    T(dist.Pareto, np.array([1.0, 0.5]), np.array([0.3, 2.0])),
    T(dist.Pareto, np.array([[1.0], [3.0]]), np.array([1.0, 0.5])),
    T(dist.RelaxedBernoulliLogits, 2.0, -10.0),
    T(dist.RelaxedBernoulliLogits, np.array([1.0, 3.0]), np.array([3.0, 8.0])),
    T(dist.SoftLaplace, 1.0, 1.0),
    T(dist.SoftLaplace, np.array([-1.0, 50.0]), np.array([4.0, 100.0])),
    T(dist.SoftLaplace, np.array([-1.0, 50.0]), 4.0),
    T(dist.SoftLaplace, 1.0, np.array([0.5, 2.0])),
    T(dist.StudentT, 1.0, 1.0, 0.5),
    T(dist.StudentT, 2.0, np.array([1.0, 2.0]), 2.0),
    T(dist.StudentT, np.array([3.0, 5.0]), np.array([[1.0], [2.0]]), 2.0),
    T(_TruncatedCauchy, 0.0, 1.0, -1.0, None),
    T(_TruncatedCauchy, 0.0, np.array([1.0, 2.0]), 1.0, None),
    T(
        _TruncatedCauchy,
        np.array([0.0, 1.0]),
        np.array([[1.0], [2.0]]),
        np.array([-2.0, 2.0]),
        None,
    ),
    T(_TruncatedCauchy, 0.0, 1.0, None, 1.0),
    T(_TruncatedCauchy, 0.0, 1.0, -1.0, 1.0),
    T(_TruncatedNormal, 0.0, 1.0, -1.0, None),
    T(_TruncatedNormal, -1.0, np.array([1.0, 2.0]), 1.0, None),
    T(
        _TruncatedNormal,
        np.array([0.0, 1.0]),
        np.array([[1.0], [2.0]]),
        np.array([-2.0, 2.0]),
        None,
    ),
    T(_TruncatedNormal, -1.0, 2.0, 1.0, 5.0),
    T(_TruncatedNormal, np.array([-1.0, 4.0]), 2.0, None, 5.0),
    T(_TruncatedNormal, -1.0, np.array([2.0, 3.0]), 1.0, None),
    T(_TruncatedNormal, -1.0, 2.0, np.array([-6.0, 4.0]), np.array([-4.0, 6.0])),
    T(
        _TruncatedNormal,
        np.array([0.0, 1.0]),
        np.array([[1.0], [2.0]]),
        None,
        np.array([-2.0, 2.0]),
    ),
    # Infinite bounds (gh-2282): an absent side, also mixed within a batch.
    T(_TruncatedNormal, 1.0, 2.0, -np.inf, None),
    T(_TruncatedNormal, 1.0, 2.0, None, np.inf),
    T(_TruncatedNormal, 0.3, 1.2, -np.inf, 2.0),
    T(_TruncatedNormal, -1.0, 2.0, 1.0, np.inf),
    T(_TruncatedNormal, 0.0, 1.0, np.array([-np.inf, 0.5]), 2.0),
    T(_TruncatedCauchy, 0.0, 1.0, -np.inf, 1.0),
    T(dist.TwoSidedTruncatedDistribution, dist.Laplace(0.0, 1.0), -2.0, 3.0),
    T(_TruncatedGamma, 2.0, 1.0, 0.5, 3.0),
    T(_TruncatedGamma, 0.7, 2.0, 0.2, None),
    T(_TruncatedGamma, 3.0, 1.5, None, 4.0),
    T(_TruncatedGamma, np.array([1.5, 2.5]), 1.0, 0.5, 3.0),
    T(_TruncatedGamma, 2.0, np.array([[1.0], [2.0]]), np.array([0.3, 0.6]), 5.0),
    T(dist.TwoSidedTruncatedGamma, dist.Gamma(2.0, 1.0), 0.5, 3.0),
    T(dist.LeftTruncatedGamma, dist.Gamma(2.0, 1.0), 1.0),
    T(dist.RightTruncatedGamma, dist.Gamma(2.0, 1.0), 3.0),
    T(dist.Uniform, 0.0, 2.0),
    T(dist.Uniform, 1.0, np.array([2.0, 3.0])),
    T(dist.Uniform, np.array([0.0, 0.0]), np.array([[2.0], [3.0]])),
    T(dist.Weibull, 0.2, 1.1),
    T(dist.Weibull, 2.8, np.array([2.0, 2.0])),
    T(dist.Weibull, 1.8, np.array([[1.0, 1.0], [2.0, 2.0]])),
    T(dist.Wishart, 3, 2 * np.eye(2) + 0.1, None, None),
    T(
        dist.Wishart,
        3.0,
        None,
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        None,
    ),
    T(
        dist.Wishart,
        np.array([4.0, 5.0]),
        None,
        np.array([[[1.0, 0.5], [0.5, 1.0]]]),
        None,
    ),
    T(
        dist.Wishart,
        np.array([3.0]),
        None,
        None,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.Wishart,
        np.arange(3, 9, dtype=np.float32).reshape((3, 2)),
        None,
        None,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    ),
    T(
        dist.Wishart,
        9.0,
        None,
        np.broadcast_to(np.identity(3), (2, 3, 3)),
        None,
    ),
    T(dist.WishartCholesky, 3, 2 * np.eye(2) + 0.1, None, None),
    T(
        dist.WishartCholesky,
        3.0,
        None,
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        None,
    ),
    T(
        dist.WishartCholesky,
        np.array([4.0, 5.0]),
        None,
        np.array([[[1.0, 0.5], [0.5, 1.0]]]),
        None,
    ),
    T(
        dist.WishartCholesky,
        np.array([3.0]),
        None,
        None,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.WishartCholesky,
        np.arange(3, 9, dtype=np.float32).reshape((3, 2)),
        None,
        None,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    ),
    T(
        dist.WishartCholesky,
        9.0,
        None,
        np.broadcast_to(np.identity(3), (2, 3, 3)),
        None,
    ),
    # InverseWishart tests: concentration must be > p - 1 (for p=2, need conc > 1)
    # Using concentration > p + 1 to ensure mean exists
    T(dist.InverseWishart, 5, 2 * np.eye(2) + 0.1, None, None),
    T(
        dist.InverseWishart,
        5.0,
        None,
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        None,
    ),
    T(
        dist.InverseWishart,
        np.array([6.0, 7.0]),
        None,
        np.array([[[1.0, 0.5], [0.5, 1.0]]]),
        None,
    ),
    T(
        dist.InverseWishart,
        np.array([5.0]),
        None,
        None,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.InverseWishart,
        np.arange(5, 11, dtype=np.float32).reshape((3, 2)),
        None,
        None,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    ),
    T(
        dist.InverseWishart,
        9.0,
        None,
        np.broadcast_to(np.identity(3), (2, 3, 3)),
        None,
    ),
    T(dist.InverseWishartCholesky, 5, 2 * np.eye(2) + 0.1, None, None),
    T(
        dist.InverseWishartCholesky,
        5.0,
        None,
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        None,
    ),
    T(
        dist.InverseWishartCholesky,
        np.array([6.0, 7.0]),
        None,
        np.array([[[1.0, 0.5], [0.5, 1.0]]]),
        None,
    ),
    T(
        dist.InverseWishartCholesky,
        np.array([5.0]),
        None,
        None,
        np.array([[1.0, 0.0], [0.5, 1.0]]),
    ),
    T(
        dist.InverseWishartCholesky,
        np.arange(5, 11, dtype=np.float32).reshape((3, 2)),
        None,
        None,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    ),
    T(
        dist.InverseWishartCholesky,
        9.0,
        None,
        np.broadcast_to(np.identity(3), (2, 3, 3)),
        None,
    ),
    T(dist.ZeroSumNormal, 1.0, (5,)),
    T(dist.ZeroSumNormal, np.array([2.0]), (5,)),
    T(dist.ZeroSumNormal, 1.0, (4, 5)),
    T(
        _GaussianMixture,
        np.ones(3) / 3.0,
        np.array([0.0, 7.7, 2.1]),
        np.array([4.2, 7.7, 2.1]),
    ),
    T(
        _Gaussian2DMixture,
        np.array([0.2, 0.5, 0.3]),
        np.array([[-1.2, 1.5], [2.0, 2.0], [-1, 4.0]]),  # Mean
        np.array(
            [
                [
                    [0.1, -0.2],
                    [-0.2, 1.0],
                ],
                [
                    [0.75, 0.0],
                    [0.0, 0.75],
                ],
                [
                    [1.0, 0.5],
                    [0.5, 0.27],
                ],
            ]
        ),  # Covariance
    ),
    T(
        _GeneralMixture,
        np.array([0.2, 0.3, 0.5]),
        np.array([0.0, 7.7, 2.1]),
        np.array([4.2, 1.7, 2.1]),
    ),
    T(
        _General2DMixture,
        np.array([0.2, 0.5, 0.3]),
        np.array([[-1.2, 1.5], [2.0, 2.0], [-1, 4.0]]),  # Mean
        np.array(
            [
                [
                    [0.1, -0.2],
                    [-0.2, 1.0],
                ],
                [
                    [0.75, 0.0],
                    [0.0, 0.75],
                ],
                [
                    [1.0, 0.5],
                    [0.5, 0.27],
                ],
            ]
        ),  # Covariance
    ),
    T(dist.LowerTruncatedPowerLaw, -np.pi, np.array([2.0, 5.0, 10.0, 50.0])),
    T(dist.DoublyTruncatedPowerLaw, -1.0, 1.0, 2.0),
    T(dist.DoublyTruncatedPowerLaw, np.pi, 5.0, 50.0),
    T(dist.DoublyTruncatedPowerLaw, -1.0, 5.0, 50.0),
    T(dist.DoublyTruncatedPowerLaw, np.pi, 1.0, 2.0),
    T(dist.Levy, 0.0, 1.0),
    T(dist.Levy, 0.0, np.array([1.0, 2.0, 10.0])),
    T(dist.Levy, np.array([1.0, 2.0, 10.0]), np.pi),
    T(dist.Dagum, 1.0, 1.0, 1.0),
    T(dist.Dagum, 3.0, 4.0, 5.0),
    T(dist.Dagum, 2.0, np.array([1.0, 2.0, 10.0]), 4.0),
    T(dist.Dagum, 2.0, 3.0, np.array([0.5, 2.0, 1.0])),
    T(dist.Dagum, np.array([5.0, 2.0, 10.0]), 3.0, 5.0),
    T(dist.HurdleGamma, 0.35, 2.0, 1.0),
    T(
        dist.HurdleGamma,
        np.array([0.2, 0.5, 0.7]),
        np.array([1.5, 2.0, 3.0]),
        np.array([1.0, 0.8, 1.2]),
    ),
    T(dist.HurdleLogNormal, 0.45, 0.0, 1.0),
    T(
        dist.HurdleLogNormal,
        np.array([0.1, 0.5, 0.8]),
        np.array([0.0, 0.5, -0.3]),
        np.array([1.0, 0.8, 1.2]),
    ),
]

DIRECTIONAL = [
    T(dist.VonMises, 2.0, 10.0),
    T(dist.VonMises, 2.0, np.array([150.0, 10.0])),
    T(dist.VonMises, np.array([1 / 3 * np.pi, -1.0]), np.array([20.0, 30.0])),
    pytest.param(
        *T(
            dist.SineBivariateVonMises,
            0.0,
            0.0,
            5.0,
            6.0,
            2.0,
        ),
        marks=pytest.mark.skipif("CI" in os.environ, reason="reduce time for CI"),
    ),
    T(
        dist.SineBivariateVonMises,
        3.003,
        -1.343,
        5.0,
        6.0,
        2.0,
    ),
    pytest.param(
        *T(
            dist.SineBivariateVonMises,
            -1.232,
            -1.3430,
            3.4,
            2.0,
            1.0,
        ),
        marks=pytest.mark.skipif("CI" in os.environ, reason="reduce time for CI"),
    ),
    pytest.param(
        *T(
            dist.SineBivariateVonMises,
            np.array([math.pi - 0.2, 1.0]),
            np.array([0.0, 1.0]),
            np.array([5.0, 5.0]),
            np.array([7.0, 0.5]),
            None,
            np.array([0.5, 0.1]),
        ),
        marks=pytest.mark.skipif("CI" in os.environ, reason="reduce time for CI"),
    ),
    T(dist.ProjectedNormal, np.array([0.0, 0.0])),
    T(dist.ProjectedNormal, np.array([[2.0, 3.0]])),
    T(dist.ProjectedNormal, np.array([0.0, 0.0, 0.0])),
    T(dist.ProjectedNormal, np.array([[-1.0, 2.0, 3.0]])),
    T(SineSkewedUniform, np.array([-math.pi / 4, 0.1])),
    T(SineSkewedVonMises, np.array([0.342355])),
    T(SineSkewedVonMisesBatched, np.array([[0.342355, -0.0001], [0.91, 0.09]])),
]

DISCRETE = [
    T(dist.BetaBinomial, 2.0, 5.0, 10),
    T(
        dist.BetaBinomial,
        np.array([2.0, 4.0]),
        np.array([5.0, 3.0]),
        np.array([10, 12]),
    ),
    T(dist.BetaNegativeBinomial, 2.0, 5.0, 10),
    T(
        dist.BetaNegativeBinomial,
        np.array([2.0, 4.0]),
        np.array([5.0, 3.0]),
        np.array([5, 10]),
    ),
    T(dist.BernoulliProbs, 0.2),
    T(dist.BernoulliProbs, np.array([0.2, 0.7])),
    T(dist.BernoulliLogits, np.array([-1.0, 3.0])),
    T(dist.BernoulliLogits, np.array([-np.inf, np.inf])),
    T(dist.BinomialProbs, np.array([0.2, 0.7]), np.array([10, 2])),
    T(dist.BinomialProbs, np.array([0.2, 0.7]), np.array([5, 8])),
    T(dist.BinomialLogits, np.array([-1.0, 3.0]), np.array([5, 8])),
    T(dist.BinomialLogits, np.array([-np.inf, 1.0, np.inf]), np.array([5, 8, 3])),
    T(dist.CategoricalProbs, np.array([1.0])),
    T(dist.CategoricalProbs, np.array([0.1, 0.5, 0.4])),
    T(dist.CategoricalProbs, np.array([[0.1, 0.5, 0.4], [0.4, 0.4, 0.2]])),
    T(dist.CategoricalLogits, np.array([-5.0])),
    T(dist.CategoricalLogits, np.array([1.0, 2.0, -2.0])),
    T(dist.CategoricalLogits, np.array([[-1, 2.0, 3.0], [3.0, -4.0, -2.0]])),
    T(dist.CategoricalLogits, np.array([-np.inf, 2.0, 0.0])),
    T(dist.Delta, 1),
    T(dist.Delta, np.array([0.0, 2.0])),
    T(dist.Delta, np.array([0.0, 2.0]), np.array([-2.0, -4.0])),
    T(dist.DirichletMultinomial, np.array([1.0, 2.0, 3.9]), 10),
    T(dist.DirichletMultinomial, np.array([0.2, 0.7, 1.1]), np.array([5, 5])),
    T(dist.GammaPoisson, 2.0, 2.0),
    T(dist.GammaPoisson, np.array([6.0, 2]), np.array([2.0, 8.0])),
    T(dist.GeometricProbs, 0.2),
    T(dist.GeometricProbs, np.array([0.2, 0.7])),
    T(dist.GeometricLogits, np.array([-1.0, 3.0])),
    T(_LeftCensoredPoisson, 1.0, 0),
    T(_LeftCensoredPoisson, 1.0, 1),
    T(_RightCensoredPoisson, 1.0, 0),
    T(_RightCensoredPoisson, 1.0, 1),
    T(_IntervalCensoredPoisson, 3, 0, 0),
    T(_IntervalCensoredPoisson, 3, 0, 1),
    T(_IntervalCensoredPoisson, 3, 1, 0),
    T(_IntervalCensoredPoisson, 3, 1, 0),
    T(dist.MultinomialProbs, np.array([0.2, 0.7, 0.1]), 10),
    T(dist.MultinomialProbs, np.array([0.2, 0.7, 0.1]), np.array([5, 8])),
    T(dist.MultinomialLogits, np.array([-1.0, 3.0]), np.array([[5], [8]])),
    T(dist.MultinomialLogits, np.array([-np.inf, 1.0, 0.0]), 5),
    T(dist.NegativeBinomialProbs, 10, 0.2),
    T(dist.NegativeBinomialProbs, 10, np.array([0.2, 0.6])),
    T(dist.NegativeBinomialProbs, np.array([4.2, 10.7, 2.1]), 0.2),
    T(
        dist.NegativeBinomialProbs,
        np.array([4.2, 10.7, 2.1]),
        np.array([0.2, 0.6, 0.5]),
    ),
    T(dist.NegativeBinomialLogits, 10, -2.1),
    T(dist.NegativeBinomialLogits, 10, np.array([-5.2, 2.1])),
    T(dist.NegativeBinomialLogits, np.array([4.2, 10.7, 2.1]), -5.2),
    T(
        dist.NegativeBinomialLogits,
        np.array([4.2, 7.7, 2.1]),
        np.array([4.2, 0.7, 2.1]),
    ),
    T(dist.NegativeBinomialLogits, np.array([4.2, 10.7]), -np.inf),
    T(dist.NegativeBinomial2, 0.3, 10),
    T(dist.NegativeBinomial2, np.array([10.2, 7, 31]), 10),
    T(dist.NegativeBinomial2, np.array([10.2, 7, 31]), np.array([10.2, 20.7, 2.1])),
    T(dist.OrderedLogistic, -2, np.array([-10.0, 4.0, 9.0])),
    T(dist.OrderedLogistic, np.array([-4, 3, 4, 5]), np.array([-1.5])),
    T(dist.DiscreteUniform, -2, np.array([-1.0, 4.0, 9.0])),
    T(dist.DiscreteUniform, np.array([-4, 3, 4, 5]), np.array([6])),
    T(dist.Poisson, 2.0),
    T(dist.Poisson, np.array([2.0, 3.0, 5.0])),
    T(dist.Poisson, np.array([0.0, 1.0])),
    T(SparsePoisson, 2.0),
    T(SparsePoisson, np.array([2.0, 3.0, 5.0])),
    T(SparsePoisson, 2),
    T(SparsePoisson, np.array([0.0, 1.0])),
    T(dist.ZeroInflatedPoisson, 0.6, 2.0),
    T(dist.ZeroInflatedPoisson, np.array([0.2, 0.7, 0.3]), np.array([2.0, 3.0, 5.0])),
    T(ZeroInflatedPoissonLogits, 2.0, 3.0),
    T(
        ZeroInflatedPoissonLogits,
        np.array([0.2, 4.0, 0.3]),
        np.array([2.0, -3.0, 5.0]),
    ),
    T(ZeroInflatedPoissonLogits, np.array([2.0, 3.0]), np.array([-np.inf, np.inf])),
    T(dist.HurdlePoisson, 0.6, 2.0),
    T(dist.HurdlePoisson, np.array([0.2, 0.7, 0.3]), np.array([2.0, 3.0, 5.0])),
]

BASE = [
    T(lambda *args: dist.Normal(*args).to_event(2), np.arange(24).reshape(3, 4, 2)),
    T(lambda *args: dist.Normal(*args).expand((3, 4, 7)), np.arange(7)),
    T(
        lambda *args: dist.Normal(*args).to_event(2).expand((7, 3)),
        np.arange(24).reshape(3, 4, 2),
    ),
]


def _is_batched_multivariate(jax_dist):
    return len(jax_dist.event_shape) > 0 and len(jax_dist.batch_shape) > 0


def gen_values_within_bounds(constraint, size, key=None):
    key = random.key(11) if key is None else key
    eps = 1e-6

    if constraint is constraints.boolean:
        return random.bernoulli(key, shape=size)
    elif isinstance(constraint, constraints.greater_than):
        if np.all(np.isinf(constraint.lower_bound)):  # (-inf, inf]
            return random.normal(key, size)
        return jnp.exp(random.normal(key, size)) + constraint.lower_bound + eps
    elif isinstance(constraint, constraints.less_than):
        if np.all(np.isinf(constraint.upper_bound)):  # [-inf, inf)
            return random.normal(key, size)
        return constraint.upper_bound - jnp.exp(random.normal(key, size)) - eps
    elif isinstance(constraint, constraints.integer_interval):
        lower_bound = jnp.broadcast_to(constraint.lower_bound, size)
        upper_bound = jnp.broadcast_to(constraint.upper_bound, size)
        return random.randint(key, size, lower_bound, upper_bound + 1)
    elif isinstance(constraint, constraints.integer_greater_than):
        return constraint.lower_bound + random.poisson(key, np.array(5), shape=size)
    elif isinstance(constraint, constraints.interval):
        lower_bound = jnp.broadcast_to(constraint.lower_bound, size)
        upper_bound = jnp.broadcast_to(constraint.upper_bound, size)
        return random.uniform(key, size, minval=lower_bound, maxval=upper_bound)
    elif constraint in (
        constraints.real,
        constraints.real_vector,
        constraints.extended_real,
        constraints.softmax_logits,
    ):
        return random.normal(key, size)
    elif constraint is constraints.simplex:
        return osp.dirichlet.rvs(alpha=jnp.ones((size[-1],)), size=size[:-1])
    elif isinstance(constraint, constraints.multinomial):
        n = size[-1]
        return multinomial(
            key, p=jnp.ones((n,)) / n, n=constraint.upper_bound, shape=size[:-1]
        )
    elif constraint is constraints.corr_cholesky:
        return signed_stick_breaking_tril(
            random.uniform(
                key, size[:-2] + (size[-1] * (size[-1] - 1) // 2,), minval=-1, maxval=1
            )
        )
    elif constraint is constraints.corr_matrix:
        cholesky = signed_stick_breaking_tril(
            random.uniform(
                key, size[:-2] + (size[-1] * (size[-1] - 1) // 2,), minval=-1, maxval=1
            )
        )
        return jnp.matmul(cholesky, jnp.swapaxes(cholesky, -2, -1))
    elif constraint is constraints.lower_cholesky:
        return jnp.tril(random.uniform(key, size))
    elif constraint is constraints.positive_definite:
        x = random.normal(key, size)
        return jnp.matmul(x, jnp.swapaxes(x, -2, -1))
    elif constraint is constraints.ordered_vector:
        x = jnp.cumsum(random.exponential(key, size), -1)
        return x - random.normal(key, size[:-1] + (1,))
    elif isinstance(constraint, constraints.independent):
        return gen_values_within_bounds(constraint.base_constraint, size, key)
    elif constraint is constraints.sphere:
        x = random.normal(key, size)
        return x / jnp.linalg.norm(x, axis=-1)
    elif constraint is constraints.l1_ball:
        key1, key2 = random.split(key)
        sign = random.bernoulli(key1)
        bounds = [0, (-1) ** sign * 0.5]
        return random.uniform(key, size, float, *sorted(bounds))
    elif isinstance(constraint, constraints.zero_sum):
        x = random.normal(key, size)
        zero_sum_axes = tuple(i for i in range(-constraint.event_dim, 0))
        for axis in zero_sum_axes:
            x -= x.mean(axis)
        return x
    elif constraint is constraints.positive_definite_circulant_vector:
        return jnp.fft.irfft(random.gamma(key, 10, size) / 10, n=size[-1])
    else:
        raise NotImplementedError("{} not implemented.".format(constraint))


def gen_values_outside_bounds(constraint, size, key=None):
    key = random.key(11) if key is None else key
    if constraint is constraints.boolean:
        return random.bernoulli(key, shape=size) - 2
    elif isinstance(constraint, constraints.greater_than):
        return constraint.lower_bound - jnp.exp(random.normal(key, size))
    elif isinstance(constraint, constraints.less_than):
        return constraint.upper_bound + jnp.exp(random.normal(key, size))
    elif isinstance(constraint, constraints.integer_interval):
        lower_bound = jnp.broadcast_to(constraint.lower_bound, size)
        return random.randint(key, size, lower_bound - 1, lower_bound)
    elif isinstance(constraint, constraints.integer_greater_than):
        return constraint.lower_bound - random.poisson(key, np.array(5), shape=size)
    elif isinstance(constraint, constraints.interval):
        upper_bound = jnp.broadcast_to(constraint.upper_bound, size)
        return random.uniform(key, size, minval=upper_bound, maxval=upper_bound + 1.0)
    elif constraint in (
        constraints.real,
        constraints.real_vector,
        constraints.extended_real,
        constraints.softmax_logits,
    ):
        return lax.full(size, np.nan)
    elif constraint is constraints.simplex:
        return osp.dirichlet.rvs(alpha=jnp.ones((size[-1],)), size=size[:-1]) + 1e-2
    elif isinstance(constraint, constraints.multinomial):
        n = size[-1]
        return (
            multinomial(
                key, p=jnp.ones((n,)) / n, n=constraint.upper_bound, shape=size[:-1]
            )
            + 1
        )
    elif constraint is constraints.corr_cholesky:
        return (
            signed_stick_breaking_tril(
                random.uniform(
                    key,
                    size[:-2] + (size[-1] * (size[-1] - 1) // 2,),
                    minval=-1,
                    maxval=1,
                )
            )
            + 1e-2
        )
    elif constraint is constraints.corr_matrix:
        cholesky = 1e-2 + signed_stick_breaking_tril(
            random.uniform(
                key, size[:-2] + (size[-1] * (size[-1] - 1) // 2,), minval=-1, maxval=1
            )
        )
        return jnp.matmul(cholesky, jnp.swapaxes(cholesky, -2, -1))
    elif constraint is constraints.lower_cholesky:
        return random.uniform(key, size)
    elif constraint is constraints.positive_definite:
        return random.normal(key, size)
    elif constraint is constraints.ordered_vector:
        x = jnp.cumsum(random.exponential(key, size), -1)
        return x[..., ::-1]
    elif isinstance(constraint, constraints.independent):
        return gen_values_outside_bounds(constraint.base_constraint, size, key)
    elif constraint is constraints.sphere:
        x = random.normal(key, size)
        x = x / jnp.linalg.norm(x, axis=-1, keepdims=True)
        return 2 * x
    elif constraint is constraints.l1_ball:
        key1, key2 = random.split(key)
        sign = random.bernoulli(key1)
        bounds = [(-1) ** sign * 1.1, (-1) ** sign * 2]
        return random.uniform(key, size, float, *sorted(bounds))
    elif isinstance(constraint, constraints.zero_sum):
        x = random.normal(key, size)
        return x
    elif constraint is constraints.positive_definite_circulant_vector:
        return random.normal(key, size)
    else:
        raise NotImplementedError("{} not implemented.".format(constraint))


@pytest.mark.parametrize(
    "jax_dist_cls, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_dist_shape(jax_dist_cls, sp_dist, params, prepend_shape):
    jax_dist = jax_dist_cls(*params)
    rng_key = random.key(0)
    expected_shape = prepend_shape + jax_dist.batch_shape + jax_dist.event_shape
    samples = jax_dist.sample(key=rng_key, sample_shape=prepend_shape)
    if jax_dist_cls is not dist.Delta:
        assert isinstance(samples, jnp.ndarray)
    if isinstance(jax_dist, dist.IntervalCensoredDistribution):
        # interval censored distributions take interval (lo-hi) input but return univarite samples
        expected_shape = expected_shape[:-1]
    assert jnp.shape(samples) == expected_shape
    if (
        sp_dist
        and not _is_batched_multivariate(jax_dist)
        and not isinstance(jax_dist, dist.MultivariateStudentT)
    ):
        sp_dist = sp_dist(*params)
        size = prepend_shape + jax_dist.batch_shape
        # The scipy implementation of the Wishart distribution cannot handle an empty
        # tuple as the sample size so we replace it by `1` which generates a single
        # sample without any sample shape.
        if isinstance(jax_dist, dist.Wishart):
            size = size or 1
        sp_samples = sp_dist.rvs(size=size)
        assert jnp.shape(sp_samples) == expected_shape
    elif (
        sp_dist
        and not _is_batched_multivariate(jax_dist)
        and isinstance(jax_dist, dist.MultivariateStudentT)
    ):
        sp_dist = sp_dist(*params)
        size_ = prepend_shape + jax_dist.batch_shape
        size = (1) if size_ == () else size_
        try:
            sp_samples = sp_dist.rvs(size=size)
        except ValueError:
            pytest.skip("scipy multivariate t doesn't support size with > 1 element")
        assert jnp.shape(sp_samples) == expected_shape
    if isinstance(
        jax_dist,
        (
            dist.MultivariateNormal,
            dist.MultivariateStudentT,
            dist.LowRankMultivariateNormal,
        ),
    ):
        assert jax_dist.covariance_matrix.ndim == len(jax_dist.batch_shape) + 2
        assert_allclose(
            jax_dist.precision_matrix,
            jnp.linalg.inv(jax_dist.covariance_matrix),
            rtol=1e-5 if isinstance(jax_dist, dist.LowRankMultivariateNormal) else 1e-6,
        )


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_infer_shapes(jax_dist, sp_dist, params):
    shapes = []
    for param in params:
        if param is None:
            shapes.append(None)
            continue
        shape = getattr(param, "shape", ())
        if callable(shape):
            shape = shape()
        shapes.append(shape)
    jax_dist = jax_dist(*params)
    try:
        expected_batch_shape, expected_event_shape = type(jax_dist).infer_shapes(
            *shapes
        )
    except NotImplementedError:
        pytest.skip(f"{type(jax_dist).__name__}.infer_shapes() is not implemented")
    assert jax_dist.batch_shape == expected_batch_shape
    assert jax_dist.event_shape == expected_event_shape


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_has_rsample(jax_dist, sp_dist, params):
    jax_dist = jax_dist(*params)
    masked_dist = jax_dist.mask(False)
    indept_dist = jax_dist.expand_by([2]).to_event(1)
    transf_dist = dist.TransformedDistribution(jax_dist, biject_to(constraints.real))
    assert masked_dist.has_rsample == jax_dist.has_rsample
    assert indept_dist.has_rsample == jax_dist.has_rsample
    assert transf_dist.has_rsample == jax_dist.has_rsample

    if jax_dist.has_rsample:
        assert isinstance(jax_dist, dist.Delta) or not jax_dist.is_discrete
        if isinstance(jax_dist, dist.TransformedDistribution):
            assert jax_dist.base_dist.has_rsample
        else:
            assert set(jax_dist.arg_constraints) == set(jax_dist.reparametrized_params)
        jax_dist.rsample(random.key(0))
        if isinstance(jax_dist, dist.Normal):
            masked_dist.rsample(random.key(0))
            indept_dist.rsample(random.key(0))
            transf_dist.rsample(random.key(0))
    else:
        with pytest.raises(NotImplementedError):
            jax_dist.rsample(random.key(0))
        if isinstance(jax_dist, dist.BernoulliProbs):
            with pytest.raises(NotImplementedError):
                masked_dist.rsample(random.key(0))
            with pytest.raises(NotImplementedError):
                indept_dist.rsample(random.key(0))
            with pytest.raises(NotImplementedError):
                transf_dist.rsample(random.key(0))


@pytest.mark.parametrize(
    "jax_dist_cls, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_args_attributes(jax_dist_cls, sp_dist, params):
    jax_dist = jax_dist_cls(*params)
    for constraint in jax_dist.arg_constraints.values():
        if jax_dist_cls != dist.Delta:
            constraint.event_dim
        constraint.is_discrete


@pytest.mark.parametrize("batch_shape", [(), (4,), (3, 2)])
def test_unit(batch_shape):
    log_factor = random.normal(random.key(0), batch_shape)
    d = dist.Unit(log_factor=log_factor)
    x = d.sample(random.key(1))
    assert x.shape == batch_shape + (0,)
    assert (d.log_prob(x) == log_factor).all()


@pytest.mark.parametrize("jax_dist, sp_dist, params", CONTINUOUS)
def test_sample_gradient(jax_dist, sp_dist, params):
    # we have pathwise gradient for gamma sampler
    gamma_derived_params = {
        "Gamma": ["concentration"],
        "Beta": ["concentration1", "concentration0"],
        "BetaProportion": ["mean", "concentration"],
        "Chi2": ["df"],
        "Dirichlet": ["concentration"],
        "InverseGamma": ["concentration"],
        "LKJ": ["concentration"],
        "LKJCholesky": ["concentration"],
        "StudentT": ["df"],
        "SkewMultivariateStudentT": ["df"],
    }.get(jax_dist.__name__, [])

    if (
        jax_dist in [dist.DoublyTruncatedPowerLaw, dist.Dagum]
        and jnp.result_type(float) == jnp.float32
    ):
        pytest.skip(f"{jax_dist.__name__} is tested with x64 only.")

    dist_args = [
        p
        for p in (
            inspect.getfullargspec(jax_dist.__init__)[0][1:]
            if inspect.isclass(jax_dist)
            # account the the case jax_dist is a function
            else inspect.getfullargspec(jax_dist)[0]
        )
    ]
    params_dict = dict(zip(dist_args[: len(params)], params))

    jax_class = type(jax_dist(**params_dict))
    reparametrized_params = [
        p for p in jax_class.reparametrized_params if p not in gamma_derived_params
    ]
    if not reparametrized_params:
        pytest.skip("{} not reparametrized.".format(jax_class.__name__))

    nonrepara_params_dict = {
        k: v for k, v in params_dict.items() if k not in reparametrized_params
    }
    repara_params = tuple(
        v for k, v in params_dict.items() if k in reparametrized_params
    )

    rng_key = random.key(0)

    def fn(args):
        args_dict = dict(zip(reparametrized_params, args))
        return jnp.sum(
            jax_dist(**args_dict, **nonrepara_params_dict).sample(key=rng_key)
        )

    actual_grad = jax.grad(fn)(repara_params)
    assert len(actual_grad) == len(repara_params)

    eps = 1e-3
    for i in range(len(repara_params)):
        if repara_params[i] is None:
            continue
        args_lhs = [p if j != i else p - eps for j, p in enumerate(repara_params)]
        args_rhs = [p if j != i else p + eps for j, p in enumerate(repara_params)]
        # the finite-difference reference perturbs parameters off their
        # constraint manifold (e.g. scale_tril, simplex probs), so disable
        # validation here; jax.grad above traces and is unaffected.
        with numpyro.validation_enabled(False):
            fn_lhs = fn(args_lhs)
            fn_rhs = fn(args_rhs)
        # finite diff approximation
        expected_grad = (fn_rhs - fn_lhs) / (2.0 * eps)
        assert jnp.shape(actual_grad[i]) == jnp.shape(repara_params[i])
        assert_allclose(jnp.sum(actual_grad[i]), expected_grad, rtol=0.02, atol=0.03)


@pytest.mark.parametrize(
    "jax_dist, params",
    [
        (dist.Gamma, (1.0,)),
        (dist.Gamma, (0.1,)),
        (dist.Gamma, (10.0,)),
        (dist.Chi2, (1.0,)),
        (dist.Beta, (1.0, 1.0)),
        (dist.StudentT, (5.0, 2.0, 4.0)),
    ],
)
def test_pathwise_gradient(jax_dist, params):
    rng_key = random.key(0)
    N = 1000000

    def f(params):
        z = jax_dist(*params).sample(key=rng_key, sample_shape=(N,))
        return (z + z**2).mean(0)

    def g(params):
        d = jax_dist(*params)
        return d.mean + d.variance + d.mean**2

    actual_grad = grad(f)(params)
    expected_grad = grad(g)(params)
    assert_allclose(actual_grad, expected_grad, rtol=0.005)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_jit_log_likelihood(jax_dist, sp_dist, params):
    if jax_dist.__name__ in (
        "EulerMaruyama",
        "GaussianRandomWalk",
        "GaussianStateSpace",
        "_ImproperWrapper",
        "LKJ",
        "LKJCholesky",
        "_SparseCAR",
        "ZeroSumNormal",
    ):
        pytest.xfail(reason="non-jittable params")

    rng_key = random.key(0)
    samples = jax_dist(*params).sample(key=rng_key, sample_shape=(2, 3))

    def log_likelihood(*params):
        return jax_dist(*params).log_prob(samples)

    expected = log_likelihood(*params)
    actual = jax.jit(log_likelihood)(*params)
    assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
@pytest.mark.parametrize("jit", [False, True])
def test_log_prob(jax_dist, sp_dist, params, prepend_shape, jit):
    jit_fn = _identity if not jit else jax.jit
    jax_dist = jax_dist(*params)
    truncated_dists = (
        dist.LeftTruncatedDistribution,
        dist.RightTruncatedDistribution,
        dist.TwoSidedTruncatedDistribution,
    )
    skips_before_jit = (
        not isinstance(jax_dist, truncated_dists)
        if sp_dist is None
        else _is_batched_multivariate(jax_dist)
        or bool(jax_dist.event_shape and prepend_shape)
    )
    if jit and skips_before_jit:
        pytest.skip("skipped before `jit` is used: same as the jit=False case")

    rng_key = random.key(0)
    samples = jax_dist.sample(key=rng_key, sample_shape=prepend_shape)
    if isinstance(jax_dist, dist.IntervalCensoredDistribution):
        # IntervalCensoredDistribution takes interval (lo-hi) input but return univarite samples
        samples = jnp.stack([samples, samples + 0.1], axis=-1)
    assert jax_dist.log_prob(samples).shape == prepend_shape + jax_dist.batch_shape
    if sp_dist is None:
        if isinstance(jax_dist, truncated_dists):
            if isinstance(params[0], dist.Distribution):
                # new api
                loc, scale, low, high = (
                    params[0].loc,
                    params[0].scale,
                    params[1],
                    params[2],
                )
            else:
                # old api
                loc, scale, low, high = params
            if low is None:
                low = -np.inf
            if high is None:
                high = np.inf
            sp_dist = get_sp_dist(type(jax_dist.base_dist))(loc, scale)
            expected = sp_dist.logpdf(samples) - jnp.log(
                sp_dist.cdf(high) - sp_dist.cdf(low)
            )
            assert_allclose(jit_fn(jax_dist.log_prob)(samples), expected, atol=1e-5)
            return
        pytest.skip("no corresponding scipy distn.")
    if _is_batched_multivariate(jax_dist):
        pytest.skip("batching not allowed in multivariate distns.")
    if jax_dist.event_shape and prepend_shape:
        # >>> d = sp.dirichlet([1.1, 1.1])
        # >>> samples = d.rvs(size=(2,))
        # >>> d.logpdf(samples)
        # ValueError: The input vector 'x' must lie within the normal simplex ...
        pytest.skip("batched samples cannot be scored by multivariate distributions.")
    sp_dist = sp_dist(*params)
    try:
        expected = sp_dist.logpdf(samples)
    except AttributeError:
        expected = sp_dist.logpmf(samples)
    except ValueError as e:
        # precision issue: jnp.sum(x / jnp.sum(x)) = 0.99999994 != 1
        if "The input vector 'x' must lie within the normal simplex." in str(e):
            samples = jax.device_get(samples).astype("float64")
            samples = samples / samples.sum(axis=-1, keepdims=True)
            expected = sp_dist.logpdf(samples)
        else:
            raise e
    assert_allclose(jit_fn(jax_dist.log_prob)(samples), expected, atol=1e-5)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_entropy_scipy(jax_dist, sp_dist, params):
    jax_dist = jax_dist(*params)

    try:
        actual = jax_dist.entropy()
    except NotImplementedError:
        pytest.skip(reason=f"distribution {jax_dist} does not implement `entropy`")
    if _is_batched_multivariate(jax_dist):
        pytest.skip("batching not allowed in multivariate distns.")
    if sp_dist is None:
        pytest.skip(reason="no corresponding scipy distribution")

    sp_dist = sp_dist(*params)
    expected = sp_dist.entropy()
    assert_allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL + BASE
)
def test_entropy_samples(jax_dist, sp_dist, params):
    jax_dist = jax_dist(*params)

    try:
        actual = jax_dist.entropy()
    except NotImplementedError:
        pytest.skip(reason=f"distribution {jax_dist} does not implement `entropy`")
    assert jnp.shape(actual) == jax_dist.batch_shape

    samples = jax_dist.sample(jax.random.key(8), (1000,))
    neg_log_probs = -jax_dist.log_prob(samples)
    mean = neg_log_probs.mean(axis=0)
    neg_log_probs_std = neg_log_probs.std(axis=0)
    safe_neg_log_probs_std = jnp.where(
        jnp.equal(neg_log_probs_std, 0.0),
        jnp.finfo(jnp.result_type(float)).tiny,
        neg_log_probs_std,
    )
    stderr = safe_neg_log_probs_std / jnp.sqrt(neg_log_probs.shape[-1] - 1)
    z = (actual - mean) / stderr

    # Check the z-score is small or that all values are close. This happens, for
    # example, for uniform distributions with constant log prob and hence zero stderr.
    assert (jnp.abs(z) < 5).all() or jnp.allclose(actual, neg_log_probs, atol=1e-5)


def test_entropy_categorical():
    # There is no scipy mapping for categorical distributions, but the multinomial with
    # one trial has the same entropy--which we check here.
    logits = jax.random.normal(jax.random.key(9), (7,))
    probs = _to_probs_multinom(logits)
    sp_dist = osp.multinomial(1, probs)
    for jax_dist in [dist.CategoricalLogits(logits), dist.CategoricalProbs(probs)]:
        assert_allclose(jax_dist.entropy(), sp_dist.entropy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "make_dist",
    [dist.CategoricalProbs, lambda probs: dist.CategoricalLogits(jnp.log(probs))],
    ids=["probs", "logits"],
)
def test_entropy_categorical_zero_probability(make_dist):
    # A zero-probability category contributes nothing to the entropy because
    # 0 * log(0) = 0 by convention, as scipy.stats.entropy implements it; in logit
    # space that category is a -inf logit (gh-2282).
    probs = jnp.array([0.25, 0.0, 0.75])
    assert_allclose(
        make_dist(probs).entropy(), osp.entropy(probs), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("alpha", [-1.0, -1.5, 0.0])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("batched_high", [False, True])
def test_doubly_truncated_power_law_cdf_high_gradient(alpha, jit, batched_high):
    low = jnp.array([0.5, 1.0, 1.5])
    value = jnp.array([2.0, 3.0, 4.0])
    high = jnp.array([5.0, 8.0, 9.0]) if batched_high else jnp.array(8.0)

    def fn(high):
        return dist.DoublyTruncatedPowerLaw(alpha, low, high).cdf(value).sum()

    actual_grad = jax.grad(fn)
    if jit:
        actual_grad = jax.jit(actual_grad)
    eps = 1e-3
    perturbations = jnp.eye(high.size).reshape((-1,) + high.shape) * eps
    expected_grad = jax.vmap(lambda delta: fn(high + delta) - fn(high - delta))(
        perturbations
    ).reshape(high.shape) / (2 * eps)
    assert_allclose(actual_grad(high), expected_grad, rtol=3e-3, atol=1e-4)


@pytest.mark.parametrize("alpha", [-0.5, 0.0, 0.7, 2.0])
def test_doubly_truncated_power_law_zero_low(alpha):
    high = 5.0
    value = np.array([0.0, 1.0, 2.0, 5.0])
    d = dist.DoublyTruncatedPowerLaw(alpha, 0.0, high)
    assert_allclose(d.cdf(value), (value / high) ** (1.0 + alpha), rtol=1e-6)

    def fn(value, alpha, high):
        return dist.DoublyTruncatedPowerLaw(alpha, 0.0, high).cdf(value)

    inside = 2.0
    grads = jax.grad(fn, argnums=(0, 1, 2))(inside, alpha, high)
    ratio = inside / high
    expected = (
        (1.0 + alpha) * inside**alpha / high ** (1.0 + alpha),
        ratio ** (1.0 + alpha) * np.log(ratio),
        -(1.0 + alpha) * ratio ** (1.0 + alpha) / high,
    )
    assert_allclose(grads, expected, rtol=1e-5)

    # the alpha gradient of log_prob was also NaN at low = 0
    log_prob_grad = jax.grad(
        lambda a: dist.DoublyTruncatedPowerLaw(a, 0.0, high).log_prob(inside)
    )(alpha)
    assert_allclose(
        log_prob_grad, np.log(inside) + 1.0 / (1.0 + alpha) - np.log(high), rtol=1e-5
    )

    # icdf (and hence sample) at low = 0
    q = 0.4
    expected_icdf = high * q ** (1.0 / (1.0 + alpha))
    assert_allclose(d.icdf(q), expected_icdf, rtol=1e-6)
    sample = d.sample(random.key(0), (10,))
    assert np.all((sample >= 0.0) & (sample <= high))
    icdf_grad = jax.grad(lambda a: dist.DoublyTruncatedPowerLaw(a, 0.0, high).icdf(q))(
        alpha
    )
    assert_allclose(
        icdf_grad, -np.log(q) / (1.0 + alpha) ** 2 * expected_icdf, rtol=1e-5
    )

    # second derivatives in alpha at low = 0, as used by AutoLaplaceApproximation
    def hessian(method, value):
        return jax.hessian(
            lambda a: getattr(dist.DoublyTruncatedPowerLaw(a, 0.0, high), method)(value)
        )(alpha)

    one_more_alpha = 1.0 + alpha
    assert_allclose(hessian("log_prob", inside), -1.0 / one_more_alpha**2, rtol=1e-4)
    assert_allclose(
        hessian("cdf", inside), ratio**one_more_alpha * np.log(ratio) ** 2, rtol=1e-4
    )
    assert_allclose(
        hessian("icdf", q),
        expected_icdf
        * (2.0 * np.log(q) / one_more_alpha**3 + np.log(q) ** 2 / one_more_alpha**4),
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "alpha, low", [(-1.0, 1.0), (-1.5, 1.0), (0.7, 1.0), (-0.5, 0.0)]
)
@pytest.mark.parametrize("value", [-1.0, 0.0, 0.5, 6.0])
def test_doubly_truncated_power_law_cdf_gradient_outside_support(alpha, low, value):
    high = 5.0
    if low <= value <= high:
        pytest.skip("value is inside the support")

    def fn(value, alpha, low, high):
        return dist.DoublyTruncatedPowerLaw(alpha, low, high).cdf(value)

    assert fn(value, alpha, low, high) == (value > high)
    grads = jax.grad(fn, argnums=(0, 1, 2, 3))(value, alpha, low, high)
    assert_allclose(grads, np.zeros(4))


def test_categorical_logits_issue_reproducer():
    # Verbatim from gh-2282: a list with a -inf logit is a zero-probability category.
    d = dist.CategoricalLogits(logits=[-float("inf"), 0.0])
    assert (d.sample(random.key(0), (20,)) == 1).all()
    assert_allclose(d.log_prob(jnp.array([0, 1])), [-jnp.inf, 0.0])
    assert_allclose(d.probs, [0.0, 1.0])


@pytest.mark.parametrize(
    "fn, param",
    [
        (lambda x: dist.BernoulliLogits(x).entropy().sum(), [-np.inf, 0.5, np.inf]),
        (lambda x: dist.CategoricalLogits(x).entropy(), [-np.inf, 0.5, 1.0]),
        (lambda x: dist.NegativeBinomialLogits(3.0, x).mean, -np.inf),
        (lambda x: dist.NegativeBinomialLogits(3.0, x).variance, -np.inf),
        (
            lambda low: dist.TruncatedNormal(
                0.0, 1.0, low=low, high=2.0
            ).variance.sum(),
            [-np.inf, 0.5],
        ),
    ],
    ids=[
        "BernoulliLogits.entropy",
        "CategoricalLogits.entropy",
        "NegativeBinomialLogits.mean",
        "NegativeBinomialLogits.variance",
        "TruncatedNormal.variance",
    ],
)
def test_gradient_finite_at_infinite_parameter(fn, param):
    # Each site multiplies a vanishing probability by a diverging term; the operand,
    # not the result, is sanitized so that the gradient stays finite too (gh-2282).
    assert jnp.isfinite(jax.grad(fn)(jnp.array(param))).all()


def test_mixture_log_prob():
    gmm = dist.MixtureSameFamily(
        dist.Categorical(logits=np.zeros(2)), dist.Normal(0, 1).expand([2])
    )
    actual = gmm.log_prob(0.0)
    expected = dist.Normal(0, 1).log_prob(0.0)
    assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params",
    # TODO: add more complete pattern for Discrete.cdf
    CONTINUOUS + [T(dist.Poisson, 2.0), T(dist.Poisson, np.array([2.0, 3.0, 5.0]))],
)
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_cdf_and_icdf(jax_dist, sp_dist, params):
    d = jax_dist(*params)
    if d.event_dim > 0:
        pytest.skip("skip testing cdf/icdf methods of multivariate distributions")
    samples = d.sample(key=random.key(0), sample_shape=(100,))
    quantiles = random.uniform(random.key(1), (100,) + d.shape())
    try:
        rtol = (
            2e-3
            if jax_dist
            in (
                _TruncatedCauchy,
                _TruncatedNormal,
                _TruncatedGamma,
                dist.Gamma,
                dist.LeftTruncatedGamma,
                dist.LogNormal,
                dist.RightTruncatedGamma,
                dist.StudentT,
                dist.TwoSidedTruncatedGamma,
            )
            else 1e-5
        )
        if d.shape() == () and not d.is_discrete:
            assert_allclose(
                jax.vmap(jax.grad(d.cdf))(samples),
                jnp.exp(d.log_prob(samples)),
                atol=1e-5,
                rtol=rtol,
            )
            assert_allclose(
                jax.vmap(jax.grad(d.icdf))(quantiles),
                jnp.exp(-d.log_prob(d.icdf(quantiles))),
                atol=1e-5,
                rtol=rtol,
            )
        assert_allclose(d.cdf(d.icdf(quantiles)), quantiles, atol=1e-5, rtol=1e-5)
        assert_allclose(d.icdf(d.cdf(samples)), samples, atol=1e-5, rtol=rtol)
    except NotImplementedError:
        pytest.skip("cdf/icdf not implemented")

    # test against scipy
    if not sp_dist:
        pytest.skip("no corresponding scipy distn.")
    sp_dist = sp_dist(*params)
    try:
        actual_cdf = d.cdf(samples)
        expected_cdf = sp_dist.cdf(samples)
        assert_allclose(actual_cdf, expected_cdf, atol=1e-5, rtol=1e-5)
        actual_icdf = d.icdf(quantiles)
        expected_icdf = sp_dist.ppf(quantiles)
        assert_allclose(actual_icdf, expected_icdf, atol=1e-4, rtol=1e-4)
    except NotImplementedError:
        pytest.skip("cdf/icdf not implemented")


@pytest.mark.parametrize("low, high", [(2, 7), (-3, 4), (5, 5)])
def test_discrete_uniform_icdf(low, high):
    d = dist.DiscreteUniform(low, high)
    support = np.arange(low, high + 1)
    # include the exact levels k / n, where q * n can round up past k
    quantiles = np.concatenate(
        [np.linspace(0.01, 1.0, 100), np.arange(1, len(support) + 1) / len(support)]
    )
    actual = d.icdf(quantiles)
    assert_allclose(actual, osp.randint(low, high + 1).ppf(quantiles))
    assert np.all(np.isin(actual, support))
    assert_allclose(d.icdf(d.cdf(support)), support)


@pytest.mark.parametrize(
    "probs",
    [0.0, 0.3, 1.0, np.array([0.0, 0.2, 0.5, 0.9, 1.0])],
    ids=["0.0", "0.3", "1.0", "batch"],
)
@pytest.mark.parametrize("parametrization", ["probs", "logits"])
def test_bernoulli_cdf_icdf(parametrization, probs):
    if parametrization == "probs":
        d = dist.BernoulliProbs(probs)
    else:
        d = dist.BernoulliLogits(scipy.special.logit(probs))
    sp_dist = osp.bernoulli(probs)
    batch_dims = (1,) * np.ndim(probs)

    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]).reshape((-1,) + batch_dims)
    assert_allclose(d.cdf(x), sp_dist.cdf(x), rtol=1e-5)
    # levels away from the jump at P(X = 0)
    quantiles = np.linspace(0.005, 0.995, 100).reshape((-1,) + batch_dims)
    assert_array_equal(d.icdf(quantiles), sp_dist.ppf(quantiles))

    # the level P(X = 0) itself is the largest one mapped to 0
    prob_zero = np.asarray(d.cdf(0.0))
    assert_array_equal(d.icdf(prob_zero), 0.0)
    above = np.where(
        prob_zero > 0, np.nextafter(prob_zero, 2), np.finfo(prob_zero.dtype).tiny
    )
    assert_array_equal(d.icdf(above), 1.0)

    support = np.stack([np.zeros(np.shape(probs)), np.ones(np.shape(probs))])
    pmf = np.stack([1 - np.asarray(probs), np.asarray(probs)])
    roundtrip = d.icdf(d.cdf(support))
    assert_array_equal(np.where(pmf > 0, roundtrip, support), support)

    assert np.isnan(d.cdf(np.nan)).all()
    assert np.isnan(d.icdf(np.nan)).all()


@pytest.mark.parametrize("logits", [20.0, 30.0, 50.0])
def test_bernoulli_logits_cdf_icdf_saturated(logits):
    # 1 - expit(logits) rounds to 0 here, so P(X = 0) must come from expit(-logits)
    d = dist.BernoulliLogits(logits)
    prob_zero = scipy.special.expit(-logits)
    assert_allclose(d.cdf(0.0), prob_zero, rtol=1e-5)
    assert_array_equal(d.icdf(np.array([0.5, 2.0]) * prob_zero), [0.0, 1.0])


@pytest.mark.parametrize(
    "jax_dist, params, ppf",
    [
        (dist.Cauchy, (1.0, 2.0), osp.cauchy(1.0, 2.0).ppf),
        (
            dist.SoftLaplace,
            (1.0, 2.0),
            lambda q: 1.0 + 2.0 * np.log(np.tan(np.pi * q / 2)),
        ),
    ],
)
def test_tan_icdf_tails(jax_dist, params, ppf):
    # tan is evaluated close to pi / 2 in the tails unless the icdf is rewritten, which
    # loses precision in float32 and flips the sign of the result at q = 0 and q = 1
    d = jax_dist(*params)
    quantiles = np.array(
        [1e-7, 1e-5, 0.3, 0.5, 0.7, 1 - 1e-5, 1 - 1e-7], dtype=np.float32
    )
    assert_allclose(d.icdf(quantiles), ppf(quantiles.astype(np.float64)), rtol=1e-5)
    assert_allclose(d.cdf(d.icdf(quantiles)), quantiles, rtol=1e-5)
    assert_array_equal(d.icdf(np.array([0.0, 1.0])), [-np.inf, np.inf])


def test_half_cauchy_icdf_bounds():
    assert_array_equal(dist.HalfCauchy(2.0).icdf(np.array([0.0, 1.0])), [0.0, np.inf])


@pytest.mark.parametrize("jax_dist, sp_dist, params", CONTINUOUS + DISCRETE)
def test_independent_shape(jax_dist, sp_dist, params):
    d = jax_dist(*params)
    batch_shape, event_shape = d.batch_shape, d.event_shape
    shape = batch_shape + event_shape
    for i in range(len(batch_shape)):
        indep = dist.Independent(d, reinterpreted_batch_ndims=i)
        sample = indep.sample(random.key(0))
        event_boundary = len(shape) - len(event_shape) - i
        assert indep.batch_shape == shape[:event_boundary]
        assert indep.event_shape == shape[event_boundary:]
        assert jnp.shape(indep.log_prob(sample)) == shape[:event_boundary]


def _tril_cholesky_to_tril_corr(x):
    w = vec_to_tril_matrix(x, diagonal=-1)
    diag = jnp.sqrt(1 - jnp.sum(w**2, axis=-1))
    cholesky = w + jnp.expand_dims(diag, axis=-1) * jnp.identity(w.shape[-1])
    corr = jnp.matmul(cholesky, cholesky.T)
    return matrix_to_tril_vec(corr, diagonal=-1)


@pytest.mark.parametrize("dimension", [2, 3, 5])
def test_log_prob_LKJCholesky_uniform(dimension):
    # When concentration=1, the distribution of correlation matrices is uniform.
    # We will test that fact here.
    d = dist.LKJCholesky(dimension=dimension, concentration=1)
    N = 5
    corr_log_prob = []
    for i in range(N):
        sample = d.sample(random.key(i))
        log_prob = d.log_prob(sample)
        sample_tril = matrix_to_tril_vec(sample, diagonal=-1)
        cholesky_to_corr_jac = np.linalg.slogdet(
            jax.jacobian(_tril_cholesky_to_tril_corr)(sample_tril)
        )[1]
        corr_log_prob.append(log_prob - cholesky_to_corr_jac)

    corr_log_prob = np.array(corr_log_prob)
    # test if they are constant
    assert_allclose(
        corr_log_prob,
        jnp.broadcast_to(corr_log_prob[0], corr_log_prob.shape),
        rtol=1e-6,
    )

    if dimension == 2:
        # when concentration = 1, LKJ gives a uniform distribution over correlation matrix,
        # hence for the case dimension = 2,
        # density of a correlation matrix will be Uniform(-1, 1) = 0.5.
        # In addition, jacobian of the transformation from cholesky -> corr is 1 (hence its
        # log value is 0) because the off-diagonal lower triangular element does not change
        # in the transform.
        # So target_log_prob = log(0.5)
        assert_allclose(corr_log_prob[0], jnp.log(0.5), rtol=1e-6)


@pytest.mark.parametrize("dimension", [2, 3, 5])
@pytest.mark.parametrize("concentration", [0.6, 2.2])
def test_log_prob_LKJCholesky(dimension, concentration):
    # We will test against the fact that LKJCorrCholesky can be seen as a
    # TransformedDistribution with base distribution is a distribution of partial
    # correlations in C-vine method (modulo an affine transform to change domain from (0, 1)
    # to (1, 0)) and transform is a signed stick-breaking process.
    d = dist.LKJCholesky(dimension, concentration, sample_method="cvine")

    beta_sample = d._beta.sample(random.key(0))
    beta_log_prob = jnp.sum(d._beta.log_prob(beta_sample))
    partial_correlation = 2 * beta_sample - 1
    affine_logdet = beta_sample.shape[-1] * jnp.log(2)
    sample = signed_stick_breaking_tril(partial_correlation)

    # compute signed stick breaking logdet
    inv_tanh = lambda t: jnp.log((1 + t) / (1 - t)) / 2  # noqa: E731
    inv_tanh_logdet = jnp.sum(jnp.log(vmap(grad(inv_tanh))(partial_correlation)))
    unconstrained = inv_tanh(partial_correlation)
    corr_cholesky_logdet = biject_to(constraints.corr_cholesky).log_abs_det_jacobian(
        unconstrained, sample
    )
    signed_stick_breaking_logdet = corr_cholesky_logdet + inv_tanh_logdet

    actual_log_prob = d.log_prob(sample)
    expected_log_prob = beta_log_prob - affine_logdet - signed_stick_breaking_logdet
    assert_allclose(actual_log_prob, expected_log_prob, rtol=2e-5)

    assert_allclose(jax.jit(d.log_prob)(sample), d.log_prob(sample), atol=2e-6)


def test_zero_inflated_logits_probs_agree():
    concentration = np.exp(np.random.normal(1))
    rate = np.exp(np.random.normal(1))
    d = dist.GammaPoisson(concentration, rate)
    gate_logits = np.random.normal(0)
    gate_probs = expit(gate_logits)
    zi_logits = dist.ZeroInflatedDistribution(d, gate_logits=gate_logits)
    zi_probs = dist.ZeroInflatedDistribution(d, gate=gate_probs)
    sample = np.random.randint(0, 20, (1000, 100))
    # Algebraically identical, so only float32 rounding differs; the default rtol
    # of 1e-7 is below float32 epsilon.
    assert_allclose(zi_probs.log_prob(sample), zi_logits.log_prob(sample), rtol=1e-6)


@pytest.mark.parametrize(
    "logits_dist, probs_dist",
    [
        (
            lambda: dist.NegativeBinomialLogits(3.0, -jnp.inf),
            lambda: dist.NegativeBinomialProbs(3.0, 0.0),
        ),
        (
            lambda: dist.ZeroInflatedLogits(dist.Poisson(2.0), -jnp.inf),
            lambda: dist.ZeroInflatedProbs(dist.Poisson(2.0), 0.0),
        ),
        (
            lambda: dist.ZeroInflatedLogits(dist.Poisson(2.0), jnp.inf),
            lambda: dist.ZeroInflatedProbs(dist.Poisson(2.0), 1.0),
        ),
        (
            lambda: dist.HurdleLogits(dist.Poisson(2.0), -jnp.inf),
            lambda: dist.HurdleProbs(dist.Poisson(2.0), 0.0),
        ),
        (
            lambda: dist.HurdleLogits(dist.Poisson(2.0), jnp.inf),
            lambda: dist.HurdleProbs(dist.Poisson(2.0), 1.0),
        ),
    ],
    ids=[
        "NegativeBinomial",
        "ZI_gate_0",
        "ZI_gate_1",
        "Hurdle_gate_0",
        "Hurdle_gate_1",
    ],
)
def test_logits_match_probs_at_endpoint(logits_dist, probs_dist):
    # An infinite logit is the p = 0 or p = 1 endpoint, which the probs
    # parameterization already accepts; the two must agree there (gh-2282).
    value = jnp.array([0.0, 1.0, 3.0])
    assert_allclose(
        logits_dist().log_prob(value), probs_dist().log_prob(value), atol=1e-6
    )


@pytest.mark.parametrize(
    "make_dist, message",
    [
        (
            lambda: dist.NegativeBinomialLogits(3.0, jnp.inf),  # Gamma rate 0
            "NegativeBinomialLogits distribution got invalid logits",
        ),
        (
            lambda: dist.GeometricLogits(-jnp.inf),  # p = 0: no finite count has mass
            "GeometricLogits distribution got invalid logits",
        ),
        (
            lambda: dist.TruncatedNormal(1.0, 2.0, low=jnp.inf),  # empty support
            "LeftTruncatedDistribution distribution got invalid low",
        ),
        (
            lambda: dist.TruncatedNormal(1.0, 2.0, high=-jnp.inf),
            "RightTruncatedDistribution distribution got invalid high",
        ),
    ],
    ids=[
        "NegativeBinomialLogits",
        "GeometricLogits",
        "Truncated_low",
        "Truncated_high",
    ],
)
def test_improper_infinite_parameter_rejected(make_dist, message):
    # Only the infinity with a well-defined limit is admitted; the other leaves the
    # distribution without a normalizer and must fail the distribution's own check.
    with pytest.raises(ValueError, match=message):
        make_dist()


@pytest.mark.parametrize("rate", [0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0])
def test_ZIP_log_prob(rate):
    # if gate is 0 ZIP is Poisson
    zip_ = dist.ZeroInflatedPoisson(0.0, rate)
    pois = dist.Poisson(rate)
    s = zip_.sample(random.key(0), (20,))
    zip_prob = zip_.log_prob(s)
    pois_prob = pois.log_prob(s)
    assert_allclose(zip_prob, pois_prob, rtol=1e-6)

    # if gate is 1 ZIP is Delta(0)
    zip_ = dist.ZeroInflatedPoisson(1.0, rate)
    delta = dist.Delta(0.0)
    s = np.array([0.0, 1.0])
    zip_prob = zip_.log_prob(s)
    delta_prob = delta.log_prob(s)
    assert_allclose(zip_prob, delta_prob, rtol=1e-6)


@pytest.mark.parametrize("total_count", [1, 10])
@pytest.mark.parametrize("shape", [(2, 3, 1)])
def test_beta_binomial_log_prob(total_count, shape):
    concentration0 = np.exp(np.random.normal(size=shape))
    concentration1 = np.exp(np.random.normal(size=shape))
    value = jnp.arange(1 + total_count)

    num_samples = 100000
    probs = np.random.beta(concentration1, concentration0, size=(num_samples,) + shape)
    log_probs = dist.Binomial(total_count, probs).log_prob(value)
    expected = logsumexp(log_probs, 0) - jnp.log(num_samples)

    actual = dist.BetaBinomial(concentration1, concentration0, total_count).log_prob(
        value
    )
    assert_allclose(actual, expected, rtol=0.02)


@pytest.mark.parametrize("n", [1, 10])
@pytest.mark.parametrize("shape", [(2, 3, 1)])
def test_beta_negative_binomial_log_prob(n, shape):
    concentration0 = 1 + np.exp(np.random.normal(size=shape))
    concentration1 = 1 + np.exp(np.random.normal(size=shape))
    value = jnp.arange(15)

    num_samples = 300000
    probs = np.random.beta(concentration1, concentration0, size=(num_samples,) + shape)
    # Use NegativeBinomialProbs: total_count=n (number of successes), probs=p
    log_probs = dist.NegativeBinomialProbs(n, probs).log_prob(value)
    expected = logsumexp(log_probs, 0) - jnp.log(num_samples)

    actual = dist.BetaNegativeBinomial(concentration1, concentration0, n).log_prob(
        value
    )
    assert_allclose(actual, expected, rtol=0.05)


@pytest.mark.parametrize("total_count", [1, 10])
@pytest.mark.parametrize("batch_shape", [(2, 3, 1)])
def test_dirichlet_multinomial_log_prob(total_count, batch_shape):
    event_shape = (3,)
    concentration = np.exp(np.random.normal(size=batch_shape + event_shape))
    # test on one-hots
    value = total_count * jnp.eye(event_shape[-1]).reshape(
        event_shape + (1,) * len(batch_shape) + event_shape
    )

    num_samples = 100000
    probs = dist.Dirichlet(concentration).sample(random.key(0), (num_samples, 1))
    log_probs = dist.Multinomial(total_count, probs).log_prob(value)
    expected = logsumexp(log_probs, 0) - jnp.log(num_samples)

    actual = dist.DirichletMultinomial(concentration, total_count).log_prob(value)
    assert_allclose(actual, expected, rtol=0.05)


@pytest.mark.parametrize("shape", [(2, 3, 1)])
def test_gamma_poisson_log_prob(shape):
    gamma_conc = np.exp(np.random.normal(size=shape))
    gamma_rate = np.exp(np.random.normal(size=shape))
    value = jnp.arange(15)

    num_samples = 300000
    poisson_rate = np.random.gamma(
        gamma_conc, 1 / gamma_rate, size=(num_samples,) + shape
    )
    log_probs = dist.Poisson(poisson_rate).log_prob(value)
    expected = logsumexp(log_probs, 0) - jnp.log(num_samples)
    actual = dist.GammaPoisson(gamma_conc, gamma_rate).log_prob(value)
    assert_allclose(actual, expected, rtol=0.05)


def test_gamma_poisson_cdf_real_thresholds():
    value = np.array([-np.inf, -0.5, 0.0, 0.5, 1.75, np.inf])
    actual = dist.GammaPoisson(2.0, 3.0).cdf(value)
    assert_allclose(actual, osp.nbinom.cdf(value, 2.0, 0.75), rtol=1e-5, atol=1e-7)
    # Differentiate the finite sums for P(X <= 0) and P(X <= 1) at rate=3.
    grad_cdf = jax.vmap(
        jax.grad(lambda r, x: dist.GammaPoisson(2.0, r).cdf(x)), (None, 0)
    )
    expected = np.array([0.0, 0.0, 3 / 32, 3 / 32, 9 / 128, 0.0])
    assert_allclose(grad_cdf(3.0, value), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "jax_dist", [dist.GammaPoisson, dist.NegativeBinomial2, dist.NegativeBinomialLogits]
)
@pytest.mark.parametrize("integer_values", [False, True])
def test_gamma_poisson_cdf_batched(jax_dist, integer_values):
    # rate=inf puts all mass at zero; NegativeBinomialLogits reaches it with logits=-inf.
    concentration = np.array([0.5, 2.0, 5.0])
    rate = np.array([0.25, 3.0, np.inf])
    conc, r = jnp.asarray(concentration), jnp.asarray(rate)
    if jax_dist is dist.GammaPoisson:
        d = jax_dist(conc, r)
    elif jax_dist is dist.NegativeBinomial2:
        d = jax_dist(conc / r, conc)
    else:
        d = jax_dist(conc, -jnp.log(r))
    if integer_values:
        value = np.array([-2, -1, 0, 1, 2, 7], dtype=np.int32)
    else:
        # Large finite thresholds are common as censoring bounds.
        big = np.finfo(np.float32).max
        value = np.array([-np.inf, -0.5, 0.0, 0.5, 1.75, 1e30, big, np.inf], np.float32)
    expected = osp.nbinom.cdf(value[:, None], concentration, 1 / (1 + 1 / rate))
    assert_allclose(d.cdf(value[:, None]), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "distribution_type",
    [
        "gamma_poisson",
        "negative_binomial_probs",
        "negative_binomial_factory",
        "negative_binomial_2",
    ],
)
def test_zero_mean_negative_binomial(distribution_type):
    if distribution_type == "gamma_poisson":
        distribution = dist.GammaPoisson(1.0, jnp.inf, validate_args=True)
    elif distribution_type == "negative_binomial_probs":
        distribution = dist.NegativeBinomialProbs(1.0, 0.0, validate_args=True)
    elif distribution_type == "negative_binomial_factory":
        distribution = dist.NegativeBinomial(1.0, probs=0.0, validate_args=True)
    else:
        distribution = dist.NegativeBinomial2(0.0, 1.0, validate_args=True)

    actual = distribution.log_prob(jnp.arange(2))
    expected = jnp.array([0.0, -jnp.inf])

    assert_allclose(actual, expected, atol=1e-6)
    assert_allclose(distribution.variance, 0.0)
    assert_allclose(distribution.cdf(jnp.arange(2)), 1.0)
    assert_array_equal(distribution.sample(random.key(0), (10,)), 0)


@pytest.mark.parametrize(
    "distribution_type",
    ["gamma_poisson", "negative_binomial_probs", "negative_binomial_2"],
)
def test_negative_binomial_log_prob_gradient(distribution_type):
    def log_prob(parameter):
        if distribution_type == "gamma_poisson":
            distribution = dist.GammaPoisson(10, parameter)
        elif distribution_type == "negative_binomial_probs":
            distribution = dist.NegativeBinomialProbs(10, parameter)
        else:
            distribution = dist.NegativeBinomial2(parameter, 10)
        return distribution.log_prob(0)

    parameter = {
        "gamma_poisson": 2.0,
        "negative_binomial_probs": 0.5,
        "negative_binomial_2": 2.0,
    }[distribution_type]
    expected_gradient = {
        "gamma_poisson": 10 / (2 * 3),
        "negative_binomial_probs": -10 / 0.5,
        "negative_binomial_2": -10 / 12,
    }[distribution_type]
    actual_gradient = jax.jit(jax.grad(log_prob))(parameter)
    assert_allclose(actual_gradient, expected_gradient, atol=1e-6)


def test_hurdle_negative_binomial_requires_positive_mean():
    with pytest.raises(ValueError, match="mean"):
        dist.HurdleNegativeBinomial2(0.4, 0.0, 1.0, validate_args=True)


def test_gamma_poisson_mixed_finite_and_infinite_rates():
    distribution = dist.GammaPoisson(
        jnp.ones(2), jnp.array([2.0, jnp.inf]), validate_args=True
    )

    assert_allclose(
        distribution.log_prob(jnp.zeros(2)),
        jnp.array([jnp.log(2 / 3), 0.0]),
        atol=1e-6,
    )
    assert_allclose(distribution.variance, jnp.array([0.75, 0.0]))
    assert_allclose(distribution.cdf(jnp.zeros(2)), jnp.array([2 / 3, 1.0]), atol=1e-6)


@pytest.mark.parametrize("conc", [6.5, 8.0, 20.0])
def test_inverse_wishart_variance(conc):
    # Off-diagonal entries differ from the diagonal pattern; compare against the
    # closed form in scipy rather than against Monte Carlo samples.
    scale = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, -0.3], [0.1, -0.3, 1.5]])
    iw = dist.InverseWishart(conc, scale_matrix=scale)
    expected = osp.invwishart(df=conc, scale=scale).var()
    assert_allclose(iw.variance, expected, rtol=1e-5)


def test_inverse_wishart_variance_undefined_below_threshold():
    scale = np.eye(2)
    conc = np.array([4.5, 5.0, 5.5])  # variance needs conc > p + 3 = 5
    variance = dist.InverseWishart(conc, scale_matrix=scale).variance
    assert jnp.isnan(variance[:2]).all()
    assert jnp.isfinite(variance[2]).all()


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_log_prob_gradient(jax_dist, sp_dist, params):
    if jax_dist in [dist.LKJ, dist.LKJCholesky]:
        pytest.skip("we have separated tests for LKJCholesky distribution")
    if jax_dist is _ImproperWrapper:
        pytest.skip("no param for ImproperUniform to test for log_prob gradient")
    if (
        jax_dist in [dist.DoublyTruncatedPowerLaw, dist.Dagum]
        and jnp.result_type(float) == jnp.float32
    ):
        pytest.skip(f"{jax_dist.__name__} is tested with x64 only.")
    if jax_dist is dist.Poisson and jnp.any(params[0] == 0):
        pytest.skip(
            "finite difference gradients for Poisson with zero rate not defined"
        )

    rng_key = random.key(0)
    value = jax_dist(*params).sample(rng_key)
    if isinstance(jax_dist(*params), dist.IntervalCensoredDistribution):
        # IntervalCensoredDistribution takes interval (lo-hi) input but returns univarite samples
        value = jnp.stack([value, value + 0.1], axis=-1)

    def fn(*args):
        return jnp.sum(jax_dist(*args).log_prob(value))

    eps = 1e-3
    atol = 0.01
    rtol = 0.05
    if jax_dist is dist.EulerMaruyama:
        atol = 0.064
    elif jax_dist is dist.NegativeBinomialLogits:
        atol = 0.013

    for i in range(len(params)):
        if jax_dist is dist.EulerMaruyama and i == 1:
            # skip taking grad w.r.t. sde_fn
            continue
        if jax_dist is _SparseCAR and i == 3:
            # skip taking grad w.r.t. adj_matrix
            continue
        if jax_dist is dist.ZeroSumNormal and i != 0:
            # skip taking grad w.r.t. event_shape
            continue
        if isinstance(
            params[i], dist.Distribution
        ):  # skip taking grad w.r.t. base_dist
            continue
        if params[i] is None or jnp.result_type(params[i]) in (jnp.int32, jnp.int64):
            continue
        actual_grad = jax.grad(fn, i)(*params)
        args_lhs = [p if j != i else p - eps for j, p in enumerate(params)]
        args_rhs = [p if j != i else p + eps for j, p in enumerate(params)]
        # the finite-difference reference perturbs parameters off their
        # constraint manifold (e.g. scale_tril, simplex probs), so disable
        # validation here; jax.grad above traces and is unaffected.
        with numpyro.validation_enabled(False):
            fn_lhs = fn(*args_lhs)
            fn_rhs = fn(*args_rhs)
        # finite diff approximation
        expected_grad = (fn_rhs - fn_lhs) / (2.0 * eps)
        assert jnp.shape(actual_grad) == jnp.shape(params[i])
        if i == 0 and jax_dist is dist.Delta:
            # grad w.r.t. `value` of Delta distribution will be 0
            # but numerical value will give nan (= inf - inf)
            expected_grad = 0.0
        assert_allclose(jnp.sum(actual_grad), expected_grad, rtol=rtol, atol=atol)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize(
    "method",
    [
        "sample",
        "log_prob",
        "mean",
        "variance",
        "entropy",
        "cdf",
        "icdf",
        "rsample",
        "sample_with_intermediates",
        "mode",
        "enumerate_support",
    ],
)
@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_output_is_array(jax_dist, sp_dist, params, method, jit, request):
    # Distribution methods should return jax arrays so that consumers can index,
    # reshape, and compare the result without tripping a type checker (``ArrayLike``
    # admits python/numpy scalars that are not indexable and have no ``.shape``).
    # Validation is disabled so the test is independent of global validation state.

    with dist.distribution.validation_enabled(False):
        d = jax_dist(*params)

        cls = d.__class__
        if (
            jit
            and method in {"rsample", "sample_with_intermediates"}
            and getattr(cls, method) is getattr(dist.Distribution, method)
        ):
            pytest.skip(f"base `{method}` only calls `sample`: same trace under jit")
        # Verify the correct annotation after unpacking.
        impl = getattr(cls, method)
        if isinstance(impl, property):
            impl = impl.fget
        while isinstance(impl, partial):
            impl = impl.func
        # Base/wrapper classes keep ``ArrayLike`` on the value-carrying methods so
        # that handlers can pass through non-jax values (e.g. ``Delta`` over a
        # numpy string array); concrete distributions return ``Array``.
        allowed = (
            (jax.Array, ArrayLike)
            if method in {"sample", "rsample", "log_prob", "sample_with_intermediates"}
            else (jax.Array,)
        )
        return_annotation = get_type_hints(impl).get("return")
        if method == "sample_with_intermediates":
            # ``tuple[<sample type>, list[...]]``: check the sample component.
            assert get_origin(return_annotation) is tuple
            return_annotation = get_args(return_annotation)[0]
        assert return_annotation in allowed, (
            f"{cls.__name__}.{method} ({impl.__code__.co_filename}:"
            f"{impl.__code__.co_firstlineno}) is annotated with {return_annotation}"
        )

        if method in {"sample", "rsample", "sample_with_intermediates"}:
            fn = lambda: getattr(d, method)(random.key(0))  # noqa: E731
        elif method in {"log_prob", "cdf"}:
            # IntervalCensoredDistribution takes an interval (lo, hi) as log_prob
            # input but returns univariate samples, so log_prob(sample) is not
            # well-formed for it (mirrors the special-casing in test_dist_shape).
            if isinstance(d, dist.IntervalCensoredDistribution):
                pytest.skip(
                    "log_prob(sample) is ill-formed for interval-censored dists"
                )
            value = d.sample(random.key(0))
            fn = lambda: getattr(d, method)(value)  # noqa: E731
        elif method == "icdf":
            fn = lambda: d.icdf(0.3)  # noqa: E731
        elif method == "entropy":
            fn = lambda: d.entropy()  # noqa: E731
        elif method in {"mean", "mode", "variance"}:
            fn = lambda: getattr(d, method)  # noqa: E731
        elif method == "enumerate_support":
            fn = lambda: d.enumerate_support()  # noqa: E731
        else:
            raise RuntimeError(method)
        try:
            out = jax.jit(fn)() if jit else fn()
        except NotImplementedError:
            pytest.skip(f"{cls.__name__}.{method} is not implemented")
    if (
        isinstance(d, dist.Delta)
        and method in {"sample", "rsample", "sample_with_intermediates"}
        and not jit
    ):
        # Delta.sample returns ``v`` untouched by design (a python scalar or numpy
        # array in this grid); under jit the output is always a jax array.
        return
    if method == "sample_with_intermediates":
        out, intermediates = out
        for leaf in jax.tree_util.tree_leaves(intermediates):
            assert isinstance(leaf, jax.Array), (
                f"{cls.__name__} intermediate {type(leaf)}"
            )
    assert isinstance(out, jax.Array), f"{cls.__name__}.{method} returned {type(out)}"


@pytest.mark.parametrize(
    "make_dist",
    [
        lambda: dist.CategoricalProbs(np.array([0.2, 0.3, 0.5])),
        lambda: dist.CategoricalLogits(np.array([0.1, -0.4, 1.2])),
        lambda: dist.MultinomialProbs(np.array([0.2, 0.3, 0.5]), total_count=4),
        lambda: dist.MultinomialLogits(np.array([0.1, -0.4, 1.2]), total_count=4),
        lambda: dist.ProjectedNormal(np.array([0.5, -1.0])),
        lambda: dist.GaussianCopula(
            dist.Normal(0.0, 1.0), correlation_matrix=np.eye(2)
        ),
        lambda: dist.Dirichlet(np.array([1.0, 2.0, 3.0])),
        lambda: dist.EulerMaruyama(
            np.array([0.0, 0.5, 1.0]),
            lambda x, t: (-x, jnp.ones_like(x)),
            dist.Normal(0.0, 1.0).expand((2,)).to_event(1),
        ),
        lambda: dist.GaussianStateSpace(3, np.eye(2), np.eye(2)),
        lambda: dist.MatrixNormal(np.zeros((2, 3)), np.eye(2), np.eye(3)),
        lambda: dist.CAR(
            np.zeros(3),
            0.5,
            np.array(1.0),
            np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        ),
        lambda: dist.LowRankMultivariateNormal(
            np.zeros(3), np.ones((3, 1)), np.ones(3)
        ),
    ],
    ids=[
        "CategoricalProbs",
        "CategoricalLogits",
        "MultinomialProbs",
        "MultinomialLogits",
        "ProjectedNormal",
        "GaussianCopula",
        "Dirichlet",
        "EulerMaruyama",
        "GaussianStateSpace",
        "MatrixNormal",
        "CAR",
        "LowRankMultivariateNormal",
    ],
)
def test_numpy_inputs_to_widened_constructors(make_dist):
    # Constructor parameters are annotated ``ArrayLike``; numpy inputs must work
    # without being coerced to jax arrays at construction time.
    d = make_dist()
    sample = d.sample(random.key(0))
    assert jnp.isfinite(d.log_prob(sample)).all()


def test_dense_car_without_scipy(monkeypatch):
    # scipy is not a dependency (jax >= 0.12.2 dropped it); dense CAR must not need it.
    monkeypatch.setitem(sys.modules, "scipy", None)
    adj = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    d = dist.CAR(np.zeros(3), 0.5, np.array(1.0), adj)
    assert jnp.isfinite(d.log_prob(d.sample(random.key(0))))


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
@pytest.mark.xfail(
    os.getenv("JAX_CHECK_TRACER_LEAKS") == "1",
    reason="Expected tracer leak for Gompertz: https://github.com/jax-ml/jax/issues/26972",
)
def test_mean_var(jax_dist, sp_dist, params):
    if jax_dist is _ImproperWrapper:
        pytest.skip("Improper distribution does not has mean/var implemented")
    if jax_dist is FoldedNormal:
        pytest.skip("Folded distribution does not has mean/var implemented")
    if jax_dist is dist.EulerMaruyama:
        pytest.skip("EulerMaruyama distribution does not has mean/var implemented")
    if jax_dist is dist.RelaxedBernoulliLogits:
        pytest.skip("RelaxedBernoulli distribution does not has mean/var implemented")
    if "SineSkewed" in jax_dist.__name__:
        pytest.skip("Skewed Distribution are not symmetric about location.")
    if jax_dist in (
        _LeftCensoredHalfNormal,
        _RightCensoredWeibull,
        _LeftCensoredNormal,
        _RightCensoredNormal,
        _LeftCensoredPoisson,
        _RightCensoredPoisson,
        _IntervalCensoredNormal,
        _IntervalCensoredWeibull,
        _IntervalCensoredPoisson,
        dist.LeftCensoredDistribution,
        dist.RightCensoredDistribution,
        dist.IntervalCensoredDistribution,
    ):
        pytest.skip("Censored distributions do not have mean/var implemented")
    if jax_dist is dist.ProjectedNormal:
        pytest.skip("Mean is defined in submanifold")
    if jax_dist is dist.InverseWishartCholesky:
        pytest.skip(
            "InverseWishartCholesky.mean is an approximation (Cholesky of mean matrix)"
        )
    if jax_dist is dist.InverseWishart:
        # Skip generic mean_var test; dedicated test_inverse_wishart_variance validates
        # the variance formula with appropriate df values and sample sizes
        pytest.skip(
            "InverseWishart variance tested in dedicated test_inverse_wishart_variance"
        )
    if jax_dist in [dist.LowerTruncatedPowerLaw, dist.DoublyTruncatedPowerLaw]:
        pytest.skip(
            f"{jax_dist.__name__} distribution does not has mean/var implemented"
        )
    if jax_dist in [dist.Dagum] and jnp.result_type(float) == jnp.float32:
        pytest.skip(f"{jax_dist.__name__} is tested with x64 only.")

    n = (
        20000
        if jax_dist in [dist.LKJ, dist.LKJCholesky, dist.SineBivariateVonMises]
        else 200000
    )
    d_jax = jax_dist(*params)

    # `mean` and `variance`, where implemented, must be arrays whose shape is exactly
    # `batch_shape + event_shape` -- the same contract `test_dist_shape` enforces for
    # samples. Checked uniformly here (not per scipy/family branch below) so every
    # distribution is held to it. Distributions without a closed-form moment raise
    # `NotImplementedError` and are skipped (e.g. CAR/Gompertz have no `variance`).
    expected_moment_shape = d_jax.batch_shape + d_jax.event_shape
    for moment in ("mean", "variance"):
        try:
            value = getattr(d_jax, moment)
        except NotImplementedError:
            continue
        assert jnp.shape(value) == expected_moment_shape, (
            f"{jax_dist.__name__}.{moment} has shape {jnp.shape(value)}, "
            f"expected batch_shape + event_shape = {expected_moment_shape}"
        )

    k = random.key(0)
    samples = d_jax.sample(k, sample_shape=(n,)).astype(np.float32)
    # check with suitable scipy implementation if available
    # note: VonMises is already tested below
    if (
        sp_dist
        and not _is_batched_multivariate(d_jax)
        and jax_dist
        not in [dist.VonMises, dist.MultivariateStudentT, dist.MatrixNormal]
    ):
        d_sp = sp_dist(*params)
        try:
            sp_mean = d_sp.mean()
        except TypeError:  # mvn does not have .mean() method
            sp_mean = d_sp.mean
        # for multivariate distns try .cov first
        if d_jax.event_shape:
            try:
                sp_var = jnp.diag(d_sp.cov())
            except TypeError:  # mvn does not have .cov() method
                sp_var = jnp.diag(d_sp.cov)
            except (AttributeError, ValueError):
                sp_var = d_sp.var()
        else:
            sp_var = d_sp.var()
        assert_allclose(d_jax.mean, sp_mean, rtol=0.01, atol=1e-7)
        if sp_var is not None:
            assert_allclose(d_jax.variance, sp_var, rtol=0.01, atol=1e-7)
        if jnp.all(jnp.isfinite(sp_mean)):
            assert_allclose(jnp.mean(samples, 0), d_jax.mean, rtol=0.05, atol=1e-2)
        if sp_var is not None and jnp.all(jnp.isfinite(sp_var)):
            assert_allclose(
                jnp.std(samples, 0), jnp.sqrt(d_jax.variance), rtol=0.06, atol=1e-2
            )
    elif jax_dist in [dist.LKJ, dist.LKJCholesky]:
        if jax_dist is dist.LKJCholesky:
            corr_samples = jnp.matmul(samples, jnp.swapaxes(samples, -2, -1))
        else:
            corr_samples = samples
        dimension, concentration, _ = params
        # marginal of off-diagonal entries
        marginal = dist.Beta(
            concentration + 0.5 * (dimension - 2), concentration + 0.5 * (dimension - 2)
        )
        # scale statistics due to linear mapping
        marginal_mean = 2 * marginal.mean - 1
        marginal_std = 2 * jnp.sqrt(marginal.variance)
        expected_mean = jnp.broadcast_to(
            jnp.reshape(marginal_mean, jnp.shape(marginal_mean) + (1, 1)),
            jnp.shape(marginal_mean) + d_jax.event_shape,
        )
        expected_std = jnp.broadcast_to(
            jnp.reshape(marginal_std, jnp.shape(marginal_std) + (1, 1)),
            jnp.shape(marginal_std) + d_jax.event_shape,
        )
        # diagonal elements of correlation matrices are 1
        expected_mean = expected_mean * (1 - jnp.identity(dimension)) + jnp.identity(
            dimension
        )
        expected_std = expected_std * (1 - jnp.identity(dimension))

        assert_allclose(jnp.mean(corr_samples, axis=0), expected_mean, atol=0.02)
        assert_allclose(jnp.std(corr_samples, axis=0), expected_std, atol=0.02)
    elif jax_dist in [dist.VonMises]:
        # circular mean = sample mean
        assert_allclose(d_jax.mean, jnp.mean(samples, 0), rtol=0.05, atol=1e-2)

        # circular variance
        x, y = jnp.mean(jnp.cos(samples), 0), jnp.mean(jnp.sin(samples), 0)

        expected_variance = 1 - jnp.sqrt(x**2 + y**2)
        assert_allclose(d_jax.variance, expected_variance, rtol=0.05, atol=1e-2)
    elif jax_dist in [dist.SineBivariateVonMises]:
        phi_loc = _circ_mean(samples[..., 0])
        psi_loc = _circ_mean(samples[..., 1])

        assert_allclose(
            d_jax.mean, jnp.stack((phi_loc, psi_loc), axis=-1), rtol=0.05, atol=1e-2
        )
    elif jax_dist in [dist.MatrixNormal]:
        sample_shape = (200_000,)
        # use X ~ MN(loc, U, V) then vec(X) ~ MVN(vec(loc), kron(V, U))
        if len(d_jax.batch_shape) > 0:
            axes = [len(sample_shape) + i for i in range(len(d_jax.batch_shape))]
            axes = tuple(axes)
            samples_re = jnp.moveaxis(samples, axes, jnp.arange(len(axes)))
            subshape = samples_re.shape[: len(axes)]
            ixi = product(*[range(k) for k in subshape])
            for ix in ixi:
                # mean
                def get_min_shape(ix, batch_shape):
                    return min(ix, tuple(map(lambda x: x - 1, batch_shape)))

                ix_loc = get_min_shape(ix, d_jax.loc.shape[: len(ix)])
                jnp.allclose(
                    jnp.mean(samples_re[ix], 0),
                    jnp.squeeze(d_jax.mean[ix_loc]),
                    rtol=0.5,
                    atol=1e-2,
                )
                # cov
                samples_mvn = jnp.squeeze(samples_re[ix]).reshape(
                    sample_shape + (-1,), order="F"
                )
                ix_col = get_min_shape(ix, d_jax.scale_tril_column.shape[: len(ix)])
                ix_row = get_min_shape(ix, d_jax.scale_tril_row.shape[: len(ix)])
                scale_tril = my_kron(
                    d_jax.scale_tril_column[ix_col],
                    d_jax.scale_tril_row[ix_row],
                )
                sample_scale_tril = jnp.linalg.cholesky(jnp.cov(samples_mvn.T))
                jnp.allclose(sample_scale_tril, scale_tril, atol=0.5, rtol=1e-2)
        else:  # unbatched
            # mean
            jnp.allclose(
                jnp.mean(samples, 0),
                jnp.squeeze(d_jax.mean),
                rtol=0.5,
                atol=1e-2,
            )
            # cov
            samples_mvn = jnp.squeeze(samples).reshape(sample_shape + (-1,), order="F")
            scale_tril = my_kron(
                jnp.squeeze(d_jax.scale_tril_column), jnp.squeeze(d_jax.scale_tril_row)
            )
            sample_scale_tril = jnp.linalg.cholesky(jnp.cov(samples_mvn.T))
            jnp.allclose(sample_scale_tril, scale_tril, atol=0.5, rtol=1e-2)
    else:
        # A distribution may implement a closed-form moment only for some base
        # families (e.g. truncated distributions only for Normal/Cauchy); others
        # raise NotImplementedError, in which case there is nothing to compare
        # the samples against.
        try:
            mean = d_jax.mean
        except NotImplementedError:
            mean = None
        if mean is not None and jnp.all(jnp.isfinite(mean)):
            assert_allclose(jnp.mean(samples, 0), mean, rtol=0.05, atol=1e-2)
        if isinstance(d_jax, dist.CAR):
            pytest.skip("CAR distribution does not have `variance` implemented.")
        if isinstance(d_jax, dist.Gompertz):
            pytest.skip("Gompertz distribution does not have `variance` implemented.")
        try:
            variance = d_jax.variance
        except NotImplementedError:
            variance = None
        if variance is not None and jnp.all(jnp.isfinite(variance)):
            assert jnp.allclose(
                jnp.std(samples, 0), jnp.sqrt(variance), rtol=0.05, atol=0.05
            )


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_distribution_constraints(jax_dist, sp_dist, params, prepend_shape):
    if jax_dist in (
        _TruncatedNormal,
        _TruncatedCauchy,
        _TruncatedGamma,
        _LeftCensoredHalfNormal,
        _RightCensoredWeibull,
        _LeftCensoredNormal,
        _RightCensoredNormal,
        _LeftCensoredPoisson,
        _RightCensoredPoisson,
        _IntervalCensoredNormal,
        _IntervalCensoredWeibull,
        _IntervalCensoredPoisson,
        _GaussianMixture,
        _Gaussian2DMixture,
        _GeneralMixture,
        _General2DMixture,
    ):
        pytest.skip(f"{jax_dist.__name__} is a function, not a class")

    dist_args = [p for p in inspect.getfullargspec(jax_dist.__init__)[0][1:]]

    valid_params, oob_params = list(params), list(params)
    key = random.key(1)
    dependent_constraint = False
    for i in range(len(params)):
        if (
            jax_dist in (_ImproperWrapper, dist.LKJ, dist.LKJCholesky)
            and dist_args[i] != "concentration"
        ):
            continue
        if "SineSkewed" in jax_dist.__name__ and dist_args[i] != "skewness":
            continue
        if jax_dist is dist.EulerMaruyama and dist_args[i] != "t":
            continue
        if (
            jax_dist
            in (
                dist.TwoSidedTruncatedDistribution,
                dist.LeftTruncatedGamma,
                dist.RightTruncatedGamma,
                dist.TwoSidedTruncatedGamma,
            )
            and dist_args[i] == "base_dist"
        ):
            continue
        if (
            issubclass(jax_dist, (dist.GaussianRandomWalk, dist.GaussianStateSpace))
            and dist_args[i] == "num_steps"
        ):
            continue
        if jax_dist is dist.ZeroSumNormal and dist_args[i] == "event_shape":
            continue
        if (
            jax_dist is dist.SineBivariateVonMises
            and dist_args[i] == "weighted_correlation"
        ):
            continue
        if params[i] is None:
            oob_params[i] = None
            valid_params[i] = None
            continue
        constraint = jax_dist.arg_constraints[dist_args[i]]
        if isinstance(constraint, constraints._Dependent):
            dependent_constraint = True
            break
        key, key_gen = random.split(key)
        oob_params[i] = gen_values_outside_bounds(
            constraint, jnp.shape(params[i]), key_gen
        )
        valid_params[i] = gen_values_within_bounds(
            constraint, jnp.shape(params[i]), key_gen
        )
        if jax_dist is dist.MultivariateStudentT:
            # As mean is only defined for df > 1 & we instantiate
            # scipy.stats.multivariate_t with same mean as jax_dist
            # we need to ensure this is defined, so force df >= 1
            valid_params[0] += 1

        if jax_dist is dist.LogUniform:
            # scipy.stats.loguniform take parameter a and b
            # which is a > 0 and b > a.
            # gen_values_within_bounds() generates just
            # a > 0 and b > 0. Then, make b = a + b.
            valid_params[1] += valid_params[0]

    # Out-of-bounds params must still construct when validation is off. Use the
    # context manager (not the validate_args kwarg) so that compound
    # distributions, which build internal distributions without forwarding
    # validate_args, also skip validation.
    with numpyro.validation_enabled(False):
        assert jax_dist(*oob_params)

    # Invalid parameter values throw ValueError
    if not dependent_constraint and (
        jax_dist is not _ImproperWrapper and "SineSkewed" not in jax_dist.__name__
    ):
        with pytest.raises(ValueError):
            jax_dist(*oob_params, validate_args=True)

        with pytest.raises(ValueError):
            # test error raised under jit omnistaging
            oob_params = jax.device_get(oob_params)

            def dist_gen_fn():
                d = jax_dist(*oob_params, validate_args=True)
                return d

            jax.jit(dist_gen_fn)()

    d = jax_dist(*valid_params, validate_args=True)

    # Test agreement of log density evaluation on randomly generated samples
    # with scipy's implementation when available.
    if (
        sp_dist
        and not _is_batched_multivariate(d)
        and not (d.event_shape and prepend_shape)
    ):
        valid_samples = gen_values_within_bounds(
            d.support, size=prepend_shape + d.batch_shape + d.event_shape
        )
        try:
            expected = sp_dist(*valid_params).logpdf(valid_samples)
        except AttributeError:
            expected = sp_dist(*valid_params).logpmf(valid_samples)
        assert_allclose(d.log_prob(valid_samples), expected, atol=1e-5, rtol=1e-5)

    # Out of support samples throw ValueError
    oob_samples = gen_values_outside_bounds(
        d.support, size=prepend_shape + d.batch_shape + d.event_shape
    )
    with pytest.warns(UserWarning, match="Out-of-support"):
        d.log_prob(oob_samples)

    with pytest.warns(UserWarning, match="Out-of-support"):
        # test warning work under jit omnistaging
        oob_samples = jax.device_get(oob_samples)
        valid_params = jax.device_get(valid_params)

        def log_prob_fn():
            d = jax_dist(*valid_params, validate_args=True)
            return d.log_prob(oob_samples)

        jax.jit(log_prob_fn)()


def test_omnistaging_invalid_param():
    def f(x):
        return dist.LogNormal(x, -np.ones(2), validate_args=True).log_prob(0)

    with pytest.raises(ValueError, match="got invalid"):
        jax.jit(f)(0)


def test_omnistaging_invalid_sample():
    def f(x):
        return dist.LogNormal(x, np.ones(2), validate_args=True).log_prob(-1)

    with pytest.warns(UserWarning, match="Out-of-support"):
        jax.jit(f)(0)


def test_categorical_log_prob_grad():
    data = jnp.repeat(jnp.arange(3), 10)

    def f(x):
        return (
            dist.Categorical(jax.nn.softmax(x * jnp.arange(1, 4))).log_prob(data).sum()
        )

    def g(x):
        return dist.Categorical(logits=x * jnp.arange(1, 4)).log_prob(data).sum()

    x = 0.5
    fx, grad_fx = jax.value_and_grad(f)(x)
    gx, grad_gx = jax.value_and_grad(g)(x)
    assert_allclose(fx, gx, rtol=1e-6)
    assert_allclose(grad_fx, grad_gx, atol=1e-4)


def test_beta_proportion_invalid_mean():
    with (
        dist.distribution.validation_enabled(),
        pytest.raises(
            ValueError,
            match=r"^BetaProportion distribution got invalid mean parameter\.$",
        ),
    ):
        dist.BetaProportion(1.0, 1.0)


########################################
# Tests for constraints and transforms #
########################################


def test_validate_args_of_derived_parameter_under_jit():
    with pytest.raises(ValueError, match="invalid mean"):
        jax.jit(lambda: dist.BetaProportion(1.5, 2.0, validate_args=True))()

    log_prob = jax.jit(
        lambda m: dist.BetaProportion(m, 2.0, validate_args=True).log_prob(0.3)
    )
    assert jnp.isfinite(log_prob(0.4))
    assert log_prob(1.5) == -jnp.inf


@pytest.mark.parametrize(
    "constraint, x, expected",
    [
        (constraints.boolean, np.array([True, False]), np.array([True, True])),
        (constraints.boolean, np.array([1, 1]), np.array([True, True])),
        (constraints.boolean, np.array([-1, 1]), np.array([False, True])),
        (
            constraints.cat(
                [constraints.interval(-1, 1), constraints.positive],
                dim=-1,
                lengths=[2, 1],
            ),
            np.array([[0.0, 2.0, 1.0], [-2.0, 0.5, -1.0]]),
            np.array([[True, False, True], [False, True, False]]),
        ),
        (
            constraints.cat([constraints.positive, constraints.unit_interval]),
            np.array([[1.0, 0.0, -1.0], [0.0, 0.5, 2.0]]),
            np.array([[True, False, False], [True, True, False]]),
        ),
        (
            constraints.cat(
                [constraints.less_than(0), constraints.nonnegative],
                dim=1,
                lengths=[1, 2],
            ),
            np.array([[-1.0, 0.0, 2.0], [1.0, -1.0, 0.0]]),
            np.array([[True, True, True], [False, False, True]]),
        ),
        (
            constraints.cat(
                [constraints.positive, constraints.unit_interval],
                dim=-1,
                lengths=[0, 2],
            ),
            np.array([[0.0, 0.5], [-1.0, 2.0]]),
            np.array([[True, True], [False, False]]),
        ),
        (
            constraints.cat(
                [constraints.real_vector, constraints.positive], dim=-1, lengths=[2, 1]
            ),
            np.array([[0.0, 1.0, 2.0], [np.nan, 1.0, 2.0], [0.0, 1.0, -1.0]]),
            np.array([True, False, False]),
        ),
        (
            constraints.cat(
                [constraints.simplex, constraints.simplex], dim=-1, lengths=[2, 2]
            ),
            np.array([[0.5, 0.5, 0.3, 0.7], [0.5, 0.5, 0.3, 0.6]]),
            np.array([True, False]),
        ),
        (
            constraints.cat(
                [constraints.real_vector, constraints.positive], dim=-2, lengths=[1, 2]
            ),
            np.array([[0.0, 1.0], [1.0, 2.0], [-1.0, 2.0]]),
            np.array([True, True, False]),
        ),
        (
            constraints.cat(
                [constraints.real_vector, constraints.positive], dim=0, lengths=[1, 2]
            ),
            np.array([[0.0, 1.0], [1.0, 2.0], [-1.0, 2.0]]),
            np.array([True, True, False]),
        ),
        (
            constraints.cat(
                [constraints.real_matrix, constraints.positive], dim=-2, lengths=[1, 2]
            ),
            np.array(
                [
                    [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
                    [[1.0, 1.0], [1.0, 1.0], [1.0, -1.0]],
                ]
            ),
            np.array([True, False]),
        ),
        (
            constraints.corr_cholesky,
            np.array([[[1, 0], [0, 1]], [[1, 0.1], [0, 1]]]),
            np.array([True, False]),
        ),  # NB: not lower_triangular
        (
            constraints.corr_cholesky,
            np.array([[[1, 0], [1, 0]], [[1, 0], [0.5, 0.5]]]),
            np.array([False, False]),
        ),  # NB: not positive_diagonal & not unit_norm_row
        (
            constraints.corr_matrix,
            np.array([[[1, 0], [0, 1]], [[1, 0.1], [0, 1]]]),
            np.array([True, False]),
        ),  # NB: not lower_triangular
        (
            constraints.corr_matrix,
            np.array([[[1, 0], [1, 0]], [[1, 0], [0.5, 0.5]]]),
            np.array([False, False]),
        ),  # NB: not unit diagonal
        (constraints.greater_than(1), 3, True),
        (
            constraints.greater_than(1),
            np.array([-1, 1, 5]),
            np.array([False, False, True]),
        ),
        (constraints.integer_interval(-3, 5), 0, True),
        (
            constraints.integer_interval(-3, 5),
            np.array([-5, -3, 0, 1.1, 5, 7]),
            np.array([False, True, True, False, True, False]),
        ),
        (constraints.interval(-3, 5), 0, True),
        (
            constraints.interval(-3, 5),
            np.array([-5, -3, 0, 5, 7]),
            np.array([False, True, True, True, False]),
        ),
        (constraints.less_than(1), -2, True),
        (
            constraints.less_than(1),
            np.array([-1, 1, 5]),
            np.array([True, False, False]),
        ),
        (constraints.lower_cholesky, np.array([[1.0, 0.0], [-2.0, 0.1]]), True),
        (
            constraints.lower_cholesky,
            np.array([[[1.0, 0.0], [-2.0, -0.1]], [[1.0, 0.1], [2.0, 0.2]]]),
            np.array([False, False]),
        ),
        (constraints.nonnegative_integer, 3, True),
        (
            constraints.nonnegative_integer,
            np.array([-1.0, 0.0, 5.0]),
            np.array([False, True, True]),
        ),
        (constraints.positive, 3, True),
        (constraints.positive, np.array([-1, 0, 5]), np.array([False, False, True])),
        (constraints.positive_definite, np.array([[1.0, 0.3], [0.3, 1.0]]), True),
        (
            constraints.positive_definite,
            np.array([[[2.0, 0.4], [0.3, 2.0]], [[1.0, 0.1], [0.1, 0.0]]]),
            np.array([False, False]),
        ),
        (
            constraints.positive_definite_circulant_vector,
            np.array([[2, 0.5, 0, 0.5], [1, 0.5, 0, 0], [0.5, 0.5, 0, 0.5]]),
            np.array([True, False, False]),
        ),
        (constraints.positive_integer, 3, True),
        (
            constraints.positive_integer,
            np.array([-1.0, 0.0, 5.0]),
            np.array([False, False, True]),
        ),
        (constraints.real, -1, True),
        (
            constraints.real,
            np.array([np.inf, -np.inf, np.nan, np.pi]),
            np.array([False, False, False, True]),
        ),
        (constraints.simplex, np.array([0.1, 0.3, 0.6]), True),
        (
            constraints.simplex,
            np.array([[0.1, 0.3, 0.6], [-0.1, 0.6, 0.5], [0.1, 0.6, 0.5]]),
            np.array([True, False, False]),
        ),
        (constraints.softplus_positive, 3, True),
        (
            constraints.softplus_positive,
            np.array([-1, 0, 5]),
            np.array([False, False, True]),
        ),
        (
            constraints.softplus_lower_cholesky,
            np.array([[1.0, 0.0], [-2.0, 0.1]]),
            True,
        ),
        (
            constraints.softplus_lower_cholesky,
            np.array([[[1.0, 0.0], [-2.0, -0.1]], [[1.0, 0.1], [2.0, 0.2]]]),
            np.array([False, False]),
        ),
        (constraints.unit_interval, 0.1, True),
        (
            constraints.unit_interval,
            np.array([-5, 0, 0.5, 1, 7]),
            np.array([False, True, True, True, False]),
        ),
        (
            constraints.sphere,
            np.array([[1, 0, 0], [0.5, 0.5, 0]]),
            np.array([True, False]),
        ),
        (
            constraints.open_interval(0.0, 1.0),
            np.array([-5, 0, 0.5, 1, 7]),
            np.array([False, False, True, False, False]),
        ),
        (
            constraints.zero_sum(1),
            np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -1.0]]),
            np.array([True, False]),
        ),
        (
            constraints.zero_sum(2),
            np.array(
                [
                    [[1.0, -1.0], [-1.0, 1.0]],
                    [[1.0, 0.0], [0.0, -1.0]],
                    [[1.0, -1.0], [1.0, -1.0]],
                ]
            ),
            np.array([True, False, False]),
        ),
        (
            # the tolerance is relative to the scale of the entries
            constraints.zero_sum(1),
            np.array([[100.0, -100.0, 1e-5], [100.0, -100.0, 1e-2]], np.float32),
            np.array([True, False]),
        ),
    ],
)
def test_constraints(constraint, x, expected):
    v = constraint.feasible_like(x)
    if jnp.result_type(v) == "float32" or jnp.result_type(v) == "float64":
        assert not constraint.is_discrete
    assert_array_equal(constraint(x), expected)

    feasible_value = constraint.feasible_like(x)
    assert jnp.shape(feasible_value) == jnp.shape(x)
    assert_allclose(constraint(feasible_value), jnp.full(jnp.shape(expected), True))

    try:
        inverse = biject_to(constraint).inv(feasible_value)
    except NotImplementedError:
        pass
    else:
        assert_allclose(inverse, jnp.zeros_like(inverse), atol=2e-7)


@pytest.mark.parametrize("scale", [1.0, 1e3])
@pytest.mark.parametrize("event_shape", [(5,), (4, 5)])
def test_zero_sum_support_of_samples(scale, event_shape):
    d = dist.ZeroSumNormal(scale, event_shape)
    samples = d.sample(random.key(0), (100,))
    mask = d.support(samples)
    assert jnp.shape(mask) == (100,)
    assert jnp.all(mask)


def test_cat_constraint_validated_transformed_distribution():
    transform = transforms.CatTransform(
        [
            transforms.IndependentTransform(transforms.AffineTransform(0.0, 2.0), 1),
            transforms.ExpTransform(),
        ],
        dim=-1,
        lengths=[2, 1],
    )
    distribution = dist.TransformedDistribution(
        dist.Normal(jnp.zeros(3), 1.0).to_event(1), transform, validate_args=True
    )
    x = jnp.array([[0.1, 0.2, 0.3], [-0.4, 0.5, -0.2]])
    y = transform(x)
    expected = -0.5 * (jnp.sum(x**2, axis=-1) + 3 * math.log(2 * math.pi))
    expected -= 2 * math.log(2) + x[..., -1]
    assert_allclose(distribution.log_prob(y), expected, rtol=1e-6)


def test_cat_constraint_pytree_and_validation():
    constraint = constraints.cat(
        [constraints.interval(-1.0, 1.0), constraints.positive],
        dim=-1,
        lengths=[2, 1],
    )
    value = jnp.array([[0.0, 2.0, 1.0], [-2.0, 0.5, -1.0]])
    expected = jnp.array([[True, False, True], [False, True, False]])

    assert_array_equal(jax.jit(lambda c, x: c(x))(constraint, value), expected)
    leaves, treedef = jax.tree.flatten(constraint)
    assert constraint.eq(jax.tree.unflatten(treedef, leaves), static=True)

    with pytest.raises(ValueError, match="must equal the sum of lengths 3"):
        constraint(jnp.ones(2))

    with pytest.raises(AssertionError, match="cseq cannot be empty"):
        constraints.cat([])
    with pytest.raises(AssertionError, match="dim must be an integer"):
        constraints.cat([constraints.real], dim=0.5)
    with pytest.raises(AssertionError, match="nonnegative integers"):
        constraints.cat([constraints.real], lengths=[-1])


@pytest.mark.parametrize(
    "constraint",
    [
        constraints.corr_cholesky,
        constraints.corr_matrix,
        constraints.greater_than(2),
        constraints.interval(-3, 5),
        constraints.l1_ball,
        constraints.less_than(1),
        constraints.lower_cholesky,
        constraints.scaled_unit_lower_cholesky,
        constraints.ordered_vector,
        constraints.positive,
        constraints.positive_definite,
        constraints.positive_ordered_vector,
        constraints.real,
        constraints.real_vector,
        constraints.simplex,
        constraints.softplus_positive,
        constraints.softplus_lower_cholesky,
        constraints.unit_interval,
        constraints.open_interval(0.0, 1.0),
    ],
    ids=lambda x: x.__class__,
)
@pytest.mark.parametrize("shape", [(), (1,), (6,), (5, 3)])
def test_biject_to(constraint, shape):
    transform = biject_to(constraint)
    event_dim = transform.domain.event_dim
    if isinstance(constraint, constraints._Interval):
        assert transform.codomain.upper_bound == constraint.upper_bound
        assert transform.codomain.lower_bound == constraint.lower_bound
    elif isinstance(constraint, constraints._GreaterThan):
        assert transform.codomain.lower_bound == constraint.lower_bound
    elif isinstance(constraint, constraints._LessThan):
        assert transform.codomain.upper_bound == constraint.upper_bound
    if len(shape) < event_dim:
        return
    rng_key = random.key(0)
    x = random.normal(rng_key, shape)
    y = transform(x)

    assert transform.forward_shape(x.shape) == y.shape
    assert transform.inverse_shape(y.shape) == x.shape

    # test inv work for NaN arrays:
    x_nan = transform.inv(jnp.full(jnp.shape(y), np.nan))
    assert x_nan.shape == x.shape

    # test codomain
    batch_shape = shape if event_dim == 0 else shape[:-1]
    assert_array_equal(transform.codomain(y), jnp.ones(batch_shape, dtype=jnp.bool_))

    # test inv
    z = transform.inv(y)
    assert_allclose(x, z, atol=1e-4, rtol=1e-5)

    # test domain, currently all is constraints.real or constraints.real_vector
    assert_array_equal(transform.domain(z), jnp.ones(batch_shape))

    # test log_abs_det_jacobian
    actual = transform.log_abs_det_jacobian(x, y)
    assert jnp.shape(actual) == batch_shape
    if len(shape) == event_dim:
        if constraint is constraints.simplex:
            expected = np.linalg.slogdet(jax.jacobian(transform)(x)[:-1, :])[1]
            inv_expected = np.linalg.slogdet(jax.jacobian(transform.inv)(y)[:, :-1])[1]
        elif constraint in [
            constraints.real_vector,
            constraints.ordered_vector,
            constraints.positive_ordered_vector,
            constraints.l1_ball,
        ]:
            expected = np.linalg.slogdet(jax.jacobian(transform)(x))[1]
            inv_expected = np.linalg.slogdet(jax.jacobian(transform.inv)(y))[1]
        elif constraint in [constraints.corr_cholesky, constraints.corr_matrix]:
            vec_transform = lambda x: matrix_to_tril_vec(  # noqa: E731
                transform(x), diagonal=-1
            )
            y_tril = matrix_to_tril_vec(y, diagonal=-1)

            def inv_vec_transform(y):
                matrix = vec_to_tril_matrix(y, diagonal=-1)
                if constraint is constraints.corr_matrix:
                    # fill the upper triangular part
                    matrix = (
                        matrix
                        + jnp.swapaxes(matrix, -2, -1)
                        + jnp.identity(matrix.shape[-1])
                    )
                return transform.inv(matrix)

            expected = np.linalg.slogdet(jax.jacobian(vec_transform)(x))[1]
            inv_expected = np.linalg.slogdet(jax.jacobian(inv_vec_transform)(y_tril))[1]
        elif constraint in [
            constraints.lower_cholesky,
            constraints.scaled_unit_lower_cholesky,
            constraints.positive_definite,
            constraints.softplus_lower_cholesky,
        ]:
            vec_transform = lambda x: matrix_to_tril_vec(transform(x))  # noqa: E731
            y_tril = matrix_to_tril_vec(y)

            def inv_vec_transform(y):
                matrix = vec_to_tril_matrix(y)
                if constraint is constraints.positive_definite:
                    # fill the upper triangular part
                    matrix = (
                        matrix
                        + jnp.swapaxes(matrix, -2, -1)
                        - jnp.diag(jnp.diag(matrix))
                    )
                return transform.inv(matrix)

            expected = np.linalg.slogdet(jax.jacobian(vec_transform)(x))[1]
            inv_expected = np.linalg.slogdet(jax.jacobian(inv_vec_transform)(y_tril))[1]
        else:
            expected = jnp.log(jnp.abs(grad(transform)(x)))
            inv_expected = jnp.log(jnp.abs(grad(transform.inv)(y)))

        assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        assert_allclose(actual, -inv_expected, atol=1e-5, rtol=1e-5)


# NB: skip transforms which are tested in `test_biject_to`
@pytest.mark.parametrize(
    "transform, event_shape",
    [
        (PermuteTransform(np.array([3, 0, 4, 1, 2])), (5,)),
        (PowerTransform(2.0), ()),
        (SoftplusTransform(), ()),
        (
            LowerCholeskyAffine(
                np.array([1.0, 2.0]), np.array([[0.6, 0.0], [1.5, 0.4]])
            ),
            (2,),
        ),
        (
            transforms.ComposeTransform(
                [
                    biject_to(constraints.simplex),
                    SimplexToOrderedTransform(0.0),
                    biject_to(constraints.ordered_vector).inv,
                ]
            ),
            (5,),
        ),
    ],
)
@pytest.mark.parametrize(
    "batch_shape",
    [
        (),
        (1,),
        (3,),
        (6,),
        (3, 1),
        (1, 3),
        (5, 3),
    ],
)
def test_bijective_transforms(transform, event_shape, batch_shape):
    shape = batch_shape + event_shape
    rng_key = random.key(0)
    x = biject_to(transform.domain)(random.normal(rng_key, shape))
    y = transform(x)

    # test codomain
    assert_array_equal(transform.codomain(y), jnp.ones(batch_shape))

    # test inv
    z = transform.inv(y)
    assert_allclose(x, z, atol=1e-6, rtol=1e-4)
    assert transform.inv.inv is transform
    assert transform.inv is transform.inv
    assert transform.domain is transform.inv.codomain
    assert transform.codomain is transform.inv.domain

    # test domain
    assert_array_equal(transform.domain(z), jnp.ones(batch_shape))

    # test log_abs_det_jacobian
    actual = transform.log_abs_det_jacobian(x, y)
    assert_allclose(actual, -transform.inv.log_abs_det_jacobian(y, x))
    assert jnp.shape(actual) == batch_shape
    if len(shape) == transform.domain.event_dim:
        if len(event_shape) == 1:
            expected = np.linalg.slogdet(jax.jacobian(transform)(x))[1]
            inv_expected = np.linalg.slogdet(jax.jacobian(transform.inv)(y))[1]
        else:
            expected = jnp.log(jnp.abs(grad(transform)(x)))
            inv_expected = jnp.log(jnp.abs(grad(transform.inv)(y)))
        assert_allclose(actual, expected, atol=1e-5)
        assert_allclose(actual, -inv_expected, atol=1e-5)


@pytest.mark.parametrize("batch_shape", [(), (5,)])
def test_composed_transform(batch_shape):
    t1 = transforms.AffineTransform(0, 2)
    t2 = transforms.LowerCholeskyTransform()
    t = transforms.ComposeTransform([t1, t2, t1])
    assert t.domain.event_dim == 1
    assert t.codomain.event_dim == 2

    x = np.random.normal(size=batch_shape + (6,))
    y = t(x)
    log_det = t.log_abs_det_jacobian(x, y)
    assert log_det.shape == batch_shape
    expected_log_det = (
        jnp.log(2) * 6 + t2.log_abs_det_jacobian(x * 2, y / 2) + jnp.log(2) * 9
    )
    assert_allclose(log_det, expected_log_det, rtol=1e-6)


@pytest.mark.parametrize("batch_shape", [(), (5,)])
def test_composed_transform_1(batch_shape):
    t1 = transforms.AffineTransform(0, 2)
    t2 = transforms.LowerCholeskyTransform()
    t = transforms.ComposeTransform([t1, t2, t2])
    assert t.domain.event_dim == 1
    assert t.codomain.event_dim == 3

    x = np.random.normal(size=batch_shape + (6,))
    y = t(x)
    log_det = t.log_abs_det_jacobian(x, y)
    assert log_det.shape == batch_shape
    z = t2(x * 2)
    expected_log_det = (
        jnp.log(2) * 6
        + t2.log_abs_det_jacobian(x * 2, z)
        + t2.log_abs_det_jacobian(z, t2(z)).sum(-1)
    )
    assert_allclose(log_det, expected_log_det)


@pytest.mark.parametrize("batch_shape", [(), (5,)])
def test_simplex_to_order_transform(batch_shape):
    simplex = jnp.arange(5.0) / jnp.arange(5.0).sum()
    simplex = jnp.broadcast_to(simplex, batch_shape + simplex.shape)
    transform = SimplexToOrderedTransform()
    out = transform(simplex)
    assert out.shape == transform.forward_shape(simplex.shape)
    assert simplex.shape == transform.inverse_shape(out.shape)


@pytest.mark.parametrize(
    "anchor_point, batch_shape",
    [
        (0.0, ()),
        (2.0, ()),
        (-1.5, ()),
        (np.array([-2.0, 0.0, 1.5]), (3,)),
        (np.array([[-2.0], [0.0], [1.5]]), (3, 2)),
    ],
)
def test_simplex_to_ordered_log_prob(anchor_point, batch_shape):
    simplex = np.array([0.3, 0.1, 0.4, 0.2])
    concentration = np.array([2.0, 3.0, 4.0, 5.0])
    cumulative = np.cumsum(simplex[:-1])
    expected_logdet = -(np.log(cumulative) + np.log1p(-cumulative)).sum()
    expected_log_prob = osp.dirichlet.logpdf(simplex, concentration) - expected_logdet

    transform = SimplexToOrderedTransform(anchor_point)
    x = jnp.broadcast_to(simplex, batch_shape + simplex.shape)
    y = transform(x)
    actual_logdet = transform.log_abs_det_jacobian(x, y)
    assert actual_logdet.shape == batch_shape
    assert_allclose(actual_logdet, expected_logdet, rtol=1e-6)

    distribution = dist.TransformedDistribution(
        dist.Dirichlet(concentration).expand(batch_shape), transform
    )
    assert_allclose(distribution.log_prob(y), expected_log_prob, rtol=1e-5)
    assert_allclose(jax.jit(distribution.log_prob)(y), expected_log_prob, rtol=1e-5)


@pytest.mark.parametrize("batch_shape", [(), (5,)])
@pytest.mark.parametrize("prepend_event_shape", [(), (4,)])
@pytest.mark.parametrize("sample_shape", [(), (7,)])
def test_transformed_distribution(batch_shape, prepend_event_shape, sample_shape):
    base_dist = (
        dist.Normal(0, 1)
        .expand(batch_shape + prepend_event_shape + (6,))
        .to_event(1 + len(prepend_event_shape))
    )
    t1 = transforms.AffineTransform(0, 2)
    t2 = transforms.LowerCholeskyTransform()
    d = dist.TransformedDistribution(base_dist, [t1, t2, t1])
    assert d.event_dim == 2 + len(prepend_event_shape)

    y = d.sample(random.key(0), sample_shape)
    t = transforms.ComposeTransform([t1, t2, t1])
    x = t.inv(y)
    assert x.shape == sample_shape + base_dist.shape()
    log_prob = d.log_prob(y)
    assert log_prob.shape == sample_shape + batch_shape
    t_log_det = t.log_abs_det_jacobian(x, y)
    if prepend_event_shape:
        t_log_det = t_log_det.sum(-1)
    expected_log_prob = base_dist.log_prob(x) - t_log_det
    assert_allclose(log_prob, expected_log_prob, atol=1e-5)


@pytest.mark.parametrize(
    "transformed_dist",
    [
        lambda: dist.TransformedDistribution(
            dist.Normal(np.array([2.0, 3.0]), 1.0), transforms.ExpTransform()
        ),
        lambda: dist.TransformedDistribution(
            dist.Exponential(jnp.ones(2)),
            [
                transforms.PowerTransform(0.7),
                transforms.AffineTransform(0.0, jnp.ones(2) * 3),
            ],
        ),
    ],
)
def test_transformed_distribution_intermediates(transformed_dist):
    transformed_dist = transformed_dist()
    sample, intermediates = transformed_dist.sample_with_intermediates(random.key(1))
    assert_allclose(
        transformed_dist.log_prob(sample, intermediates),
        transformed_dist.log_prob(sample),
    )


class _InverseSpyTransform(transforms.ParameterFreeTransform):
    """Shift transform ``y = x + 1`` that records each inverse evaluation.

    Lets a test observe whether ``TransformedDistribution.log_prob`` recomputed
    ``transform.inv(value)`` or reused the cached pre-transform value from
    ``sample_with_intermediates``.
    """

    def __init__(self):
        super().__init__()
        self.inverse_calls = []

    def __call__(self, x):
        return x + 1.0

    def _inverse(self, y):
        self.inverse_calls.append(y)
        return y - 1.0

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        return jnp.zeros_like(x)


def test_transformed_distribution_log_prob_reuses_intermediates():
    # When intermediates are supplied, log_prob must reuse the cached
    # pre-transform value instead of recomputing transform.inv(value)
    # (numpyro/distributions/distribution.py, TransformedDistribution.log_prob).
    transform = _InverseSpyTransform()
    base = dist.Normal(jnp.array([2.0, 3.0]), 1.0)
    d = dist.TransformedDistribution(base, transform)

    sample, intermediates = d.sample_with_intermediates(random.key(0))
    # Sampling only runs the forward transform, never the inverse.
    assert transform.inverse_calls == []

    # Reuse path: the cached base value is available, inv must not be called.
    lp_cached = d.log_prob(sample, intermediates)
    assert transform.inverse_calls == []

    # Recompute path: without intermediates, inv is invoked exactly once.
    lp_recomputed = d.log_prob(sample)
    assert len(transform.inverse_calls) == 1

    # Both branches must agree numerically.
    assert_allclose(lp_cached, lp_recomputed, atol=1e-6)


def test_transformed_transformed_distribution():
    loc, scale = -2, 3
    dist1 = dist.TransformedDistribution(
        dist.Gamma(2, 3), transforms.PowerTransform(2.0)
    )
    dist2 = dist.TransformedDistribution(dist1, transforms.AffineTransform(-2, 3))
    assert isinstance(dist2.base_dist, dist.Gamma)
    assert len(dist2.transforms) == 2
    assert isinstance(dist2.transforms[0], transforms.PowerTransform)
    assert isinstance(dist2.transforms[1], transforms.AffineTransform)

    rng_key = random.key(0)
    assert_allclose(loc + scale * dist1.sample(rng_key), dist2.sample(rng_key))
    intermediates = dist2.sample_with_intermediates(rng_key)
    assert len(intermediates) == 2


@pytest.mark.parametrize(
    "base_dist, transform",
    [
        (lambda: dist.Normal(0, 1), lambda: transforms.ExpTransform()),
        (lambda: dist.Beta(5, 5), lambda: transforms.AffineTransform(1, 1)),
        (lambda: dist.Uniform(0, 1), lambda: transforms.ExpTransform().inv),
        (lambda: dist.Uniform(1, 2), lambda: transforms.ExpTransform().inv),
        (lambda: dist.Beta(2, 2), lambda: transforms.SigmoidTransform().inv),
        (lambda: dist.Exponential(1.0), lambda: transforms.PowerTransform(0.5)),
        (lambda: dist.Poisson(3.0), lambda: transforms.AffineTransform(1, 2)),
        (
            lambda: dist.Dirichlet(jnp.ones(3)),
            lambda: transforms.AffineTransform(0, 2),
        ),
        (
            lambda: dist.Normal(jnp.zeros(3), 1),
            lambda: transforms.StickBreakingTransform(),
        ),
        (
            lambda: dist.Uniform(0, 1),
            lambda: [transforms.ExpTransform(), transforms.ExpTransform()],
        ),
    ],
)
def test_transformed_distribution_support_in_domain(base_dist, transform):
    d = dist.TransformedDistribution(base_dist(), transform(), validate_args=True)
    x = d.sample(random.key(0), (100,))
    assert jnp.isfinite(x).all()
    assert jnp.isfinite(d.log_prob(x)).all()


@pytest.mark.parametrize(
    "base_dist, transform",
    [
        (lambda: dist.Normal(0, 1), lambda: transforms.ExpTransform().inv),
        (lambda: dist.Normal(0, 1), lambda: transforms.PowerTransform(2.0)),
        (lambda: dist.Exponential(1.0), lambda: transforms.SigmoidTransform().inv),
        (lambda: dist.Uniform(-1, 1), lambda: transforms.ExpTransform().inv),
        (
            lambda: dist.Uniform(jnp.array([1.0, -1.0]), 2.0),
            lambda: transforms.ExpTransform().inv,
        ),
        (
            lambda: dist.Normal(jnp.zeros(3), 1).to_event(1),
            lambda: transforms.ExpTransform().inv,
        ),
        (
            lambda: dist.Normal(0, 1),
            lambda: [transforms.ExpTransform().inv, transforms.ExpTransform()],
        ),
        (
            lambda: dist.Normal(0, 1),
            lambda: transforms.ComposeTransform(
                [transforms.SigmoidTransform().inv, transforms.ExpTransform()]
            ),
        ),
    ],
)
def test_transformed_distribution_support_not_in_domain(base_dist, transform):
    with pytest.raises(ValueError, match="not contained in the domain"):
        dist.TransformedDistribution(base_dist(), transform(), validate_args=True)
    # No check is performed when validation is disabled.
    dist.TransformedDistribution(base_dist(), transform(), validate_args=False)


def test_transformed_distribution_support_in_domain_nested():
    # Nested transformed distributions are flattened, so the check is against
    # the innermost base distribution and the first of all transforms.
    d = dist.TransformedDistribution(
        dist.LogNormal(0, 1), transforms.ExpTransform().inv, validate_args=True
    )
    assert isinstance(d.base_dist, dist.Normal)

    d = dist.TransformedDistribution(
        dist.Normal(0, 1), transforms.ExpTransform().inv, validate_args=False
    )
    with pytest.raises(ValueError, match="not contained in the domain"):
        dist.TransformedDistribution(d, transforms.ExpTransform(), validate_args=True)


def test_transformed_distribution_support_in_domain_event_dim():
    # The domain has event_dim 1, so batch dims of the base distribution are
    # reinterpreted as event dims before the check.
    transform = [transforms.ExpTransform().inv, transforms.StickBreakingTransform()]
    d = dist.TransformedDistribution(
        dist.Exponential(jnp.ones((4, 3))), transform, validate_args=True
    )
    assert d.batch_shape == (4,)
    assert d.event_shape == (4,)
    with pytest.raises(ValueError, match="not contained in the domain"):
        dist.TransformedDistribution(
            dist.Normal(jnp.zeros((4, 3)), 1.0), transform, validate_args=True
        )


def test_transformed_distribution_support_in_domain_jit():
    # Bounds that depend on traced values cannot be checked and are skipped.
    def f(low):
        d = dist.TransformedDistribution(
            dist.Uniform(low, 1.0), transforms.ExpTransform().inv, validate_args=True
        )
        return d.log_prob(-0.5)

    jax.jit(f)(-1.0)


def test_transformed_distribution_support_in_domain_strict():
    # `strict=True` raises inside jitted code, as for the parameter checks.
    def f(low):
        d = dist.TransformedDistribution(
            dist.Uniform(low, 1.0), transforms.ExpTransform().inv
        )
        d.validate_args(strict=True)
        return d.log_prob(0.5)

    with pytest.raises(RuntimeError, match="inside jitted code"):
        jax.jit(f)(0.0)


def _make_iaf(input_dim, hidden_dims, rng_key):
    arn_init, arn = AutoregressiveNN(input_dim, hidden_dims, param_dims=[1, 1])
    _, init_params = arn_init(rng_key, (input_dim,))
    return InverseAutoregressiveTransform(partial(arn, init_params))


@pytest.mark.parametrize(
    "ts",
    [
        lambda: [transforms.PowerTransform(0.7), transforms.AffineTransform(2.0, 3.0)],
        lambda: [transforms.ExpTransform()],
        lambda: [
            transforms.ComposeTransform(
                [transforms.AffineTransform(-2, 3), transforms.ExpTransform()]
            ),
            transforms.PowerTransform(3.0),
        ],
        lambda: [
            _make_iaf(5, hidden_dims=[10], rng_key=random.key(0)),
            transforms.PermuteTransform(jnp.arange(5)[::-1]),
            _make_iaf(5, hidden_dims=[10], rng_key=random.key(1)),
        ],
    ],
)
def test_compose_transform_with_intermediates(ts):
    transform = transforms.ComposeTransform(ts())
    x = random.normal(random.key(2), (7, 5))
    y, intermediates = transform.call_with_intermediates(x)
    logdet = transform.log_abs_det_jacobian(x, y, intermediates)
    assert_allclose(y, transform(x))
    assert_allclose(logdet, transform.log_abs_det_jacobian(x, y))


@pytest.mark.parametrize("x_dim, y_dim", [(3, 3), (3, 4)])
def test_unpack_transform(x_dim, y_dim):
    xy = np.random.randn(x_dim + y_dim)
    unpack_fn = lambda xy: {"x": xy[:x_dim], "y": xy[x_dim:]}  # noqa: E731
    pack_fn = lambda d: jnp.concatenate([d["x"], d["y"]], axis=-1)  # noqa: E731
    transform = transforms.UnpackTransform(unpack_fn, pack_fn)
    z = transform(xy)
    if x_dim == y_dim:
        with pytest.warns(UserWarning, match="UnpackTransform.inv"):
            t = transform.inv(z)
    else:
        t = transform.inv(z)

    assert_allclose(t, xy)


@pytest.mark.parametrize("jax_dist, sp_dist, params", CONTINUOUS)
def test_generated_sample_distribution(jax_dist, sp_dist, params, N_sample=100_000):
    """On samplers that we do not get directly from JAX, (e.g. we only get
    Gumbel(0,1) but also provide samplers for Gumbel(loc, scale)), also test
    agreement in the empirical distribution of generated samples between our
    samplers and those from SciPy.
    """
    key = random.key(11)

    if jax_dist not in [dist.Gumbel]:
        pytest.skip(
            "{} sampling method taken from upstream, no need to "
            "test generated samples.".format(jax_dist.__name__)
        )

    jax_dist = jax_dist(*params)
    if sp_dist and not jax_dist.event_shape and not jax_dist.batch_shape:
        our_samples = jax_dist.sample(key, (N_sample,))
        ks_result = osp.kstest(our_samples, sp_dist(*params).cdf)
        assert ks_result.pvalue > 0.05


@pytest.mark.parametrize(
    "jax_dist, params, support",
    [
        (dist.BernoulliLogits, (5.0,), np.arange(2)),
        (dist.BernoulliProbs, (0.5,), np.arange(2)),
        (dist.BinomialLogits, (4.5, 10), np.arange(11)),
        (dist.BinomialProbs, (0.5, 11), np.arange(12)),
        (dist.BetaBinomial, (2.0, 0.5, 12), np.arange(13)),
        (dist.CategoricalLogits, (np.array([3.0, 4.0, 5.0]),), np.arange(3)),
        (dist.CategoricalProbs, (np.array([0.1, 0.5, 0.4]),), np.arange(3)),
        (dist.DiscreteUniform, (2, 4), np.arange(2, 5)),
    ],
)
@pytest.mark.parametrize("batch_shape", [(5,), ()])
@pytest.mark.parametrize("expand", [False, True])
def test_enumerate_support_smoke(jax_dist, params, support, batch_shape, expand):
    p0 = jnp.broadcast_to(params[0], batch_shape + jnp.shape(params[0]))
    actual = jax_dist(p0, *params[1:]).enumerate_support(expand=expand)
    expected = support.reshape((-1,) + (1,) * len(batch_shape))
    if expand:
        expected = jnp.broadcast_to(expected, support.shape + batch_shape)
    assert_allclose(actual, expected)


def test_zero_inflated_enumerate_support():
    base_dist = dist.Bernoulli(0.5)
    d = dist.ZeroInflatedDistribution(base_dist, gate=0.5)
    assert d.has_enumerate_support
    assert_allclose(d.enumerate_support(), base_dist.enumerate_support())


@pytest.mark.parametrize("jax_dist, sp_dist, params", CONTINUOUS + DISCRETE)
@pytest.mark.parametrize("sample_shape", [(), (4,)])
def test_expand(jax_dist, sp_dist, params, sample_shape):
    # `expand(batch_shape)` returns `self`: only a larger shape tests expansion
    prepend_shape = (2, 3)
    jax_dist = jax_dist(*params)
    new_batch_shape = prepend_shape + jax_dist.batch_shape
    expanded_dist = jax_dist.expand(new_batch_shape)
    rng_key = random.key(0)
    samples = expanded_dist.sample(rng_key, sample_shape)
    assert expanded_dist.batch_shape == new_batch_shape
    if isinstance(jax_dist, dist.IntervalCensoredDistribution):
        # interval censored distributions take interval (lo-hi) input but return univarite samples
        samples = jnp.stack([samples, samples + 0.1], axis=-1)
    assert jnp.shape(samples) == sample_shape + new_batch_shape + jax_dist.event_shape
    assert expanded_dist.log_prob(samples).shape == sample_shape + new_batch_shape
    # test expand of expand
    assert (
        expanded_dist.expand((3,) + new_batch_shape).batch_shape
        == (3,) + new_batch_shape
    )
    # test expand error
    with pytest.raises(ValueError, match="Cannot broadcast distribution of shape"):
        assert expanded_dist.expand((3,) + jax_dist.batch_shape)


@pytest.mark.parametrize("base_shape", [(2, 1, 5), (3, 1), (2, 1, 1), (1, 1, 5)])
@pytest.mark.parametrize("event_dim", [0, 1, 2, 3])
@pytest.mark.parametrize("sample_shape", [(1000,), (1000, 1, 7)])
def test_expand_shuffle_regression(base_shape, event_dim, sample_shape):
    expand_shape = (2, 3, 5)
    event_dim = min(event_dim, len(base_shape))
    loc = random.normal(random.key(0), base_shape) * 10
    base_dist = dist.Normal(loc, 0.1).to_event(event_dim)
    expanded_dist = base_dist.expand(expand_shape[: len(expand_shape) - event_dim])
    samples = expanded_dist.sample(random.key(1), sample_shape)
    expected_mean = jnp.broadcast_to(loc, sample_shape[1:] + expanded_dist.shape())
    assert_allclose(samples.mean(0), expected_mean, atol=0.1)


@pytest.mark.parametrize("batch_shape", [(), (4,), (10, 3)])
def test_sine_bivariate_von_mises_batch_shape(batch_shape):
    phi_loc = jnp.broadcast_to(jnp.array(0.0), batch_shape)
    psi_loc = jnp.array(0.0)
    phi_conc = jnp.array(1.0)
    psi_conc = jnp.array(1.0)
    corr = jnp.array(0.1)

    sine = SineBivariateVonMises(phi_loc, psi_loc, phi_conc, psi_conc, corr)
    assert sine.batch_shape == batch_shape

    samples = sine.sample(random.key(0))
    assert samples.shape == (*batch_shape, 2)


def test_sine_bivariate_von_mises_sample_mean():
    loc = jnp.array([[2.0, -1.0], [-2, 1.0]])

    sine = SineBivariateVonMises(*loc, 5000, 5000, 0.0)
    samples = sine.sample(random.key(0), (5000,))

    assert_allclose(_circ_mean(samples).T, loc, rtol=5e-3)


@pytest.mark.parametrize("batch_shape", [(), (4,)])
def test_polya_gamma(batch_shape, num_points=20000):
    d = dist.TruncatedPolyaGamma(batch_shape=batch_shape)
    rng_key = random.key(0)

    # test density approximately normalized
    x = jnp.linspace(1.0e-6, d.truncation_point, num_points)
    prob = (d.truncation_point / num_points) * jnp.exp(
        logsumexp(d.log_prob(x), axis=-1)
    )
    assert_allclose(prob, jnp.ones(batch_shape), rtol=1.0e-4)

    # test mean of approximate sampler
    z = d.sample(rng_key, sample_shape=(3000,))
    mean = jnp.mean(z, axis=-1)
    assert_allclose(mean, 0.25 * jnp.ones(batch_shape), rtol=0.07)


@pytest.mark.parametrize(
    "extra_event_dims,expand_shape",
    [(0, (4, 3, 2, 1)), (0, (4, 3, 2, 2)), (1, (5, 4, 3, 2)), (2, (5, 4, 3))],
)
def test_expand_reshaped_distribution(extra_event_dims, expand_shape):
    loc = jnp.zeros((1, 6))
    scale_tril = jnp.eye(6)
    d = dist.MultivariateNormal(loc, scale_tril=scale_tril)
    full_shape = (4, 1, 1, 1, 6)
    reshaped_dist = d.expand([4, 1, 1, 1]).to_event(extra_event_dims)
    cut = 4 - extra_event_dims
    batch_shape, event_shape = full_shape[:cut], full_shape[cut:]
    assert reshaped_dist.batch_shape == batch_shape
    assert reshaped_dist.event_shape == event_shape
    large = reshaped_dist.expand(expand_shape)
    assert large.batch_shape == expand_shape
    assert large.event_shape == event_shape

    # Throws error when batch shape cannot be broadcasted
    with pytest.raises((RuntimeError, ValueError)):
        reshaped_dist.expand(expand_shape + (3,))

    # Throws error when trying to shrink existing batch shape
    with pytest.raises((RuntimeError, ValueError)):
        large.expand(expand_shape[1:])


@pytest.mark.parametrize(
    "batch_shape, mask_shape",
    [((), ()), ((2,), ()), ((), (2,)), ((2,), (2,)), ((4, 2), (1, 2)), ((2,), (4, 2))],
)
@pytest.mark.parametrize("event_shape", [(), (3,)])
def test_mask(batch_shape, event_shape, mask_shape):
    jax_dist = (
        dist.Normal().expand(batch_shape + event_shape).to_event(len(event_shape))
    )
    mask = dist.Bernoulli(0.5).sample(random.key(0), mask_shape)
    if mask_shape == ():
        mask = bool(mask)
    samples = jax_dist.sample(random.key(1))
    actual = jax_dist.mask(mask).log_prob(samples)
    assert_allclose(
        actual != 0,
        jnp.broadcast_to(mask, lax.broadcast_shapes(batch_shape, mask_shape)),
    )


@pytest.mark.parametrize("value_shape", [(), (4, 1)])
def test_mask_array_bounds(value_shape):
    base_dist = dist.Uniform(jnp.array([0.5, 1.0, 2.0]), jnp.array([3.0, 4.0, 5.0]))
    mask = jnp.array([True, False, True])
    value = jnp.full(value_shape, 2.2)
    expected = jnp.where(mask, base_dist.log_prob(value), 0.0)
    assert_allclose(base_dist.mask(mask).log_prob(value), expected)


@pytest.mark.parametrize("event_shape", [(), (4,), (2, 4)])
def test_mask_grad(event_shape):
    def f(x, data):
        base_dist = dist.Beta(jnp.exp(x), jnp.ones(event_shape)).to_event()
        mask = jnp.all(
            jnp.isfinite(data), tuple(-i - 1 for i in range(len(event_shape)))
        )
        log_prob = base_dist.mask(mask).log_prob(data)
        assert log_prob.shape == data.shape[: len(data.shape) - len(event_shape)]
        return log_prob.sum()

    data = np.array([[0.4, np.nan, 0.2, np.nan], [0.5, 0.5, 0.5, 0.5]])
    log_prob, grad = jax.value_and_grad(f)(1.0, data)
    assert jnp.isfinite(grad) and jnp.isfinite(log_prob)


@pytest.mark.parametrize(
    "make_dist",
    [
        lambda low: dist.DoublyTruncatedPowerLaw(alpha=-1.5, low=low, high=100.0),
        lambda low: dist.LowerTruncatedPowerLaw(alpha=-2.5, low=low),
    ],
    ids=["DoublyTruncatedPowerLaw", "LowerTruncatedPowerLaw"],
)
def test_truncation_bounds_are_pytree_leaves(make_dist):
    """Parameter-derived supports belong in ``pytree_data_fields``.

    Holding ``_support`` in ``pytree_aux_fields`` puts the truncation bounds in the
    static treedef, so a jitted function taking the distribution as an argument
    retraces for every distinct bound.
    """
    traces = []

    @jax.jit
    def log_prob(d, value):
        traces.append(None)
        return d.log_prob(value)

    for low in [1.0, 1.1, 1.2, 1.3, 1.4]:
        log_prob(make_dist(low), jnp.array(5.0))
    assert len(traces) == 1

    d = make_dist(2.0)
    leaves, _ = jax.tree.flatten(d)
    assert any(jnp.ndim(leaf) == 0 and leaf == 2.0 for leaf in leaves)


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_dist_pytree(jax_dist, sp_dist, params):
    def f(x):
        return jax_dist(*params)

    if jax_dist is _ImproperWrapper:
        pytest.skip("Cannot flattening ImproperUniform")
    if jax_dist is dist.EulerMaruyama:
        pytest.skip("EulerMaruyama doesn't define flatten/unflatten")
    jax.jit(f)(0)  # this test for flatten/unflatten
    lax.map(f, np.ones(3))  # this test for compatibility w.r.t. scan
    # Test that parameters do not change after flattening.
    expected_dist = f(0)
    actual_dist = jax.jit(f)(0)
    for name in expected_dist.arg_constraints:
        expected_arg = getattr(expected_dist, name)
        actual_arg = getattr(actual_dist, name)
        assert actual_arg is not None, f"arg {name} is None"
        if np.issubdtype(np.asarray(expected_arg).dtype, np.number):
            assert_allclose(actual_arg, expected_arg, atol=1e-7)
        else:
            assert (
                actual_arg.shape == expected_arg.shape
                and actual_arg.dtype == expected_arg.dtype
            )
    assert jnp.all(expected_dist.support.eq(actual_dist.support))
    expected_sample = expected_dist.sample(random.key(0))
    actual_sample = actual_dist.sample(random.key(0))
    if isinstance(expected_dist, dist.IntervalCensoredDistribution):
        # interval censored distributions take interval (lo-hi) input but return univarite samples
        expected_sample = jnp.stack([expected_sample, expected_sample + 0.1], axis=-1)
        actual_sample = jnp.stack([actual_sample, actual_sample + 0.1], axis=-1)
    expected_log_prob = expected_dist.log_prob(expected_sample)
    actual_log_prob = actual_dist.log_prob(actual_sample)
    assert_allclose(actual_sample, expected_sample, rtol=1e-6)
    assert_allclose(actual_log_prob, expected_log_prob, rtol=1e-5)


@pytest.mark.parametrize("jax_dist", [dist.Uniform, dist.LogUniform])
def test_interval_support_follows_updated_params(jax_dist):
    d = jax_dist(1.0, 3.0)
    grads = jax.grad(lambda d: d.mean)(d)
    updated = jax.tree.map(lambda p, g: p + g, d, grads)
    assert_allclose(updated.support.lower_bound, updated.low)
    assert_allclose(updated.support.upper_bound, updated.high)
    assert not updated.support(updated.low - 0.1)


@pytest.mark.parametrize(
    "method, arg", [("to_event", 1), ("mask", False), ("expand", [5])]
)
def test_special_dist_pytree(method, arg):
    def f(x):
        d = dist.Normal(np.zeros(1), np.ones(1))
        return getattr(d, method)(arg)

    jax.jit(f)(0)
    lax.map(f, np.ones(3))


def test_levy_lax_map_batched_scale_support():
    d = lax.map(lambda _: dist.Levy(2.0, np.ones(3), validate_args=True), np.ones(2))
    value = jnp.full((2, 3), 3.0)
    assert d.support(value).all()
    assert jnp.isfinite(d.log_prob(value)).all()


def test_expand_no_unnecessary_batch_shape_expansion():
    # ExpandedDistribution can mutate the `batch_shape` of
    # its base distribution in order to make ExpandedDistribution
    # mappable, see #684. However, this mutation should not take
    # place if no mapping operation is performed.

    for arg in (jnp.array(1.0), jnp.ones((2,)), jnp.ones((2, 2))):
        # Low level test: ensure that (tree_flatten o tree_unflatten)(expanded_dist)
        # amounts to an identity operation.
        d = dist.Normal(arg, arg).expand([10, 3, *arg.shape])
        roundtripped_d = type(d).tree_unflatten(*d.tree_flatten()[::-1])
        assert d.batch_shape == roundtripped_d.batch_shape
        assert d.base_dist.batch_shape == roundtripped_d.base_dist.batch_shape
        assert d.base_dist.event_shape == roundtripped_d.base_dist.event_shape
        assert jnp.allclose(d.base_dist.loc, roundtripped_d.base_dist.loc)
        assert jnp.allclose(d.base_dist.scale, roundtripped_d.base_dist.scale)

        # High-level test: `jax.jit`ting a function returning an ExpandedDistribution
        # (which involves an instance of the low-level case as it will transform
        #  the original function by adding some flattening and unflattening steps)
        # should return same object as its non-jitted equivalent.
        def bs(arg):
            return dist.Normal(arg, arg).expand([10, 3, *arg.shape])

        d = bs(arg)
        dj = jax.jit(bs)(arg)

        assert isinstance(d, dist.ExpandedDistribution)
        assert isinstance(dj, dist.ExpandedDistribution)

        assert d.batch_shape == dj.batch_shape
        assert d.base_dist.batch_shape == dj.base_dist.batch_shape
        assert d.base_dist.event_shape == dj.base_dist.event_shape
        assert jnp.allclose(d.base_dist.loc, dj.base_dist.loc)
        assert jnp.allclose(d.base_dist.scale, dj.base_dist.scale)


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)], ids=str)
def test_kl_delta_normal_shape(batch_shape):
    v = np.random.normal(size=batch_shape)
    loc = np.random.normal(size=batch_shape)
    scale = np.exp(np.random.normal(size=batch_shape))
    p = dist.Delta(v)
    q = dist.Normal(loc, scale)
    assert kl_divergence(p, q).shape == batch_shape


def test_kl_delta_normal():
    v = np.random.normal()
    loc = np.random.normal()
    scale = np.exp(np.random.normal())
    p = dist.Delta(v, 10.0)
    q = dist.Normal(loc, scale)
    assert_allclose(kl_divergence(p, q), 10.0 - q.log_prob(v))


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)], ids=str)
@pytest.mark.parametrize("event_shape", [(), (4,), (2, 3)], ids=str)
def test_kl_independent_normal(batch_shape, event_shape):
    shape = batch_shape + event_shape
    p = dist.Normal(np.random.normal(size=shape), np.exp(np.random.normal(size=shape)))
    q = dist.Normal(np.random.normal(size=shape), np.exp(np.random.normal(size=shape)))
    actual = kl_divergence(
        dist.Independent(p, len(event_shape)), dist.Independent(q, len(event_shape))
    )
    expected = sum_rightmost(kl_divergence(p, q), len(event_shape))
    assert_allclose(actual, expected)


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)], ids=str)
@pytest.mark.parametrize("event_shape", [(), (4,), (2, 3)], ids=str)
def test_kl_expanded_normal(batch_shape, event_shape):
    shape = batch_shape + event_shape
    p = dist.Normal(np.random.normal(), np.exp(np.random.normal())).expand(shape)
    q = dist.Normal(np.random.normal(), np.exp(np.random.normal())).expand(shape)
    actual = kl_divergence(
        dist.Independent(p, len(event_shape)), dist.Independent(q, len(event_shape))
    )
    expected = sum_rightmost(kl_divergence(p, q), len(event_shape))
    assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "batch_shape_p, batch_shape_q",
    [
        ((1,), (1,)),
        ((2, 3), (2, 3)),
        ((5, 1, 3), (2, 3)),
        ((1, 3), (5, 2, 3)),
    ],
    ids=str,
)
@pytest.mark.parametrize("single_scale_p", [False, True], ids=str)
@pytest.mark.parametrize("single_loc_p", [False, True], ids=str)
@pytest.mark.parametrize("single_scale_q", [False, True], ids=str)
@pytest.mark.parametrize("single_loc_q", [False, True], ids=str)
def test_kl_multivariate_normal_consistency_with_independent_normals(
    batch_shape_p,
    batch_shape_q,
    single_scale_p,
    single_loc_p,
    single_scale_q,
    single_loc_q,
):
    event_shape = (5,)

    def make_dists(loc_batch_shape, scales_batch_shape):
        mus = np.random.normal(size=loc_batch_shape + event_shape)
        scales = np.exp(np.random.normal(size=scales_batch_shape + event_shape) * 0.1)

        def diagonalize(v, ignore_axes: int):
            if ignore_axes == 0:
                return jnp.diag(v)
            return vmap(diagonalize, in_axes=(0, None))(v, ignore_axes - 1)

        scale_tril = diagonalize(scales, len(scales_batch_shape))
        return (
            dist.Normal(mus, scales).to_event(len(event_shape)),
            dist.MultivariateNormal(mus, scale_tril=scale_tril),
        )

    p_uni, p_mvn = make_dists(
        () if single_loc_p else batch_shape_p, () if single_scale_p else batch_shape_p
    )
    q_uni, q_mvn = make_dists(
        () if single_loc_q else batch_shape_q, () if single_scale_q else batch_shape_q
    )

    actual = kl_divergence(p_mvn, q_mvn)
    expected = kl_divergence(p_uni, q_uni)
    assert_allclose(actual, expected, atol=1e-5)


def test_kl_multivariate_normal_nondiagonal_covariance():
    p_mvn = dist.MultivariateNormal(np.zeros(2), covariance_matrix=np.eye(2))
    q_mvn = dist.MultivariateNormal(
        np.ones(2), covariance_matrix=np.array([[2, 0.8], [0.8, 0.5]])
    )

    actual = kl_divergence(p_mvn, q_mvn)
    expected = 3.21138
    assert_allclose(actual, expected, atol=2e-5)


@pytest.mark.parametrize("shape", [(2, 3)], ids=str)
@pytest.mark.parametrize(
    "p_dist, q_dist",
    [
        (dist.Beta, dist.Beta),
        (dist.Gamma, dist.Gamma),
        (dist.Kumaraswamy, dist.Beta),
        (dist.Normal, dist.Normal),
        (dist.Weibull, dist.Gamma),
    ],
)
def test_kl_univariate(shape, p_dist, q_dist):
    def make_dist(dist_class):
        params = {}
        for k, c in dist_class.arg_constraints.items():
            if c is constraints.real:
                params[k] = np.random.normal(size=shape)
            elif c is constraints.positive:
                params[k] = np.exp(np.random.normal(size=shape))
            else:
                raise ValueError(f"Missing pattern for param {k}.")
        return dist_class(**params)

    p = make_dist(p_dist)
    q = make_dist(q_dist)
    actual = kl_divergence(p, q)
    x = p.sample(random.key(0), (10000,)).copy()
    expected = jnp.mean((p.log_prob(x) - q.log_prob(x)), 0)
    assert_allclose(actual, expected, rtol=0.05)


@pytest.mark.parametrize("q", [[0.5, 0.5, 0.0], [0.25, 0.25, 0.5]])
def test_kl_categorical_masked_logit_grad(q):
    def loss(x):
        probs = jax.nn.softmax(jnp.array([x, 0.0, -jnp.inf]))
        return kl_divergence(dist.Categorical(probs), dist.Categorical(jnp.array(q)))

    x = math.log(3.0)
    value, derivative = jax.value_and_grad(loss)(x)
    assert_allclose(value, osp.entropy([0.75, 0.25, 0.0], q), rtol=1e-6)
    # The masked logit never contributes. Since q[0] == q[1], dKL/dx = x p0 p1.
    assert_allclose(derivative, x * 0.75 * 0.25, rtol=1e-6)


def test_kl_categorical_support_mismatch():
    p = dist.Categorical(jnp.array([[1.0, 0.0], [0.5, 0.5]]))
    q = dist.Categorical(jnp.array([1.0, 0.0]))
    assert_array_equal(kl_divergence(p, q), [0.0, jnp.inf])


def test_kl_kumaraswamy_beta_reference_values():
    # Reference values from adaptive quadrature in 50-digit arithmetic (mpmath).
    # Kumaraswamy(1, 1) is Uniform(0, 1). A small concentration0 makes the
    # series expansion of E[log(1 - X)] converge slowly, so a truncated series
    # underestimates these by 7-70%.
    params = np.array(
        [
            [1.0, 1.0, 2.0, 5.0],
            [1.5, 0.9, 1.3, 2.2],
            [0.5, 0.5, 2.0, 2.0],
            [5.0, 0.2, 1.0, 1.5],
            [10.0, 10.0, 3.0, 3.0],
        ]
    )
    expected = np.array(
        [1.5988026183, 0.7534339436, 1.1701621257, 6.6196577039, 1.1635868586]
    )
    a, b, alpha, beta = params.T

    def kl(a, b, alpha, beta):
        return kl_divergence(dist.Kumaraswamy(a, b), dist.Beta(alpha, beta))

    assert_allclose(kl(a, b, alpha, beta), expected, rtol=1e-5)
    grads = jax.grad(lambda *args: kl(*args).sum(), argnums=(0, 1, 2, 3))(
        a, b, alpha, beta
    )
    assert all(np.all(np.isfinite(g)) for g in grads)


@pytest.mark.parametrize("shape", [(3, 2, 10), (3, 2, 11), (10,), (11,)], ids=str)
def test_kl_circulant_normal_consistency(shape: tuple) -> None:
    key1, key2, key3, key4 = random.split(random.key(9), 4)
    p = dist.Normal(random.normal(key1, shape), random.gamma(key2, 3, shape)).to_event(
        1
    )
    # covariance_rfft = jnp.exp(-jnp.arange(shape[-1] // 2 + 1))
    covariance_rfft = random.gamma(key4, 10, shape[:-1] + (shape[-1] // 2 + 1,)) / 10
    q = dist.CirculantNormal(
        random.normal(key3, shape), covariance_rfft=covariance_rfft
    )
    actual = kl_divergence(p, q)
    expected = kl_divergence(
        dist.MultivariateNormal(p.mean, jnp.eye(shape[-1]) * p.variance[..., None]),
        dist.MultivariateNormal(q.mean, q.covariance_matrix),
    )
    assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("shape", [(4,), (2, 3)], ids=str)
def test_kl_dirichlet_dirichlet(shape):
    p = dist.Dirichlet(np.exp(np.random.normal(size=shape)))
    q = dist.Dirichlet(np.exp(np.random.normal(size=shape)))
    actual = kl_divergence(p, q)
    x = p.sample(random.key(0), (10_000,)).copy()
    expected = jnp.mean((p.log_prob(x) - q.log_prob(x)), 0)
    assert_allclose(actual, expected, rtol=0.05)


def test_vmapped_binomial_p0():
    # test that vmapped binomial with p = 0 does not have an infinite loop
    def sample_binomial_withp0(key):
        n = 2 * (random.uniform(key) > 0.5)
        _, key = random.split(key)
        return dist.Binomial(total_count=n, probs=0).sample(key)

    jax.vmap(sample_binomial_withp0)(random.split(random.key(0), 1))


def _get_vmappable_dist_init_params(jax_dist):
    if jax_dist.__name__ == ("_TruncatedCauchy"):
        return [2, 3]
    elif jax_dist.__name__ == ("_TruncatedNormal"):
        return [2, 3]
    elif jax_dist.__name__ == ("_TruncatedGamma"):
        return [2, 3]
    elif jax_dist.__name__ == ("_LeftCensoredHalfNormal"):
        return [1]
    elif jax_dist.__name__ == ("_RightCensoredWeibull"):
        return [2]
    elif jax_dist.__name__ == ("_LeftCensoredNormal"):
        return [2]
    elif jax_dist.__name__ == ("_RightCensoredNormal"):
        return [2]
    elif jax_dist.__name__ == ("_LeftCensoredPoisson"):
        return [1]
    elif jax_dist.__name__ == ("_RightCensoredPoisson"):
        return [1]
    elif jax_dist.__name__ == ("_IntervalCensoredNormal"):
        return [2, 3]
    elif jax_dist.__name__ == ("_IntervalCensoredWeibull"):
        return [2, 3]
    elif jax_dist.__name__ == ("_IntervalCensoredPoisson"):
        return [1, 2]
    elif issubclass(jax_dist, dist.Distribution):
        init_parameters = list(inspect.signature(jax_dist.__init__).parameters.keys())[
            1:
        ]
        vmap_over_parameters = list(
            inspect.signature(vmap_over.dispatch(jax_dist)).parameters.keys()
        )[1:]
        return list(
            [
                i
                for i, name in enumerate(init_parameters)
                if name in vmap_over_parameters
            ]
        )
    else:
        raise ValueError


def _allclose_or_equal(a1, a2):
    if isinstance(a1, np.ndarray):
        return np.allclose(a2, a1)
    elif isinstance(a1, jnp.ndarray):
        return jnp.allclose(a2, a1)
    elif isinstance(a1, csr_matrix):
        return np.allclose(a2.todense(), a1.todense())
    else:
        return a2 == a1 or a2 is a1


def _tree_equal(t1, t2):
    t = jax.tree.map(_allclose_or_equal, t1, t2)
    return jnp.all(jax.flatten_util.ravel_pytree(t)[0])


@pytest.mark.parametrize(
    "jax_dist, sp_dist, params", CONTINUOUS + DISCRETE + DIRECTIONAL
)
def test_vmap_dist(jax_dist, sp_dist, params):
    param_names = list(inspect.signature(jax_dist).parameters.keys())
    vmappable_param_idxs = _get_vmappable_dist_init_params(jax_dist)
    vmappable_param_idxs = vmappable_param_idxs[: len(params)]

    if len(vmappable_param_idxs) == 0:
        return

    def make_jax_dist(*params):
        return jax_dist(*params)

    def sample(d: dist.Distribution):
        return d.sample(random.key(0))

    d = make_jax_dist(*params)

    if isinstance(d, _SparseCAR) and d.is_sparse:
        # In this case, since csr arrays are not jittable,
        # _SparseCAR has a csr_matrix as part of its pytree
        # definition (not as a pytree leaf). This causes pytree
        # operations like jax.tree.map to fail, since these functions
        # compare the pytree def of each of the arguments using ==
        # which is ambiguous for array-like objects.
        return

    in_out_axes_cases = [
        # vmap over all args
        (
            tuple(0 if i in vmappable_param_idxs else None for i in range(len(params))),
            0,
        ),
        # vmap over a single arg, out over all attributes of a distribution
        *(
            ([0 if i == idx else None for i in range(len(params))], 0)
            for idx in vmappable_param_idxs
            if params[idx] is not None
        ),
        # vmap over a single arg, out over the associated attribute of the distribution
        *(
            (
                [0 if i == idx else None for i in range(len(params))],
                vmap_over(d, **{param_names[idx]: 0}),
            )
            for idx in vmappable_param_idxs
            if params[idx] is not None
        ),
        # vmap over a single arg, axis=1, (out single attribute, axis=1)
        *(
            (
                [1 if i == idx else None for i in range(len(params))],
                vmap_over(d, **{param_names[idx]: 1}),
            )
            for idx in vmappable_param_idxs
            if isinstance(params[idx], jnp.ndarray)
            and jnp.array(params[idx]).ndim > 0
            # skip this distribution because _GeneralMixture.__init__ turns
            # 1d inputs into 0d attributes, thus breaks the expectations of
            # the vmapping test case where in_axes=1, only done for rank>=1 tensors.
            and jax_dist is not _GeneralMixture
        ),
    ]

    for in_axes, out_axes in in_out_axes_cases:
        batched_params = [
            (
                jax.tree.map(lambda x: jnp.expand_dims(x, ax), arg)
                if isinstance(ax, int)
                else arg
            )
            for arg, ax in zip(params, in_axes)
        ]
        # Recreate the jax_dist to avoid side effects coming from `d.sample`
        # triggering lazy_property computations, which, in a few cases, break
        # vmap_over's expectations regarding existing attributes to be vmapped.
        d = make_jax_dist(*params)
        batched_d = jax.vmap(make_jax_dist, in_axes=in_axes, out_axes=out_axes)(
            *batched_params
        )
        eq = vmap(lambda x, y: _tree_equal(x, y), in_axes=(out_axes, None))(
            batched_d, d
        )
        assert eq == jnp.array([True])

        samples_dist = sample(d)
        samples_batched_dist = jax.vmap(sample, in_axes=(out_axes,))(batched_d)
        assert samples_batched_dist.shape == (1, *samples_dist.shape)


def test_vmap_validate_args():
    # Test for #1684: vmapping distributions would work when `validate_args=True`
    v_dist = jax.vmap(
        lambda loc, scale: dist.Normal(loc=loc, scale=scale, validate_args=True),
        in_axes=(0, 0),
    )(jnp.zeros((2,)), jnp.zeros((2,)))

    # non-regression test
    v_dist = jax.vmap(
        lambda loc, scale: dist.Normal(loc=loc, scale=scale, validate_args=False),
        in_axes=(0, 0),
    )(jnp.zeros((2,)), jnp.zeros((2,)))
    assert not v_dist._validate_args


def test_promote_batch_shape_shares_data_and_preserves_input():
    loc = jnp.zeros((2, 3))
    d = jax.vmap(lambda loc: dist.Normal(loc, 1.0))(loc)
    assert d.batch_shape == (3,)

    promoted = promote_batch_shape(d)
    assert promoted.batch_shape == (2, 3)
    # parameter arrays are shared, not copied
    assert promoted.loc is d.loc
    # the input distribution is not mutated
    assert d.batch_shape == (3,)


def test_promote_batch_shape_expanded_preserves_input():
    loc = jnp.zeros((2, 3))
    d = jax.vmap(lambda loc: dist.Normal(loc, 1.0).expand((4, 3)))(loc)
    assert d.batch_shape == (4, 3)

    promoted = promote_batch_shape(d)
    assert promoted.batch_shape == (2, 4, 3)
    assert promoted.log_prob(jnp.zeros((2, 4, 3))).shape == (2, 4, 3)
    # the input distribution and its base distribution are not mutated
    assert d.batch_shape == (4, 3)
    assert d.base_dist.batch_shape == (3,)


def test_explicit_validate_args():
    # Check validation passes for valid parameters.
    d = dist.Normal(0, 1, validate_args=False)
    d.validate_args()

    # Check validation fails for invalid parameters.
    d = dist.Normal(0, -1, validate_args=False)
    with pytest.raises(ValueError, match="got invalid scale parameter"):
        d.validate_args()

    # Check validation is skipped for strict=False and raises an error for strict=True.
    jitted = jax.jit(
        lambda d, strict: d.validate_args(strict), static_argnames=["strict"]
    )
    jitted(d, False)
    with pytest.raises(RuntimeError, match="Cannot validate arguments"):
        jitted(d, True)


def test_get_args():
    # Test that we only pick up parameters that were supplied or derived by the
    # constructor.
    d = dist.MultivariateNormal(precision_matrix=jnp.eye(3))
    assert set(d.get_args()) == {"loc", "precision_matrix", "scale_tril"}


@pytest.mark.parametrize("total_count", [0, 3, 10, 3.0])
@pytest.mark.parametrize("sample_shape", [(), (4,)])
def test_multinomial_scalar_total_count_max(total_count, sample_shape):
    d = dist.Multinomial(total_count, jnp.array([0.2, 0.5, 0.3]), total_count_max=10)
    samples = d.sample(random.key(0), sample_shape)
    assert samples.shape == sample_shape + (3,)
    assert d.support.check(samples).all()
    if isinstance(total_count, int):
        assert jnp.issubdtype(samples.dtype, jnp.integer)


def test_dirichlet_multinomial_scalar_total_count_max():
    d = dist.DirichletMultinomial(jnp.ones(3), 3, total_count_max=10)
    assert d.support.check(d.sample(random.key(0))).all()


def test_multinomial_abstract_total_count():
    probs = jnp.array([0.2, 0.5, 0.3])
    key = random.key(0)

    def f(x):
        total_count = x.sum(-1)
        return dist.Multinomial(total_count, probs=probs, total_count_max=10).sample(
            key
        )

    x = dist.Multinomial(10, probs).sample(key)
    y = jax.jit(f)(x)
    assert_allclose(x, y, rtol=1e-6)


def test_dirichlet_multinomial_abstract_total_count():
    probs = jnp.array([0.2, 0.5, 0.3])
    key = random.key(0)

    def f(x):
        total_count = x.sum(-1)
        return dist.DirichletMultinomial(
            concentration=probs,
            total_count=total_count,
            total_count_max=10,  # fails on 0.18.0
        ).sample(key)

    x = dist.DirichletMultinomial(concentration=probs, total_count=10).sample(key)
    y = jax.jit(f)(x)
    assert_allclose(x, y, rtol=1e-6)


def test_studentt_log_cdf():
    df = np.array([1.0, 1.5, 3.0, 30.0, 200.0])[:, None]
    # Includes the points +-2, where the method of evaluation changes.
    value = np.array([-30.0, -5.0, -2.0, -1.0, 0.0, 0.5, 2.0, 3.0, 10.0])
    df, value = np.broadcast_arrays(df, value)
    expected = np.log(osp.t.cdf(value, df))
    assert_allclose(studentt_log_cdf(df, value), expected, rtol=1e-5, atol=1e-6)

    grad_df, grad_value = grad(lambda *x: studentt_log_cdf(*x).sum(), (0, 1))(df, value)
    assert_allclose(
        grad_value, np.exp(osp.t.logpdf(value, df) - expected), rtol=1e-4, atol=1e-6
    )
    eps = 1e-5 * df
    difference = np.log(osp.t.cdf(value, df + eps)) - np.log(osp.t.cdf(value, df - eps))
    assert_allclose(grad_df, difference / (2 * eps), rtol=1e-3, atol=1e-5)


def _skew_multivariate_student_t_reference(value, df, loc, scale_tril, skewness):
    value, loc, skewness = (np.asarray(x, float) for x in (value, loc, skewness))
    scale_matrix = scale_tril @ scale_tril.T
    diff, d = value - loc, scale_tril.shape[-1]
    scaled = skewness / np.sqrt(np.diag(scale_matrix))
    quad = diff @ np.linalg.solve(scale_matrix, diff)
    arg = scaled @ diff * np.sqrt((df + d) / (df + quad))
    return (
        np.log(2.0)
        + osp.multivariate_t(loc, scale_matrix, df=df).logpdf(value)
        + np.log(osp.t.cdf(arg, df + d))
    )


def test_skew_multivariate_student_t_large_df():
    # The skew-normal limit, with a float32 `gammaln` difference off by ~0.3.
    df, skewness = 1e7, np.array([3.0])
    d = dist.SkewMultivariateStudentT(df, 0.0, np.array([[2.0]]), skewness)
    normal = osp.skewnorm(3.0, scale=2.0)
    value = np.linspace(-3.0, 8.0, 12)
    assert_allclose(d.log_prob(value[:, None]), normal.logpdf(value), rtol=1e-4)
    assert_allclose(d.mean, [normal.mean()], rtol=1e-5)
    assert_allclose(d.variance, [normal.var()], rtol=1e-5)


def test_skew_multivariate_student_t_sample_moments():
    scale_tril = np.array([[1.0, 0.0], [0.5, 1.2]])
    skewness = np.array([3.0, -1.0])
    d = dist.SkewMultivariateStudentT(12.0, np.ones(2), scale_tril, skewness)
    samples = np.asarray(d.sample(random.key(1), (200_000,)))
    assert_allclose(samples.mean(0), d.mean, atol=0.02)
    assert_allclose(np.cov(samples.T), d.covariance_matrix, atol=0.04)
    assert_allclose(jnp.diagonal(d.covariance_matrix), d.variance, rtol=1e-5)

    # The sampler and the moments share code, so also check the moments against
    # the density, by importance sampling.
    mvt = dist.MultivariateStudentT(12.0, np.ones(2), scale_tril)
    x = np.asarray(mvt.sample(random.key(2), (200_000,)))
    w = np.exp(d.log_prob(x) - mvt.log_prob(x))
    assert_allclose(w.mean(), 1.0, atol=0.01)
    assert_allclose(np.average(x, 0, w), d.mean, atol=0.02)
    assert_allclose(np.cov(x.T, aweights=w), d.covariance_matrix, atol=0.04)


def test_skew_multivariate_student_t_undefined_moments():
    d = dist.SkewMultivariateStudentT(
        np.array([0.5, 1.5, 3.0]), 0.0, np.array([[1.0]]), np.array([1.0])
    )
    assert_array_equal(jnp.isinf(d.mean[:, 0]), [True, False, False])
    assert_array_equal(jnp.isnan(d.variance[:, 0]), [True, False, False])
    assert_array_equal(jnp.isinf(d.variance[:, 0]), [False, True, False])
    assert_array_equal(d.covariance_matrix[:, 0], d.variance)


def test_skew_multivariate_student_t_independent_batch_samples():
    # A shared df must not share the mixing variable across the batch.
    d = dist.SkewMultivariateStudentT(1.0, np.zeros((2, 1)), np.eye(1), np.ones(1))
    samples = np.log(np.abs(d.sample(random.key(0), (20_000,))[..., 0]))
    assert abs(np.corrcoef(samples.T)[0, 1]) < 0.03


@pytest.mark.parametrize(
    "df, value, skewness",
    [
        (100.0, (-20.0, -20.0), (5.0, 5.0)),  # the cdf underflows in float32
        (0.5, (1e3, 1e3), (1e3, 1e3)),
        (5.0, (1.0, -1.0), (1e5, 1e5)),
    ],
)
def test_skew_multivariate_student_t_stability(df, value, skewness):
    scale_tril = np.array([[1.0, 0.0], [0.5, 1.0]])
    params = (df, np.zeros(2), scale_tril, np.array(skewness))
    value = np.array(value)

    def log_prob(value, *params):
        return dist.SkewMultivariateStudentT(*params).log_prob(value)

    def total_sample(*params):
        d = dist.SkewMultivariateStudentT(*params)
        return d.sample(random.key(0), (5,)).sum()

    reference = _skew_multivariate_student_t_reference
    assert_allclose(log_prob(value, *params), reference(value, *params), rtol=1e-5)

    grads = grad(log_prob, (0, 1, 2, 3, 4))(value, *params)
    for g in (*grads, *grad(total_sample, (0, 1, 2, 3))(*params)):
        assert jnp.all(jnp.isfinite(g))

    # Compare with central differences of the float64 reference.
    args = (value, *params)
    for i in (0, 1, 2, 4):
        for j in np.ndindex(np.shape(args[i])):
            step = 1e-6 * max(1.0, abs(np.asarray(args[i])[j]))
            shifted = []
            for sign in (1, -1):
                new = np.array(args[i], float)
                new[j] += sign * step
                shifted.append(reference(*args[:i], new, *args[i + 1 :]))
            expected = (shifted[0] - shifted[1]) / (2 * step)
            assert_allclose(grads[i][j], expected, rtol=1e-3, atol=1e-4)


def test_skew_multivariate_student_t_vmap_log_prob():
    # `batch_shape` is static, so it is stale once the parameters are unbatched
    loc = np.arange(6.0).reshape((3, 2))
    scale_tril = np.broadcast_to(np.array([[1.0, 0.0], [0.5, 1.2]]), (3, 2, 2))
    df = np.array([3.0, 5.0, 9.0])
    d = dist.SkewMultivariateStudentT(df, loc, scale_tril, loc - 2.0)
    actual = vmap(lambda d, x: d.log_prob(x))(d, loc)
    assert_allclose(actual, d.log_prob(loc), rtol=1e-6)


@pytest.mark.parametrize(
    "df_batch, loc_batch, tril_batch, skew_batch",
    [((), (4, 1), (3,), ()), ((1,), (), (4, 3), (4, 1))],
)
def test_skew_multivariate_student_t_broadcasting(
    df_batch, loc_batch, tril_batch, skew_batch
):
    rng = np.random.default_rng(0)
    df = rng.uniform(3.0, 8.0, size=df_batch)
    loc = rng.normal(size=loc_batch + (2,))
    scale_tril = np.tril(rng.uniform(0.5, 1.5, size=tril_batch + (2, 2)))
    skewness = rng.normal(size=skew_batch + (2,))
    value = rng.normal(size=(5, 4, 1, 2))
    params = (df, loc, scale_tril, skewness)

    d = dist.SkewMultivariateStudentT(*params)
    batch_shape = np.broadcast_shapes(df_batch, loc_batch, tril_batch, skew_batch)
    assert d.batch_shape == batch_shape
    assert d.sample(random.key(0), (7,)).shape == (7, *batch_shape, 2)
    assert d.mean.shape == d.variance.shape == (*batch_shape, 2)
    assert d.covariance_matrix.shape == (*batch_shape, 2, 2)

    actual = d.log_prob(value)
    shape = np.broadcast_shapes((5, 4, 1), batch_shape)
    assert actual.shape == shape
    full = [
        np.broadcast_to(x, shape + event)
        for x, event in zip((value, *params), ((2,), (), (2,), (2, 2), (2,)))
    ]
    expected = np.empty(shape)
    for i in np.ndindex(*shape):
        expected[i] = _skew_multivariate_student_t_reference(*(x[i] for x in full))
    assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_normal_log_cdf():
    # test if log_cdf method agrees with jax.scipy.stats.norm.logcdf
    # and if exp(log_cdf) agrees with cdf
    loc = jnp.array([[0.0, -10.0, 20.0]])
    scale = jnp.array([[1, 5, 7]])
    values = jnp.linspace(-5, 5, 100).reshape(-1, 1)
    numpyro_log_cdf = dist.Normal(loc=loc, scale=scale).log_cdf(values)
    numpyro_cdf = dist.Normal(loc=loc, scale=scale).cdf(values)
    jax_log_cdf = jax_norm.logcdf(loc=loc, scale=scale, x=values)
    assert_allclose(numpyro_log_cdf, jax_log_cdf)
    assert_allclose(jnp.exp(numpyro_log_cdf), numpyro_cdf, rtol=1e-6)


@pytest.mark.parametrize(
    "value",
    [
        -15.0,
        np.array([[-15.0], [-10.0], [-5.0]]),
        np.array([[[-15.0], [-10.0], [-5.0]], [[-14.0], [-9.0], [-4.0]]]),
    ],
)
def test_truncated_normal_log_prob_in_tail(value):
    # define set of distributions truncated in tail of distribution
    loc = 1.35
    scale = jnp.geomspace(0.01, 1, 10)
    low, high = (-20, -1.0)
    a, b = (low - loc) / scale, (high - loc) / scale  # rescale for jax input

    numpyro_log_prob = dist.TruncatedNormal(loc, scale, low=low, high=high).log_prob(
        value
    )
    jax_log_prob = jax_truncnorm.logpdf(value, loc=loc, scale=scale, a=a, b=b)
    assert_allclose(numpyro_log_prob, jax_log_prob, rtol=1e-06)


def test_sample_truncated_normal_in_tail():
    # test, if samples from distributions truncated in
    # tail of distribution returns any inf's
    tail_dist = dist.TruncatedNormal(loc=0, scale=1, low=-16, high=-15)
    samples = tail_dist.sample(random.key(0), sample_shape=(10_000,))
    assert ~jnp.isinf(samples).any()


@jax.enable_custom_prng()
def test_jax_custom_prng():
    samples = dist.Normal(0, 5).sample(random.key(0), sample_shape=(1000,))
    assert ~jnp.isinf(samples).any()


def _assert_not_jax_issue_19885(
    capfd: pytest.CaptureFixture, func: Callable, *args, **kwargs
) -> None:
    # jit-ing identity plus matrix multiplication leads to performance degradation as
    # discussed in https://github.com/jax-ml/jax/issues/19885. This assertion verifies
    # that the issue does not affect performance in numpyro.
    for jit in [True, False]:
        result = jax.jit(func)(*args, **kwargs)
        block_until_ready = getattr(result, "block_until_ready", None)
        if block_until_ready:
            result = block_until_ready()
        _, err = capfd.readouterr()
        assert "MatMul reference implementation being executed" not in err, (
            f"jit: {jit}"
        )
    return result


@pytest.mark.xfail
def test_jax_issue_19885(capfd: pytest.CaptureFixture) -> None:
    def func_with_warning(y) -> jnp.ndarray:
        return jnp.identity(y.shape[-1]) + jnp.matmul(y, y)

    _assert_not_jax_issue_19885(capfd, func_with_warning, jnp.ones((20, 100, 100)))


def test_multivariate_student_t_independent_batch_samples():
    # Batch elements must not share draws when df has a smaller batch shape (#2547).
    d = dist.MultivariateStudentT(np.ones((2, 1)), np.zeros((3, 1)), np.eye(1))
    samples = np.asarray(d.sample(random.key(0), (20_000,))).reshape((-1, 6))
    correlation = np.corrcoef(np.log(np.abs(samples)).T)
    assert_allclose(correlation, np.eye(6), atol=0.04)


def test_lowrank_mvn_precision_matrix_square():
    factor = jnp.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    diagonal = jnp.array([1.0, 2.0, 3.0])
    distribution = dist.LowRankMultivariateNormal(jnp.zeros(3), factor, diagonal)
    assert_allclose(
        distribution.precision_matrix,
        jnp.linalg.inv(distribution.covariance_matrix),
        rtol=1e-5,
        atol=1e-6,
    )


def test_lowrank_mvn_19885(capfd: pytest.CaptureFixture) -> None:
    # Create parameters.
    batch_size = 100
    event_size = 200
    sample_size = 40
    rank = 40
    loc, cov_diag = random.normal(random.key(0), (2, batch_size, event_size))
    cov_diag = jnp.exp(cov_diag)
    cov_factor = random.normal(random.key(1), (batch_size, event_size, rank))

    distribution = _assert_not_jax_issue_19885(
        capfd, dist.LowRankMultivariateNormal, loc, cov_factor, cov_diag
    )
    x = _assert_not_jax_issue_19885(
        capfd,
        lambda x: distribution.sample(random.key(0), x.shape),
        jnp.empty(sample_size),
    )
    assert x.shape == (sample_size, batch_size, event_size)
    log_prob = _assert_not_jax_issue_19885(capfd, distribution.log_prob, x)
    assert log_prob.shape == (sample_size, batch_size)


def test_gaussian_random_walk_linear_recursive_equivalence():
    dist1 = dist.GaussianRandomWalk(3.7, 15)
    dist2 = dist.TransformedDistribution(
        dist.Normal(0, 3.7).expand([15, 1]).to_event(2),
        dist.transforms.RecursiveLinearTransform(jnp.eye(1)),
    )
    x1 = dist1.sample(random.key(7))
    x2 = dist2.sample(random.key(7))
    assert jnp.allclose(x1, x2.squeeze())
    assert jnp.allclose(dist1.log_prob(x1), dist2.log_prob(x2))


@pytest.mark.parametrize("conc", [1.0, 10.0, 1000.0, 10000.0])
def test_sine_bivariate_von_mises_norm(conc):
    dist = SineBivariateVonMises(0, 0, conc, conc, 0.0)
    num_samples = 500
    x = jnp.linspace(-jnp.pi, jnp.pi, num_samples)
    y = jnp.linspace(-jnp.pi, jnp.pi, num_samples)
    mesh = jnp.stack(jnp.meshgrid(x, y), axis=-1)
    integral_torus = (
        jnp.exp(dist.log_prob(mesh)) * (2 * jnp.pi) ** 2 / num_samples**2
    ).sum()
    assert jnp.allclose(integral_torus, 1.0, rtol=1e-2)


def test_gaussian_random_walk_state_space_equivalence():
    # Gaussian random walks are state space models with one state and unit transition
    # matrix. Here, we verify we get the expected results.
    scale = 0.3
    num_steps = 4
    d1 = dist.GaussianRandomWalk(scale, num_steps)
    d2 = dist.GaussianStateSpace(num_steps, jnp.eye(1), scale_tril=scale * jnp.eye(1))
    assert jnp.allclose(d1.variance, jnp.squeeze(d2.variance, axis=-1))

    key = jax.random.key(18)
    x1 = d1.sample(key, (3,))
    x2 = d2.sample(key, (3,))
    assert jnp.allclose(x1, jnp.squeeze(x2, axis=-1))

    assert jnp.allclose(d1.log_prob(x1), d2.log_prob(x2))


def test_consistent_pytree() -> None:
    def make_dist():
        return dist.MultivariateNormal(precision_matrix=jnp.eye(2))

    init = make_dist()
    # Access the covariance matrix to evaluate the lazy property.
    init.covariance_matrix
    assert "covariance_matrix" in init.__dict__

    # Run scan which validates that pytree structures are consistent.
    jax.lax.scan(lambda *_: (make_dist(), None), init, jnp.arange(7))


@pytest.mark.parametrize(
    "cls, data_fields, aux_fields",
    [
        (
            dist.Normal,
            ("loc", "scale"),
            ("_validate_args", "_batch_shape", "_event_shape"),
        ),
        # NegativeBinomial2 and its base GammaPoisson both declare "concentration"
        (
            dist.NegativeBinomial2,
            ("concentration", "rate", "_gamma"),
            ("_validate_args", "_batch_shape", "_event_shape"),
        ),
        (
            dist.CAR,
            ("loc", "correlation", "conditional_precision", "adj_matrix"),
            (
                "_validate_args",
                "is_sparse",
                "adj_matrix",
                "_batch_shape",
                "_event_shape",
            ),
        ),
        (
            dist.MaskedDistribution,
            ("base_dist", "_mask"),
            (
                "_validate_args",
                "_mask",
                "has_enumerate_support",
                "_batch_shape",
                "_event_shape",
            ),
        ),
    ],
)
def test_pytree_fields_follow_mro_order(cls, data_fields, aux_fields):
    """Pytree fields come out in MRO order (subclass fields first), deduplicated.

    The order must not depend on the string hash seed: a distribution then
    flattens identically in every process, so JAX's persistent compilation
    cache can reuse the programs jit lowers from it. The expected tuples pin
    the whole flattened layout, so adding a field to one of these classes
    fails this test; that is expected, and updating the tuple is the fix.
    """
    assert cls.gather_pytree_data_fields() == data_fields
    assert cls.gather_pytree_aux_fields() == aux_fields


def test_distribution_repr():
    result = repr(dist.Wishart(7, jnp.eye(5)).expand([3, 4]).to_event(1))
    assert "batch shape (3,)" in result
    assert "event shape (4, 5, 5)"


@pytest.mark.parametrize(
    "base_dist_class, base_params",
    [
        (dist.Normal, (0.0, 1.0)),
        (dist.Normal, (2.0, 0.5)),
        (dist.Cauchy, (0.0, 1.0)),
        (dist.Laplace, (0.0, 1.0)),
        (dist.Logistic, (0.0, 1.0)),
        (dist.StudentT, (2.0, 0.0, 1.0)),
    ],
)
@pytest.mark.parametrize("low", [-2.0, -1.0, 0.0])
def test_left_truncated_cdf(base_dist_class, base_params, low):
    """Test CDF for left truncated distributions."""
    base_dist = base_dist_class(*base_params)
    truncated_dist = dist.LeftTruncatedDistribution(base_dist, low)

    # Test points
    test_values = jnp.array([low - 1.0, low, low + 0.5, low + 1.0, low + 2.0])

    # Compute CDF
    cdf_values = truncated_dist.cdf(test_values)

    # Basic properties
    assert cdf_values.shape == test_values.shape
    assert jnp.all(cdf_values >= 0.0)
    assert jnp.all(cdf_values <= 1.0)

    # Values below truncation point should have CDF = 0
    assert_allclose(cdf_values[0], 0.0, atol=1e-6)

    # CDF should be monotonically increasing
    assert jnp.all(jnp.diff(cdf_values[1:]) >= -1e-6)  # Allow small numerical errors

    # Test consistency with icdf (inverse CDF)
    quantiles = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
    icdf_values = truncated_dist.icdf(quantiles)
    recovered_quantiles = truncated_dist.cdf(icdf_values)
    assert_allclose(recovered_quantiles, quantiles, atol=1e-5)


@pytest.mark.parametrize(
    "base_dist_class, base_params",
    [
        (dist.Normal, (0.0, 1.0)),
        (dist.Normal, (-1.0, 2.0)),
        (dist.Cauchy, (0.0, 1.0)),
        (dist.Laplace, (0.0, 1.0)),
        (dist.Logistic, (0.0, 1.0)),
        (dist.StudentT, (2.0, 0.0, 1.0)),
    ],
)
@pytest.mark.parametrize("high", [0.0, 1.0, 2.0])
def test_right_truncated_cdf(base_dist_class, base_params, high):
    """Test CDF for right truncated distributions."""
    base_dist = base_dist_class(*base_params)
    truncated_dist = dist.RightTruncatedDistribution(base_dist, high)

    # Test points
    test_values = jnp.array([high - 2.0, high - 1.0, high - 0.5, high, high + 1.0])

    # Compute CDF
    cdf_values = truncated_dist.cdf(test_values)

    # Basic properties
    assert cdf_values.shape == test_values.shape
    assert jnp.all(cdf_values >= 0.0)
    assert jnp.all(cdf_values <= 1.0)

    # Values above truncation point should have CDF = 1
    assert_allclose(cdf_values[-1], 1.0, atol=1e-6)

    # CDF should be monotonically increasing
    assert jnp.all(jnp.diff(cdf_values[:-1]) >= -1e-6)  # Allow small numerical errors

    # Test consistency with icdf (inverse CDF)
    quantiles = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
    icdf_values = truncated_dist.icdf(quantiles)
    recovered_quantiles = truncated_dist.cdf(icdf_values)
    assert_allclose(recovered_quantiles, quantiles, atol=1e-5)


@pytest.mark.parametrize(
    "base_dist_class, base_params",
    [
        (dist.Normal, (0.0, 1.0)),
        (dist.Normal, (1.0, 0.8)),
        (dist.Cauchy, (0.0, 1.0)),
        (dist.Laplace, (0.0, 1.0)),
        (dist.Logistic, (0.0, 1.0)),
        (dist.StudentT, (2.0, 0.0, 1.0)),
    ],
)
@pytest.mark.parametrize("low, high", [(-2.0, 2.0), (-1.0, 1.0), (0.0, 3.0)])
def test_two_sided_truncated_cdf(base_dist_class, base_params, low, high):
    """Test CDF for two-sided truncated distributions."""
    base_dist = base_dist_class(*base_params)
    truncated_dist = dist.TwoSidedTruncatedDistribution(base_dist, low, high)

    # Test points
    test_values = jnp.array([low - 1.0, low, (low + high) / 2, high, high + 1.0])

    # Compute CDF
    cdf_values = truncated_dist.cdf(test_values)

    # Basic properties
    assert cdf_values.shape == test_values.shape
    assert jnp.all(cdf_values >= 0.0)
    assert jnp.all(cdf_values <= 1.0)

    # Values below truncation point should have CDF = 0
    assert_allclose(cdf_values[0], 0.0, atol=1e-6)

    # Values above truncation point should have CDF = 1
    assert_allclose(cdf_values[-1], 1.0, atol=1e-6)

    # CDF should be monotonically increasing
    assert jnp.all(jnp.diff(cdf_values[1:-1]) >= -1e-6)  # Allow small numerical errors

    # Test consistency with icdf (inverse CDF)
    quantiles = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
    icdf_values = truncated_dist.icdf(quantiles)
    recovered_quantiles = truncated_dist.cdf(icdf_values)
    assert_allclose(recovered_quantiles, quantiles, atol=1e-5)


@pytest.mark.parametrize("loc, scale", [(0.0, 1.0), (2.0, 0.5), (-1.0, 2.0)])
@pytest.mark.parametrize(
    "low, high", [(-2.0, 2.0), (-1.0, 1.0), (0.0, 3.0), (None, 2.0), (-2.0, None)]
)
def test_truncated_normal_cdf_scipy_consistency(loc, scale, low, high):
    """Test consistency with scipy truncated normal CDF."""
    from jax.scipy.stats import truncnorm as jax_truncnorm

    # Create truncated normal distribution
    if low is None and high is None:
        pytest.skip("Cannot test when both bounds are None")

    if low is None:
        truncated_dist = dist.RightTruncatedDistribution(dist.Normal(loc, scale), high)
        a = -jnp.inf
        b = (high - loc) / scale
    elif high is None:
        truncated_dist = dist.LeftTruncatedDistribution(dist.Normal(loc, scale), low)
        a = (low - loc) / scale
        b = jnp.inf
    else:
        truncated_dist = dist.TwoSidedTruncatedDistribution(
            dist.Normal(loc, scale), low, high
        )
        a = (low - loc) / scale
        b = (high - loc) / scale

    # Test values within the truncation range
    if low is None:
        test_values = jnp.linspace(high - 3 * scale, high - 0.1 * scale, 10)
    elif high is None:
        test_values = jnp.linspace(low + 0.1 * scale, low + 3 * scale, 10)
    else:
        test_values = jnp.linspace(
            low + 0.1 * (high - low), high - 0.1 * (high - low), 10
        )

    # Compare CDFs
    numpyro_cdf = truncated_dist.cdf(test_values)
    jax_cdf = jax_truncnorm.cdf(test_values, a=a, b=b, loc=loc, scale=scale)

    assert_allclose(numpyro_cdf, jax_cdf, rtol=1e-5, atol=1e-6)


def test_truncated_cdf_edge_cases():
    """Test edge cases for truncated distribution CDFs."""
    base_dist = dist.Normal(0.0, 1.0)

    # Test with extreme truncation points
    left_truncated = dist.LeftTruncatedDistribution(base_dist, 5.0)  # Far in the tail
    right_truncated = dist.RightTruncatedDistribution(
        base_dist, -5.0
    )  # Far in the tail
    two_sided = dist.TwoSidedTruncatedDistribution(base_dist, -0.1, 0.1)  # Very narrow

    # Test that CDFs are well-behaved
    test_values = jnp.array([-10.0, 0.0, 10.0])

    left_cdf = left_truncated.cdf(test_values)
    assert jnp.all(jnp.isfinite(left_cdf))
    assert jnp.all(left_cdf >= 0.0) and jnp.all(left_cdf <= 1.0)

    right_cdf = right_truncated.cdf(test_values)
    assert jnp.all(jnp.isfinite(right_cdf))
    assert jnp.all(right_cdf >= 0.0) and jnp.all(right_cdf <= 1.0)

    two_sided_cdf = two_sided.cdf(test_values)
    assert jnp.all(jnp.isfinite(two_sided_cdf))
    assert jnp.all(two_sided_cdf >= 0.0) and jnp.all(two_sided_cdf <= 1.0)


@pytest.mark.parametrize("batch_shape", [(), (3,)])
def test_truncated_cdf_batch_shapes(batch_shape):
    """Test that CDF works correctly with batch shapes."""
    if batch_shape == ():
        loc = 0.0
        scale = 1.0
        low = -1.0
        high = 1.0
    else:
        loc = jnp.zeros(batch_shape)
        scale = jnp.ones(batch_shape)
        low = -jnp.ones(batch_shape)
        high = jnp.ones(batch_shape)

    base_dist = dist.Normal(loc, scale)
    truncated_dist = dist.TwoSidedTruncatedDistribution(base_dist, low, high)

    # Test with single value
    value = 0.0
    cdf_value = truncated_dist.cdf(value)
    assert cdf_value.shape == batch_shape

    # Test with multiple values - these should broadcast properly
    if batch_shape == ():
        values = jnp.array([-2.0, 0.0, 2.0])
        cdf_values = truncated_dist.cdf(values)
        expected_shape = values.shape
        assert cdf_values.shape == expected_shape
    else:
        # For batched case, test with single values to avoid broadcasting issues
        for value in [-2.0, 0.0, 2.0]:
            cdf_value = truncated_dist.cdf(value)
            assert cdf_value.shape == batch_shape


@pytest.mark.parametrize("value", [6.0, 6.5, 7.0])
def test_truncated_normal_upper_tail(value):
    # regression test for https://github.com/pyro-ppl/numpyro/issues/2330:
    # when the truncation interval lies in the upper tail, cdf(low) rounds
    # to 1 (e.g. in float32 at 6 standard deviations), which used to produce
    # nan cdfs and inf log probs.
    loc, scale, low, high = 0.0, 1.0, 6.0, 7.0
    a, b = (low - loc) / scale, (high - loc) / scale

    two_sided = dist.TwoSidedTruncatedDistribution(dist.Normal(loc, scale), low, high)
    left_truncated = dist.LeftTruncatedDistribution(dist.Normal(loc, scale), low)

    assert jnp.isfinite(two_sided.cdf(value))
    assert jnp.isfinite(two_sided.log_prob(value))
    assert jnp.isfinite(left_truncated.cdf(value))

    assert_allclose(
        two_sided.cdf(value),
        jax_truncnorm.cdf(value, a=a, b=b, loc=loc, scale=scale),
        rtol=1e-5,
        atol=1e-6,
    )
    assert_allclose(
        two_sided.log_prob(value),
        jax_truncnorm.logpdf(value, a=a, b=b, loc=loc, scale=scale),
        rtol=1e-5,
        atol=1e-5,
    )
    assert_allclose(
        left_truncated.cdf(value),
        jax_truncnorm.cdf(value, a=a, b=jnp.inf, loc=loc, scale=scale),
        rtol=1e-5,
        atol=1e-6,
    )


def test_truncated_normal_upper_tail_extreme():
    # when x64 is enabled, truncation up to 9 standard deviations is also
    # representable and should agree with scipy, see gh-2330.
    if jnp.result_type(float) == jnp.float32:
        pytest.skip("requires enabled x64")

    low, high = 9.0, 10.0
    two_sided = dist.TwoSidedTruncatedDistribution(dist.Normal(), low, high)
    left_truncated = dist.LeftTruncatedDistribution(dist.Normal(), low)
    for value in (9.0, 9.5, 9.9, 10.0):
        assert_allclose(
            two_sided.cdf(value), osp.truncnorm.cdf(value, low, high), rtol=1e-9
        )
        assert_allclose(
            two_sided.log_prob(value),
            osp.truncnorm.logpdf(value, low, high),
            rtol=1e-9,
        )
    assert_allclose(
        left_truncated.cdf(9.5), osp.truncnorm.cdf(9.5, low, jnp.inf), rtol=1e-9
    )

    grad_log_prob = jax.grad(lambda value: two_sided.log_prob(value))(9.5)
    assert jnp.isfinite(grad_log_prob)
    assert_allclose(grad_log_prob, -9.5, rtol=1e-9)


param_cens_dist = pytest.mark.parametrize(
    "base_dist_class, base_params",
    [
        (dist.Normal, (0.0, 1.0)),
        (dist.Normal, (2.0, 0.5)),
        (dist.Cauchy, (0.0, 1.0)),
        (dist.Laplace, (0.0, 1.0)),
        (dist.Logistic, (0.0, 1.0)),
        (dist.StudentT, (2.0, 0.0, 1.0)),
        (dist.HalfNormal, (1.0,)),
        (dist.Poisson, (1.0,)),
        (dist.GammaPoisson, (1, 1)),
        (dist.Weibull, (1.0, 1.0)),
    ],
)
param_censored = pytest.mark.parametrize("censored", [0.0, 1.0])
param_left_censored = pytest.mark.parametrize("left_censored", [0.0, 1.0])
param_right_censored = pytest.mark.parametrize("right_censored", [0.0, 1.0])


@param_cens_dist
@param_censored
def test_left_censored_logprob(base_dist_class, base_params, censored):
    """Test log_prob for left censored distributions."""
    base_dist = base_dist_class(*base_params)
    censored_dist = dist.LeftCensoredDistribution(base_dist, censored)

    # Test points
    test_values = base_dist.support.feasible_like(jnp.zeros((1,)))

    # Compute log_prob
    logp_values = censored_dist.log_prob(test_values)

    # Basic properties
    assert logp_values.shape == test_values.shape
    assert jnp.all(jnp.isfinite(logp_values))

    # for noncensored values, log_prob should match base distribution
    base_logp_values = base_dist.log_prob(test_values)
    # for censored values, log_prob should be log CDF of base distribution
    dtype = jnp.result_type(test_values, float)
    minval = 100.0 * jnp.finfo(dtype).tiny
    cdf_values = jnp.log(jnp.clip(base_dist.cdf(jnp.array(test_values)), minval, 1.0))
    base_diff = jnp.where(
        censored, logp_values - cdf_values, logp_values - base_logp_values
    )
    assert jnp.abs(base_diff).max() < 1e-6


@param_cens_dist
@param_censored
def test_right_censored_logprob(base_dist_class, base_params, censored):
    """Test log_prob for right censored distributions."""
    base_dist = base_dist_class(*base_params)
    censored_dist = dist.RightCensoredDistribution(base_dist, censored)

    # Test points
    test_values = base_dist.support.feasible_like(jnp.zeros((1,)))

    # Compute log_prob
    logp_values = censored_dist.log_prob(test_values)

    # Basic properties
    assert logp_values.shape == test_values.shape
    assert jnp.all(jnp.isfinite(logp_values))

    # for noncensored values, log_prob should match base distribution
    base_logp_values = base_dist.log_prob(test_values)
    # for censored values, log_prob should be log 1 - CDF of base distribution
    logS_values = jnp.log1p(-base_dist.cdf(test_values))
    base_diff = jnp.where(
        censored, logp_values - logS_values, logp_values - base_logp_values
    )
    assert jnp.abs(base_diff).max() < 1e-6


@param_cens_dist
@param_left_censored
@param_right_censored
def test_interval_censored_logprob(
    base_dist_class, base_params, left_censored, right_censored
):
    """Test log_prob for interval censored distributions."""
    base_dist = base_dist_class(*base_params)
    interval_censored_dist = dist.IntervalCensoredDistribution(
        base_dist, left_censored, right_censored
    )
    left_censored_dist = dist.LeftCensoredDistribution(base_dist, 1.0)
    right_censored_dist = dist.RightCensoredDistribution(base_dist, 1.0)

    # Test points
    test_values_lower = base_dist.support.feasible_like(jnp.zeros((1,)))
    test_values_upper = test_values_lower + 1
    test_values = jnp.stack([test_values_lower, test_values_upper], axis=-1)

    # Compute log_prob
    logp_values = interval_censored_dist.log_prob(test_values)
    # note: for left censoring, the value is cdf up to right point
    logp_values_left_lower = left_censored_dist.log_prob(test_values_lower)
    logp_values_left_upper = left_censored_dist.log_prob(test_values_upper)
    # note: for right censoring, the value is cdf from left point up to infinity
    logp_values_right_lower = right_censored_dist.log_prob(test_values_lower)
    logp_values_right_upper = right_censored_dist.log_prob(test_values_upper)

    # Basic properties
    assert logp_values.shape == test_values_lower.shape
    assert jnp.all(jnp.isfinite(logp_values))

    lc = jnp.array(left_censored, dtype=bool)
    rc = jnp.array(right_censored, dtype=bool)
    m_left = lc & ~rc
    m_right = rc & ~lc

    # For left censored points, log_prob should match left censored distribution, evaluated at right point
    # For right censored points, log_prob should match right censored distribution, evaluated at left point
    left_diff = jnp.where(m_left, logp_values - logp_values_left_upper, 0.0)
    right_diff = jnp.where(m_right, logp_values - logp_values_right_lower, 0.0)
    assert jnp.abs(left_diff).max() < 1e-6
    assert jnp.abs(right_diff).max() < 1e-6

    # for interval censored points, log_prob should be log CDF between left and right points,
    # evaluated at respective points
    # logp_left(x) = log CDF(x)
    # logp_right(y) = log (1 - CDF(y)) = log S(y)
    # logp_interval(x, y) = log (CDF(y) - CDF(x)) = log (exp(logp_left(y)) - exp(logp_right(x)))
    m_interval = (~lc) & (~rc)
    interval_comparison = jnp.log1p(
        -(jnp.exp(logp_values_right_upper) + jnp.exp(logp_values_left_lower))
    )
    interval_diff = jnp.where(m_interval, logp_values - interval_comparison, 0.0)
    assert jnp.abs(interval_diff).max() < 1e-5

    # for double censored points, log_prob should be log (1 - CDF between left and right points)
    # logp_double(x, y) = log (1 - (CDF(y) - CDF(x))) = log (1 - CDF(y) + CDF(x))
    m_double = lc & rc
    double_comparison = jnp.log(
        jnp.exp(logp_values_right_upper) + jnp.exp(logp_values_left_lower)
    )
    double_diff = jnp.where(m_double, logp_values - double_comparison, 0.0)
    assert jnp.abs(double_diff).max() < 1e-5


def test_censored_logprob_edge_cases():
    """Test edge cases for censored distributions."""
    base_dist = dist.Normal(0.0, 1.0)

    # Test with extreme censored points
    left_censored = dist.LeftCensoredDistribution(base_dist, 1)
    right_censored = dist.RightCensoredDistribution(base_dist, 1)

    # Test that logprobs are well-behaved on extreme values
    test_values = jnp.array([-10.0, 0.0, 10.0])

    left_logprob = left_censored.log_prob(test_values)
    assert jnp.all(jnp.isfinite(left_logprob))

    right_logprob = right_censored.log_prob(test_values)
    assert jnp.all(jnp.isfinite(right_logprob))


@param_left_censored
@param_right_censored
def test_interval_censored_logprob_edge_cases(left_censored, right_censored):
    """Test edge cases for interval censored distributions."""
    base_dist = dist.Normal(0.0, 1.0)

    # Test cases for interval censored data
    interval_censored = dist.IntervalCensoredDistribution(
        base_dist, left_censored, right_censored
    )
    test_values_interval = jnp.array(
        [
            [-10.0, -5.0],  # very negative
            [0.0, 0.5],  # small difference
            [0.0, 0.0],  # exact observation
            [5.0, 10.0],
        ]
    )  # very positive
    interval_logprob = interval_censored.log_prob(test_values_interval)
    assert jnp.all(jnp.isfinite(interval_logprob))


@pytest.mark.parametrize("batch_shape", [(), (3,)])
def test_censored_logprob_batch_shapes(batch_shape):
    """Test that log_prob works correctly with batch shapes."""
    if batch_shape == ():
        loc = 0.0
        scale = 1.0
        censored = 1.0
    else:
        loc = jnp.zeros(batch_shape)
        scale = jnp.ones(batch_shape)
        censored = jnp.ones(batch_shape)

    base_dist = dist.Normal(loc, scale)
    censored_dist = dist.RightCensoredDistribution(base_dist, censored)

    # Test with single value
    value = 0.0
    logp_value = censored_dist.log_prob(value)
    assert logp_value.shape == batch_shape

    # Test with multiple values - these should broadcast properly
    if batch_shape == ():
        values = jnp.array([-2.0, 0.0, 2.0])
        logp_values = censored_dist.log_prob(values)
        expected_shape = values.shape
        assert logp_values.shape == expected_shape
    else:
        # For batched case, test with single values to avoid broadcasting issues
        for value in [-2.0, 0.0, 2.0]:
            logp_value = censored_dist.log_prob(value)
            assert logp_value.shape == batch_shape


@pytest.mark.parametrize("batch_shape", [(), (3,)])
@param_left_censored
@param_right_censored
def test_interval_censored_logprob_batch_shapes(
    batch_shape, left_censored, right_censored
):
    """Test that log_prob works correctly with batch shapes."""
    if batch_shape == ():
        loc = 0.0
        scale = 1.0
        left_censored = 1.0
        right_censored = 1.0
    else:
        loc = jnp.zeros(batch_shape)
        scale = jnp.ones(batch_shape)
        left_censored = jnp.broadcast_to(left_censored, batch_shape)
        right_censored = jnp.broadcast_to(right_censored, batch_shape)

    base_dist = dist.Normal(loc, scale)
    censored_dist = dist.IntervalCensoredDistribution(
        base_dist, left_censored, right_censored
    )

    # Test with single value
    value_lower = 0.0
    value_upper = 1.0
    value = jnp.stack([value_lower, value_upper], axis=-1)
    logp_value = censored_dist.log_prob(value)
    assert logp_value.shape == batch_shape

    # Test with multiple values - these should broadcast properly
    if batch_shape == ():
        values_lower = jnp.array([-2.0, 0.0, 2.0])
        values_upper = values_lower + 1.0
        values = jnp.stack([values_lower, values_upper], axis=-1)
        logp_values = censored_dist.log_prob(values)
        expected_shape = values.shape[
            :-1
        ]  # input always has (lower, upper) bounds, log_prob does not
        assert logp_values.shape == expected_shape
    else:
        # For batched case, test with single values to avoid broadcasting issues
        for value_lower in [-2.0, 0.0, 2.0]:
            value_upper = value_lower + 1.0
            value = jnp.stack([value_lower, value_upper], axis=-1)
            logp_value = censored_dist.log_prob(value)
            assert logp_value.shape == batch_shape


def test_censored_broadcasting():
    # loc: (3,), censored: (2, 1) -> batch_shape: (2, 3)
    base_dist = dist.Normal(jnp.array([0.0, 1.0, 2.0]), 1.0)
    censored = jnp.array([[0], [1]])
    dist_obj = dist.LeftCensoredDistribution(base_dist, censored)
    assert dist_obj.batch_shape == (2, 3)

    # interval censored
    dist_obj = dist.IntervalCensoredDistribution(base_dist, censored, censored)
    assert dist_obj.batch_shape == (2, 3)

    # loc: (2, 1), censored: (3,) -> batch_shape: (2, 3)
    base_dist = dist.Normal(jnp.array([[0], [1]]), 1.0)
    censored = jnp.array([0.0, 1.0, 2.0])
    dist_obj = dist.LeftCensoredDistribution(base_dist, censored)
    assert dist_obj.batch_shape == (2, 3)

    # interval censored
    dist_obj = dist.IntervalCensoredDistribution(base_dist, censored, censored)
    assert dist_obj.batch_shape == (2, 3)


@pytest.mark.parametrize(
    "censored_class, censoring",
    [
        (dist.LeftCensoredDistribution, ([0, 1, 0],)),
        (dist.RightCensoredDistribution, ([0, 1, 0],)),
        (dist.IntervalCensoredDistribution, ([0, 1, 0], [0, 0, 1])),
    ],
)
def test_censored_validate_args_array_bounds(censored_class, censoring):
    base_dist = dist.Uniform(jnp.array([0.5, 1.0, 2.0]), jnp.array([3.0, 4.0, 5.0]))
    censoring = [jnp.array(c) for c in censoring]
    censored_dist = censored_class(base_dist, *censoring, validate_args=True)
    assert censored_dist.batch_shape == (3,)


def test_interval_censored_logprob_array_bounds():
    low, high = jnp.array([0.5, 1.0, 2.0]), jnp.array([3.0, 4.0, 5.0])
    left_censored, right_censored = jnp.array([0, 1, 0]), jnp.array([0, 0, 1])
    censored_dist = dist.IntervalCensoredDistribution(
        dist.Uniform(low, high), left_censored, right_censored
    )

    # one (lower, upper) pair is evaluated against every member of the batch
    cdf_lower = osp.uniform.cdf(2.1, low, high - low)
    cdf_upper = osp.uniform.cdf(2.5, low, high - low)
    expected = np.where(
        left_censored,
        np.log(cdf_upper),
        np.where(right_censored, np.log1p(-cdf_lower), np.log(cdf_upper - cdf_lower)),
    )
    value = jnp.array([2.1, 2.5])
    assert_allclose(censored_dist.log_prob(value), expected, rtol=1e-5)
    assert censored_dist.log_prob(jnp.broadcast_to(value, (4, 1, 2))).shape == (4, 3)


@param_left_censored
@param_right_censored
def test_censored_gradient(left_censored, right_censored):
    value = jnp.array([-1.0, 0.0, 1.0])

    def loss_loc_left(loc):
        base_dist = dist.Normal(loc, 1.0)
        censored_dist = dist.LeftCensoredDistribution(base_dist, left_censored)
        return censored_dist.log_prob(value).sum()

    grad_fn = jax.grad(loss_loc_left)
    grad = grad_fn(0.0)
    assert jnp.isfinite(grad)

    def loss_scale_left(scale):
        base_dist = dist.Normal(0.0, scale)
        censored_dist = dist.LeftCensoredDistribution(base_dist, left_censored)
        return censored_dist.log_prob(value).sum()

    grad_fn = jax.grad(loss_scale_left)
    grad = grad_fn(1.0)
    assert jnp.isfinite(grad)

    def loss_loc_right(loc):
        base_dist = dist.Normal(loc, 1.0)
        censored_dist = dist.RightCensoredDistribution(base_dist, right_censored)
        return censored_dist.log_prob(value).sum()

    grad_fn = jax.grad(loss_loc_right)
    grad = grad_fn(0.0)
    assert jnp.isfinite(grad)

    def loss_scale_right(scale):
        base_dist = dist.Normal(0.0, scale)
        censored_dist = dist.RightCensoredDistribution(base_dist, right_censored)
        return censored_dist.log_prob(value).sum()

    grad_fn = jax.grad(loss_scale_right)
    grad = grad_fn(1.0)
    assert jnp.isfinite(grad)

    # interval censored takes observations with (lower, upper)
    value_interval = jnp.stack([value, value + 1], axis=-1)

    def loss_loc_interval(loc):
        base_dist = dist.Normal(loc, 1.0)
        censored_dist = dist.IntervalCensoredDistribution(
            base_dist, left_censored, right_censored
        )
        return censored_dist.log_prob(value_interval).sum()

    grad_fn = jax.grad(loss_loc_interval)
    grad = grad_fn(0.0)
    assert jnp.isfinite(grad)

    def loss_scale_interval(scale):
        base_dist = dist.Normal(0.0, scale)
        censored_dist = dist.IntervalCensoredDistribution(
            base_dist, left_censored, right_censored
        )
        return censored_dist.log_prob(value_interval).sum()

    grad_fn = jax.grad(loss_scale_interval)
    grad = grad_fn(1.0)
    assert jnp.isfinite(grad)


@param_left_censored
@param_right_censored
def test_censored_sample_validity(left_censored, right_censored):
    rng_key = random.key(0)
    sample_shape = (1000,)

    base_dist = dist.Normal(0.0, 1.0)
    base_samples = base_dist.sample(rng_key, sample_shape)

    # Samples should match base distribution whether censored = 0 or 1
    right_censored_dist = dist.RightCensoredDistribution(base_dist, right_censored)
    right_censored_samples = right_censored_dist.sample(rng_key, sample_shape)

    assert all(jnp.abs(base_samples - right_censored_samples) < 1e-6)

    left_censored_dist = dist.LeftCensoredDistribution(base_dist, left_censored)
    left_censored_samples = left_censored_dist.sample(rng_key, sample_shape)

    assert all(jnp.abs(base_samples - left_censored_samples) < 1e-6)

    interval_censored_dist = dist.IntervalCensoredDistribution(
        base_dist, left_censored, right_censored
    )
    interval_censored_samples = interval_censored_dist.sample(rng_key, sample_shape)

    assert all(jnp.abs(base_samples - interval_censored_samples) < 1e-6)


def test_censored_sample_shape():
    # Check sample shapes also when broadcasting
    rng_key = random.key(0)
    censored = jnp.array([0.0, 1.0]).reshape((1, 2))
    base_dist = dist.Normal(jnp.zeros((3, 1)))
    sample_shape = (10, 4)
    expected_shape = sample_shape + (3, 2)

    censored_dist = dist.LeftCensoredDistribution(base_dist, censored)
    samples = censored_dist.sample(rng_key, sample_shape)
    assert samples.shape == expected_shape

    censored_dist = dist.RightCensoredDistribution(base_dist, censored)
    samples = censored_dist.sample(rng_key, sample_shape)
    assert samples.shape == expected_shape

    censored_dist = dist.IntervalCensoredDistribution(base_dist, censored, censored)
    samples = censored_dist.sample(rng_key, sample_shape)
    assert samples.shape == expected_shape


@pytest.mark.parametrize(
    "left_censored, right_censored, lower, upper, censoring_type",
    [
        # left censored examples
        (1.0, 0.0, 0.001, 1.0, "left"),
        (1.0, 0.0, 0.001, 0.001, "left"),
        # right censored examples
        (0.0, 1.0, 0.001, 1.0, "right"),
        (0.0, 1.0, 0.001, 0.001, "right"),
        # interval censored example
        (0.0, 0.0, 0.001, 1.0, "interval"),
        # # doubly censored example
        (1.0, 1.0, 0.001, 1.0, "double"),
        # exact example
        (0.0, 0.0, 0.001, 0.001, "exact"),
    ],
)
def test_interval_censored_masks(
    left_censored, right_censored, lower, upper, censoring_type
):
    base_dist = dist.HalfNormal()
    censored_dist = dist.IntervalCensoredDistribution(
        base_dist,
        left_censored,
        right_censored,
        validate_args=True,
    )
    value = jnp.array([[lower, upper]])
    m_left, m_right, m_interval, m_doubly, m_exact = censored_dist._get_censoring_masks(
        value
    )
    # assert that always exactly one mask is true
    assert m_left + m_right + m_interval + m_doubly + m_exact == 1

    if censoring_type == "left":
        assert m_left
    elif censoring_type == "right":
        assert m_right
    elif censoring_type == "interval":
        assert m_interval
    elif censoring_type == "double":
        assert m_doubly
    elif censoring_type == "exact":
        assert m_exact


@pytest.mark.parametrize(
    "left_censored, right_censored, lower, upper, should_raise",
    [
        # left censored examples
        (1.0, 0.0, 0.001, 1.0, False),
        (1.0, 0.0, 0.001, -1.0, True),
        (1.0, 0.0, -0.001, 1.0, False),
        (1.0, 0.0, -jnp.inf, 1.0, False),
        (1.0, 0.0, jnp.nan, 1.0, False),
        # right censored examples
        (0.0, 1.0, 0.001, 1.0, False),
        (0.0, 1.0, 0.001, -1.0, False),
        (0.0, 1.0, -1.0, 0.001, True),
        (0.0, 1.0, 1.0, -jnp.inf, False),
        (0.0, 1.0, 1.0, jnp.nan, False),
        # interval, doubly, exact examples: both bounds valid
        # interval censored examples
        (0.0, 0.0, 0.001, 1.0, False),
        (0.0, 0.0, -0.001, 1.0, True),
        (0.0, 0.0, 0.001, -1.0, True),
        # doubly censored examples
        (1.0, 1.0, 0.001, 1.0, False),
        (1.0, 1.0, -0.001, 1.0, True),
        (1.0, 1.0, 0.001, -1.0, True),
        # exact examples
        (0.0, 0.0, 0.001, 0.001, False),
        (0.0, 0.0, -0.001, -0.001, True),
        # interval and doubly censored, upper should be >= lower
        (0.0, 0.0, 0.001, 0.002, False),
        (1.0, 1.0, 0.001, 0.002, False),
        (0.0, 0.0, 0.002, 0.001, True),
        (1.0, 1.0, 0.002, 0.001, True),
    ],
)
def test_interval_censored_validate_sample(
    left_censored, right_censored, lower, upper, should_raise
):
    base_dist = dist.HalfNormal()
    censored_dist = dist.IntervalCensoredDistribution(
        base_dist,
        left_censored,
        right_censored,
        validate_args=True,
    )
    value = jnp.array([[lower, upper]])
    if should_raise:
        with pytest.raises(UserWarning):
            censored_dist.log_prob(value)
    else:
        censored_dist.log_prob(value)  # Should not raise


@pytest.mark.parametrize(
    argnames="concentration1,concentration0,value",
    argvalues=[
        (1.0, 8.0, 0.0),
        (8.0, 1.0, 1.0),
    ],
    ids=["Beta(1,8) at x=0", "Beta(8,1) at x=1"],
)
def test_beta_logprob_edge_cases(concentration1, concentration0, value):
    """Test Beta distribution with concentration=1 gives finite log probability at boundary."""
    beta_dist = dist.Beta(concentration1, concentration0)
    log_prob = beta_dist.log_prob(value)

    assert not jnp.isnan(log_prob), (
        f"Beta({concentration1},{concentration0}).log_prob({value}) should not be NaN"
    )
    assert jnp.isfinite(log_prob), (
        f"Beta({concentration1},{concentration0}).log_prob({value}) should be finite"
    )


def test_beta_logprob_edge_case_consistency_small_values():
    """Test that edge case values are consistent with small deviation values."""
    beta_dist = dist.Beta(1.0, 8.0)
    beta_dist2 = dist.Beta(8.0, 1.0)

    # At boundary
    log_prob_at_zero = beta_dist.log_prob(0.0)
    log_prob_at_one = beta_dist2.log_prob(1.0)

    # Very close to boundary
    small_value = 1e-10
    log_prob_small = beta_dist.log_prob(small_value)
    log_prob_close_to_one = beta_dist2.log_prob(1.0 - small_value)

    # Edge case values should be close to small deviation values
    assert jnp.abs(log_prob_at_zero - log_prob_small) < 1e-5
    assert jnp.abs(log_prob_at_one - log_prob_close_to_one) < 1e-5


def test_beta_logprob_edge_case_non_boundary_values():
    """Test that Beta with concentration=1 still works for non-boundary values."""
    beta_dist = dist.Beta(1.0, 8.0)
    beta_dist2 = dist.Beta(8.0, 1.0)

    assert jnp.isfinite(beta_dist.log_prob(0.5))
    assert jnp.isfinite(beta_dist2.log_prob(0.5))


def test_beta_logprob_boundary_non_edge_cases():
    """Test that non-edge cases (concentration > 1) still give -inf at boundaries."""
    beta_dist3 = dist.Beta(2.0, 8.0)
    beta_dist4 = dist.Beta(8.0, 2.0)

    assert jnp.isneginf(beta_dist3.log_prob(0.0))
    assert jnp.isneginf(beta_dist4.log_prob(1.0))


@pytest.mark.parametrize(
    argnames="concentration1,concentration0,value,grad_param,grad_value",
    argvalues=[
        (1.0, 8.0, 0.0, "value", 0.0),
        (8.0, 1.0, 1.0, "value", 1.0),
        (1.0, 8.0, 0.0, "concentration1", 1.0),
        (1.0, 8.0, 0.0, "concentration0", 8.0),
        (8.0, 1.0, 1.0, "concentration1", 8.0),
        (8.0, 1.0, 1.0, "concentration0", 1.0),
    ],
    ids=[
        "Beta(1,8) at x=0",
        "Beta(8,1) at x=1",
        "Beta(1,8) at concentration1=1",
        "Beta(1,8) at concentration0=8",
        "Beta(8,1) at concentration1=8",
        "Beta(8,1) at concentration0=1",
    ],
)
def test_beta_gradient_edge_cases_single_param(
    concentration1, concentration0, value, grad_param, grad_value
):
    """Test that gradients w.r.t. individual parameters are finite at edge cases."""
    if grad_param == "value":

        def log_prob_fn(x):
            return dist.Beta(concentration1, concentration0).log_prob(x)

        grad = jax.grad(log_prob_fn)(value)
    elif grad_param == "concentration1":

        def log_prob_fn(c1):
            return dist.Beta(c1, concentration0).log_prob(value)

        grad = jax.grad(log_prob_fn)(grad_value)
    else:  # concentration0

        def log_prob_fn(c0):
            return dist.Beta(concentration1, c0).log_prob(value)

        grad = jax.grad(log_prob_fn)(grad_value)

    assert jnp.isfinite(grad), (
        f"Gradient w.r.t. {grad_param} for Beta({concentration1},{concentration0}) "
        f"at x={value} should be finite"
    )


@pytest.mark.parametrize(
    argnames="concentration1,concentration0,value",
    argvalues=[
        (1.0, 8.0, 0.0),
        (8.0, 1.0, 1.0),
    ],
    ids=["Beta(1,8) at x=0", "Beta(8,1) at x=1"],
)
def test_beta_gradient_edge_cases_all_params(concentration1, concentration0, value):
    """Test that all gradients are finite when computed simultaneously at edge cases."""

    def log_prob_fn(params):
        c1, c0, v = params
        return dist.Beta(c1, c0).log_prob(v)

    grads = jax.grad(log_prob_fn)(jnp.array([concentration1, concentration0, value]))
    assert jnp.all(jnp.isfinite(grads)), (
        f"All gradients for Beta({concentration1},{concentration0}) at x={value} "
        f"should be finite"
    )


def test_uniform_log_prob_outside_support():
    from numpyro.distributions.distribution import enable_validation

    enable_validation()

    d = dist.Uniform(0, 1)
    with pytest.warns(
        UserWarning,
        match="Out-of-support values provided to log prob method. The value argument should be within the support.",
    ):
        d.log_prob(-0.5)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_sparse_poisson_log_prob_at_max_count(dtype):
    counts = jnp.array([0, 1, np.iinfo(dtype).max], dtype=dtype)
    rate = jnp.array([[100.0], [200.0]])
    actual = dist.Poisson(rate, is_sparse=True).log_prob(counts)
    expected = dist.Poisson(rate).log_prob(counts)
    assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("rate", [0, 1, 2, 5, 10, 1e-6, 1e2])
@pytest.mark.parametrize("value", [0, 1, 2, 5, 10])
def test_poisson_dtype_consistency(rate, value):
    """
    Ensure that ``Poisson.log_prob`` is invariant to dtype differences in both
    the rate parameter and the observed value.

    This test checks that using integer vs. floating-point representations for:
      - the rate (e.g., ``2`` vs ``2.0``), and
      - the observed value (e.g., ``2`` vs ``2.0``),

    yields identical log-probabilities across all combinations. This includes
    edge cases such as zero rate, very small rates, large rates, and values
    near integer boundaries.

    The test guards against dtype-dependent behavior, where numerically
    equivalent inputs produce inconsistent results due to type casting or
    implementation details.

    See: https://github.com/pyro-ppl/numpyro/issues/2181
    """
    rates = [rate, float(rate)]

    results = []
    for r in rates:
        d = dist.Poisson(r, validate_args=True)
        results.append(d.log_prob(value))

    ref = results[0]
    for res in results[1:]:
        assert jnp.allclose(res, ref), (
            f"Inconsistent results for rate={rate}, value={value}: {results}"
        )


_HURDLE_DISCRETE_CASES = [
    pytest.param(dist.HurdlePoisson, {"gate": 0.3, "rate": 2.0}, id="HurdlePoisson"),
    pytest.param(
        dist.HurdleNegativeBinomial2,
        {"gate": 0.4, "mean": 3.0, "concentration": 1.5},
        id="HurdleNegativeBinomial2",
    ),
]

_HURDLE_CONTINUOUS_CASES = [
    pytest.param(
        dist.HurdleGamma,
        {"gate": 0.35, "concentration": 2.0, "rate": 1.0},
        id="HurdleGamma",
    ),
    pytest.param(
        dist.HurdleLogNormal,
        {"gate": 0.45, "loc": 0.0, "scale": 1.0},
        id="HurdleLogNormal",
    ),
    pytest.param(
        lambda gate, rate: dist.HurdleDistribution(dist.Exponential(rate), gate=gate),
        {"gate": 0.3, "rate": 0.5},
        id="HurdleDistribution(Exponential)",
    ),
]

_HURDLE_ALL_CASES = _HURDLE_DISCRETE_CASES + _HURDLE_CONTINUOUS_CASES


@pytest.mark.parametrize("dist_cls, params", _HURDLE_ALL_CASES)
def test_hurdle_log_prob_at_zero(dist_cls, params):
    """log_prob(0) must equal log(gate) for every hurdle distribution."""
    d = dist_cls(**params)
    assert_allclose(d.log_prob(0.0), jnp.log(params["gate"]), rtol=1e-6)


@pytest.mark.parametrize("dist_cls, params", _HURDLE_DISCRETE_CASES)
def test_hurdle_discrete_log_prob_matches_truncated_base(dist_cls, params):
    """For discrete hurdles, log_prob(k>0) = log(1-g) + base.log_prob(k) - log(1-B(0))."""
    d = dist_cls(**params)
    base = d.base_dist
    values = jnp.arange(1, 12)
    log_one_minus_p0 = jnp.log(-jnp.expm1(base.log_prob(0.0)))
    expected = jnp.log1p(-params["gate"]) + base.log_prob(values) - log_one_minus_p0
    assert_allclose(d.log_prob(values), expected, rtol=1e-6)


@pytest.mark.parametrize("dist_cls, params", _HURDLE_CONTINUOUS_CASES)
def test_hurdle_continuous_log_prob_matches_scaled_base(dist_cls, params):
    """For continuous hurdles, log_prob(x>0) = log(1-g) + base.log_prob(x)."""
    d = dist_cls(**params)
    values = jnp.array([0.1, 0.5, 1.0, 2.5, 10.0])
    expected = jnp.log1p(-params["gate"]) + d.base_dist.log_prob(values)
    assert_allclose(d.log_prob(values), expected, rtol=1e-6)


@pytest.mark.parametrize("dist_cls, params", _HURDLE_ALL_CASES)
def test_hurdle_log_prob_normalizes(dist_cls, params):
    """The hurdle PMF/PDF must sum/integrate to 1."""
    d = dist_cls(**params)
    if d.support.is_discrete:
        # Sum the PMF on {0, 1, ..., 200}; the tail is negligible for the test params.
        values = jnp.arange(201)
        total = jnp.exp(d.log_prob(values)).sum()
    else:
        # Riemann sum on a fine grid; add the point mass at 0 explicitly.
        grid = jnp.linspace(1e-4, 50.0, 200_001)
        dx = float(grid[1] - grid[0])
        total = params["gate"] + jnp.exp(d.log_prob(grid)).sum() * dx
    assert_allclose(total, 1.0, atol=1e-3)


@pytest.mark.parametrize("dist_cls, params", _HURDLE_ALL_CASES)
def test_hurdle_sample_zero_fraction(dist_cls, params):
    """Empirical P(X = 0) must match the gate."""
    d = dist_cls(**params)
    samples = d.sample(random.key(0), (50_000,))
    empirical = float(jnp.mean(samples == 0))
    assert abs(empirical - params["gate"]) < 0.01


@pytest.mark.parametrize("dist_cls, params", _HURDLE_ALL_CASES)
def test_hurdle_log_prob_safe_at_zero(dist_cls, params):
    """log_prob(0) must be finite (no -inf from the underlying base PDF)."""
    d = dist_cls(**params)
    lp = d.log_prob(0.0)
    assert jnp.isfinite(lp), f"log_prob(0)={lp} for {dist_cls.__name__}"


@pytest.mark.parametrize("gate", [0.05, 0.3, 0.7, 0.95])
def test_hurdle_logits_probs_agree(gate):
    """HurdleLogits with logit(gate) must match HurdleProbs with gate."""
    base = dist.Poisson(2.5)
    gate_logits = float(jax.scipy.special.logit(gate))
    hp = dist.HurdleDistribution(base, gate=gate)
    hl = dist.HurdleDistribution(base, gate_logits=gate_logits)
    values = jnp.arange(0, 15)
    assert_allclose(hl.log_prob(values), hp.log_prob(values), rtol=1e-5, atol=1e-7)


def test_hurdle_distribution_factory_dispatch():
    base = dist.Poisson(2.0)
    assert isinstance(dist.HurdleDistribution(base, gate=0.3), dist.HurdleProbs)
    assert isinstance(dist.HurdleDistribution(base, gate_logits=0.5), dist.HurdleLogits)


def test_hurdle_distribution_factory_requires_one_arg():
    base = dist.Poisson(2.0)
    with pytest.raises(ValueError):
        dist.HurdleDistribution(base)
    with pytest.raises(ValueError):
        dist.HurdleDistribution(base, gate=0.3, gate_logits=0.5)


def test_hurdle_rejects_non_empty_event_shape():
    base = dist.Dirichlet(jnp.ones(3))
    with pytest.raises(ValueError, match="event_shape"):
        dist.HurdleProbs(base, gate=0.3)


def test_hurdle_poisson_inference():
    """End-to-end MCMC smoke test on HurdlePoisson recovers the gate and rate."""
    true_gate = 0.4
    true_rate = 3.0
    key_data, key_mcmc = random.split(random.key(123))
    data = dist.HurdlePoisson(true_gate, true_rate).sample(key_data, (500,))

    def model(y):
        gate = numpyro.sample("gate", dist.Beta(1.0, 1.0))
        rate = numpyro.sample("rate", dist.Exponential(0.5))
        numpyro.sample("y", dist.HurdlePoisson(gate, rate), obs=y)

    mcmc = MCMC(NUTS(model), num_warmup=400, num_samples=400, progress_bar=False)
    mcmc.run(key_mcmc, y=data)
    samples = mcmc.get_samples()
    assert abs(float(jnp.mean(samples["gate"])) - true_gate) < 0.05
    assert abs(float(jnp.mean(samples["rate"])) - true_rate) < 0.3


def test_interval_censored_point_interval_continuous():
    """Point intervals (lower == upper) must contribute the base log density."""
    base = dist.Gamma(concentration=2.0, rate=1.0)
    lower, upper = 0.5, 3.0
    y = jnp.array([lower, 1.2, upper, 2.0])
    left_censored = y == lower
    right_censored = y == upper

    censored_dist = IntervalCensoredDistribution(base, left_censored, right_censored)
    actual = censored_dist.log_prob(jnp.stack([y, y], axis=-1))

    expected = jnp.where(
        left_censored,
        jnp.log(base.cdf(lower)),
        jnp.where(right_censored, jnp.log1p(-base.cdf(upper)), base.log_prob(y)),
    )
    assert_allclose(actual, expected, rtol=1e-6)

    def total_log_prob(params):
        concentration, rate = params
        d = IntervalCensoredDistribution(
            dist.Gamma(concentration=concentration, rate=rate),
            left_censored,
            right_censored,
        )
        return d.log_prob(jnp.stack([y, y], axis=-1)).sum()

    grads = grad(total_log_prob)((2.0, 1.0))
    assert all(jnp.isfinite(g) for g in grads)


def test_interval_censored_point_interval_discrete():
    """Discrete point intervals return the PMF; right censoring at `upper` uses
    lower bound ``upper - 1`` so that log(1 - F(upper - 1)) = log P(Y >= upper)."""
    base = dist.Poisson(rate=1.0)
    lower, upper = 0.0, 3.0
    y = jnp.array([lower, 1.0, upper, 2.0])
    left_censored = y == lower
    right_censored = y == upper

    censored_dist = IntervalCensoredDistribution(base, left_censored, right_censored)
    x1 = jnp.where(right_censored, y - 1, y)
    actual = censored_dist.log_prob(jnp.stack([x1, y], axis=-1))

    expected = jnp.where(
        left_censored,
        jnp.log(base.cdf(lower)),
        jnp.where(
            right_censored,
            jnp.log(1.0 - base.cdf(upper) + jnp.exp(base.log_prob(upper))),
            base.log_prob(y),
        ),
    )
    assert_allclose(actual, expected, rtol=1e-6)

    def total_log_prob(rate):
        d = IntervalCensoredDistribution(
            dist.Poisson(rate=rate), left_censored, right_censored
        )
        return d.log_prob(jnp.stack([x1, y], axis=-1)).sum()

    assert jnp.isfinite(grad(total_log_prob)(1.0))


_TRUNCATED_GAMMA_CASES = [
    (2.0, 1.0, 1.0, 3.0),
    (0.5, 2.0, 0.1, 1.0),
    (5.0, 1.5, 0.5, 10.0),
    (3.7, 0.4, 2.0, 4.0),
    (1.3, 1.0, 0.05, 2.0),
]


def _truncated_gamma_reference_logpdf(x, concentration, rate, low, high):
    """Reference density built from scipy's survival function.

    The survival function is used rather than the cdf because ``cdf(high) -
    cdf(low)`` cancels catastrophically once the interval sits in the right tail.
    """
    normalizer = osp.gamma.sf(low, concentration, scale=1 / rate) - osp.gamma.sf(
        high, concentration, scale=1 / rate
    )
    return osp.gamma.logpdf(x, concentration, scale=1 / rate) - np.log(normalizer)


@pytest.mark.parametrize("concentration, rate, low, high", _TRUNCATED_GAMMA_CASES)
def test_truncated_gamma_log_prob(concentration, rate, low, high):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    x = np.linspace(low, high, 25)[1:-1]
    expected = _truncated_gamma_reference_logpdf(x, concentration, rate, low, high)
    assert_allclose(d.log_prob(x), expected, rtol=1e-5)


@pytest.mark.parametrize("concentration, rate, low", [(2.0, 1.0, 1.5), (0.7, 3.0, 0.2)])
def test_left_truncated_gamma_log_prob(concentration, rate, low):
    d = dist.TruncatedGamma(concentration, rate, low=low)
    assert isinstance(d, dist.LeftTruncatedGamma)
    x = np.linspace(low, low + 8.0, 20)[1:]
    expected = osp.gamma.logpdf(x, concentration, scale=1 / rate) - np.log(
        osp.gamma.sf(low, concentration, scale=1 / rate)
    )
    assert_allclose(d.log_prob(x), expected, rtol=1e-5)


@pytest.mark.parametrize(
    "concentration, rate, high", [(2.0, 1.0, 3.0), (0.7, 3.0, 1.0)]
)
def test_right_truncated_gamma_log_prob(concentration, rate, high):
    d = dist.TruncatedGamma(concentration, rate, high=high)
    assert isinstance(d, dist.RightTruncatedGamma)
    x = np.linspace(0.0, high, 20)[1:-1]
    expected = osp.gamma.logpdf(x, concentration, scale=1 / rate) - np.log(
        osp.gamma.cdf(high, concentration, scale=1 / rate)
    )
    assert_allclose(d.log_prob(x), expected, rtol=1e-5)


@pytest.mark.parametrize("concentration, rate, low, high", _TRUNCATED_GAMMA_CASES)
def test_truncated_gamma_normalized(concentration, rate, low, high):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    integral, _ = osp_integrate.quad(
        lambda x: float(jnp.exp(d.log_prob(jnp.array(x)))),
        low,
        high,
        limit=200,
        epsrel=1e-6,
    )
    assert_allclose(integral, 1.0, atol=1e-5)


@pytest.mark.parametrize("concentration, rate, low, high", _TRUNCATED_GAMMA_CASES)
def test_truncated_gamma_cdf_icdf_round_trip(concentration, rate, low, high):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    q = jnp.linspace(0.01, 0.99, 25)
    assert_allclose(d.cdf(d.icdf(q)), q, atol=1e-5)


def test_truncated_gamma_cdf_edges():
    d = dist.TruncatedGamma(2.0, 1.0, low=1.0, high=3.0)
    assert_allclose(d.cdf(jnp.array(0.5)), 0.0, atol=1e-7)
    assert_allclose(d.cdf(jnp.array(3.5)), 1.0, atol=1e-7)
    assert_allclose(d.cdf(jnp.array(1.0)), 0.0, atol=1e-6)
    assert_allclose(d.cdf(jnp.array(3.0)), 1.0, atol=1e-6)


@pytest.mark.parametrize("concentration, rate, low, high", _TRUNCATED_GAMMA_CASES)
def test_truncated_gamma_sample(concentration, rate, low, high):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    samples = d.sample(random.key(0), (20000,))
    assert jnp.all(samples >= low) and jnp.all(samples <= high)

    normalizer = osp.gamma.cdf(high, concentration, scale=1 / rate) - osp.gamma.cdf(
        low, concentration, scale=1 / rate
    )

    def reference_cdf(x):
        return (
            osp.gamma.cdf(x, concentration, scale=1 / rate)
            - osp.gamma.cdf(low, concentration, scale=1 / rate)
        ) / normalizer

    assert osp.kstest(np.asarray(samples), reference_cdf).pvalue > 0.01


@pytest.mark.parametrize("concentration, rate, low, high", _TRUNCATED_GAMMA_CASES)
def test_truncated_gamma_moments(concentration, rate, low, high):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    pdf = lambda x: float(jnp.exp(d.log_prob(jnp.array(x))))  # noqa: E731
    mean, _ = osp_integrate.quad(
        lambda x: x * pdf(x), low, high, limit=200, epsrel=1e-6
    )
    second, _ = osp_integrate.quad(
        lambda x: x * x * pdf(x), low, high, limit=200, epsrel=1e-6
    )
    assert_allclose(d.mean, mean, rtol=1e-4)
    assert_allclose(d.variance, second - mean**2, rtol=1e-3)


def test_truncated_gamma_moment_tail_switch_per_order():
    """The tail switch has to be re-decided at each moment order.

    ``Gamma(alpha + k)`` has a larger median than ``Gamma(alpha)``, so an interval
    above the base median can sit deep in the lower tail at the shifted order, where
    the upper-tail difference is the one that cancels. Reusing the order-zero branch
    collapsed the second moment to zero and produced a negative variance.
    """
    concentration, rate, low, high = 0.05, 1.0, 1e-6, 1e-5
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)

    def exact_moment(order):
        shifted = concentration + order
        numerator = osp.gamma.cdf(high, shifted, scale=1 / rate) - osp.gamma.cdf(
            low, shifted, scale=1 / rate
        )
        denominator = osp.gamma.cdf(
            high, concentration, scale=1 / rate
        ) - osp.gamma.cdf(low, concentration, scale=1 / rate)
        falling = np.prod([concentration + i for i in range(order)])
        return falling / rate**order * numerator / denominator

    expected_variance = exact_moment(2) - exact_moment(1) ** 2
    assert float(d.variance) > 0
    assert_allclose(d.mean, exact_moment(1), rtol=1e-4)
    assert_allclose(d.variance, expected_variance, rtol=1e-3)


def test_truncated_gamma_one_sided_moments():
    left = dist.TruncatedGamma(2.0, 1.0, low=1.5)
    pdf = lambda x: float(jnp.exp(left.log_prob(jnp.array(x))))  # noqa: E731
    mean, _ = osp_integrate.quad(lambda x: x * pdf(x), 1.5, np.inf, limit=300)
    assert_allclose(left.mean, mean, rtol=1e-4)

    right = dist.TruncatedGamma(2.0, 1.0, high=3.0)
    pdf = lambda x: float(jnp.exp(right.log_prob(jnp.array(x))))  # noqa: E731
    mean, _ = osp_integrate.quad(lambda x: x * pdf(x), 0.0, 3.0, limit=300)
    assert_allclose(right.mean, mean, rtol=1e-4)


@pytest.mark.parametrize("low, high", [(20.0, 25.0), (30.0, 40.0)])
def test_truncated_gamma_far_tail_normalizer(low, high):
    """The lower-tail normalizer ``F(high) - F(low)`` cancels away to nothing out in
    the right tail; the upper-tail form used by the implementation does not."""
    concentration, rate = 2.0, 1.0
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    x = np.linspace(low, high, 10)[1:-1]

    log_prob = d.log_prob(x)
    assert jnp.all(jnp.isfinite(log_prob))

    expected = _truncated_gamma_reference_logpdf(x, concentration, rate, low, high)
    assert_allclose(log_prob, expected, rtol=1e-4)


def test_truncated_gamma_samples_in_far_tail():
    """The inverse incomplete gamma saturates below a tail probability of ~3e-8, which
    used to put draws outside the support once the retained mass got small. ``icdf``
    bisects the cdf instead, so these regimes sample correctly."""
    for low, high in [(20.0, 25.0), (30.0, 40.0), (50.0, 60.0)]:
        d = dist.TruncatedGamma(2.0, 1.0, low=low, high=high)
        samples = d.sample(random.key(0), (2000,))
        assert not jnp.any(jnp.isnan(samples))
        assert jnp.all(samples >= low) and jnp.all(samples <= high)

    # left truncation retaining only ~0.3% of the base mass
    d = dist.TruncatedGamma(2.0, 1.0, low=8.0)
    samples = d.sample(random.key(0), (200000,))
    assert not jnp.any(jnp.isnan(samples))
    assert jnp.all(samples >= 8.0)

    # the support is unbounded above, so q = 1 is still legitimately infinite
    assert jnp.isinf(d.icdf(jnp.array(1.0)))


def test_truncated_gamma_icdf_is_differentiable():
    """Bisection alone is piecewise constant in the parameters; the Newton step in
    ``icdf`` restores the implicit-function derivative."""

    def icdf_of(concentration, rate, low, high):
        return dist.TruncatedGamma(concentration, rate, low=low, high=high).icdf(
            jnp.array(0.4)
        )

    args = (jnp.array(2.0), jnp.array(1.0), jnp.array(0.5), jnp.array(3.0))
    eps = 1e-3
    for argnum in range(4):
        grad = jax.grad(icdf_of, argnums=argnum)(*args)
        assert jnp.isfinite(grad) and grad != 0.0
        bumped_up = [a + (eps if i == argnum else 0.0) for i, a in enumerate(args)]
        bumped_dn = [a - (eps if i == argnum else 0.0) for i, a in enumerate(args)]
        fd = (icdf_of(*bumped_up) - icdf_of(*bumped_dn)) / (2 * eps)
        assert_allclose(grad, fd, rtol=2e-2)


def test_truncated_gamma_low_zero_matches_base():
    """``low = 0`` truncates nothing, so the density must equal the base Gamma's."""
    x = jnp.linspace(0.1, 6.0, 20)
    assert_allclose(
        dist.TruncatedGamma(2.0, 1.0, low=0.0).log_prob(x),
        dist.Gamma(2.0, 1.0).log_prob(x),
        rtol=1e-6,
    )


def test_truncated_gamma_accepts_gamma_subclass():
    """``Chi2`` is a ``Gamma``, so it passes the ``supported_types`` check."""
    d = dist.LeftTruncatedGamma(dist.Chi2(4.0), low=1.0)
    expected = osp.chi2.logpdf(3.0, 4) - np.log(osp.chi2.sf(1.0, 4))
    assert_allclose(d.log_prob(jnp.array(3.0)), expected, rtol=1e-5)


@pytest.mark.parametrize("low, high", [(3.0, 1.0), (2.0, 2.0)])
def test_truncated_gamma_degenerate_interval(low, high):
    """An empty or point interval retains no mass: -inf, never +inf."""
    # every value is outside an empty interval, so support validation would warn
    d = dist.TruncatedGamma(2.0, 1.0, low=low, high=high, validate_args=False)
    log_prob = d.log_prob(jnp.array(2.0))
    assert jnp.isneginf(log_prob) or jnp.isnan(log_prob)
    assert not (log_prob > 0)


def test_truncated_gamma_underflowed_normalizer():
    """When the retained probability underflows, ``log_prob`` returns -inf rather than
    +inf, and the gradient stays finite."""
    d = dist.TruncatedGamma(2.0, 1.0, low=120.0, high=130.0)
    log_prob = d.log_prob(jnp.array(125.0))
    assert jnp.isneginf(log_prob)
    assert jnp.isnan(d.cdf(jnp.array(125.0)))

    grad = jax.grad(
        lambda a: dist.TruncatedGamma(a, 1.0, low=120.0, high=130.0).log_prob(
            jnp.array(125.0)
        )
    )(jnp.array(2.0))
    assert jnp.isfinite(grad)


def test_truncated_gamma_dispatch():
    assert isinstance(dist.TruncatedGamma(2.0, 1.0, low=1.0), dist.LeftTruncatedGamma)
    assert isinstance(dist.TruncatedGamma(2.0, 1.0, high=3.0), dist.RightTruncatedGamma)
    assert isinstance(
        dist.TruncatedGamma(2.0, 1.0, low=1.0, high=3.0), dist.TwoSidedTruncatedGamma
    )
    untruncated = dist.TruncatedGamma(2.0, 1.0)
    assert isinstance(untruncated, dist.Gamma) and not isinstance(
        untruncated, dist.TwoSidedTruncatedGamma
    )


@pytest.mark.parametrize(
    "concentration, rate, low, high, expected_shape",
    [
        (np.array([1.5, 2.5]), 1.0, 0.5, 3.0, (2,)),
        (2.0, np.array([[1.0], [2.0]]), np.array([0.3, 0.6]), 5.0, (2, 2)),
        (2.0, 1.0, np.array([0.3, 0.6]), np.array([3.0, 4.0]), (2,)),
    ],
)
def test_truncated_gamma_batch_shape(concentration, rate, low, high, expected_shape):
    d = dist.TruncatedGamma(concentration, rate, low=low, high=high)
    assert d.batch_shape == expected_shape
    samples = d.sample(random.key(0), (7,))
    assert samples.shape == (7,) + expected_shape
    assert d.log_prob(samples).shape == (7,) + expected_shape
    assert jnp.all(d.support(samples))


def test_truncated_gamma_gradient_wrt_bounds():
    """The derivative of the log density w.r.t. either bound has a closed form.

    With :math:`Z = F(b) - F(a)` we have :math:`\\partial Z/\\partial b = f(b)`, so
    :math:`\\partial \\log f_T(x)/\\partial b = -f_T(b)`, and symmetrically
    :math:`\\partial \\log f_T(x)/\\partial a = f_T(a)`. Checking against these
    identities avoids a finite-difference reference, which is unreliable in single
    precision.
    """
    low, high, value = 0.5, 3.0, 1.5
    d = dist.TruncatedGamma(2.0, 1.0, low=low, high=high)

    grad_high = jax.grad(
        lambda h: dist.TruncatedGamma(2.0, 1.0, low=low, high=h).log_prob(
            jnp.array(value)
        )
    )(jnp.array(high))
    assert_allclose(grad_high, -jnp.exp(d.log_prob(jnp.array(high))), rtol=1e-5)

    grad_low = jax.grad(
        lambda lo: dist.TruncatedGamma(2.0, 1.0, low=lo, high=high).log_prob(
            jnp.array(value)
        )
    )(jnp.array(low))
    assert_allclose(grad_low, jnp.exp(d.log_prob(jnp.array(low))), rtol=1e-5)


def test_truncated_gamma_gradients():
    """Gradients w.r.t. the base parameters must be finite and correct; HMC
    differentiates straight through the incomplete gamma functions."""

    def log_prob_fn(concentration, rate):
        return dist.TruncatedGamma(concentration, rate, low=0.5, high=3.0).log_prob(
            jnp.array(1.5)
        )

    grads = jax.grad(log_prob_fn, argnums=(0, 1))(jnp.array(2.0), jnp.array(1.0))
    assert all(jnp.isfinite(g) for g in grads)

    # A central difference on an O(1) log density is limited by cancellation, so the
    # step is kept well above the single-precision noise floor.
    eps = 1e-2
    fd_concentration = (log_prob_fn(2.0 + eps, 1.0) - log_prob_fn(2.0 - eps, 1.0)) / (
        2 * eps
    )
    fd_rate = (log_prob_fn(2.0, 1.0 + eps) - log_prob_fn(2.0, 1.0 - eps)) / (2 * eps)
    assert_allclose(grads[0], fd_concentration, rtol=2e-2)
    assert_allclose(grads[1], fd_rate, rtol=2e-2)


def test_truncated_gamma_inference():
    """End-to-end MCMC smoke test: NUTS recovers the concentration and rate."""
    true_concentration, true_rate = 3.0, 1.5
    low, high = 0.5, 6.0
    key_data, key_mcmc = random.split(random.key(2))
    data = dist.TruncatedGamma(
        true_concentration, true_rate, low=low, high=high
    ).sample(key_data, (2000,))

    def model(y):
        concentration = numpyro.sample("concentration", dist.LogNormal(1.0, 1.0))
        rate = numpyro.sample("rate", dist.LogNormal(0.0, 1.0))
        numpyro.sample(
            "y", dist.TruncatedGamma(concentration, rate, low=low, high=high), obs=y
        )

    mcmc = MCMC(NUTS(model), num_warmup=400, num_samples=400, progress_bar=False)
    mcmc.run(key_mcmc, y=data)
    samples = mcmc.get_samples()
    assert abs(float(jnp.mean(samples["concentration"])) - true_concentration) < 0.7
    assert abs(float(jnp.mean(samples["rate"])) - true_rate) < 0.4


@pytest.mark.parametrize(
    "make_dist, param, grad_log_prob_0",
    [(dist.GeometricProbs, 1.0, 1.0), (dist.GeometricLogits, np.inf, 0.0)],
    ids=["probs", "logits"],
)
def test_geometric_deterministic_endpoint(make_dist, param, grad_log_prob_0):
    # p=1 is a point mass at zero failures (gh-2297, gh-2282).
    d = make_dist(param)
    assert_array_equal(d.log_prob(np.arange(4)), [0.0, -np.inf, -np.inf, -np.inf])
    assert d.entropy() == 0.0
    assert d.mean == 0.0
    assert (d.sample(random.key(0), (20,)) == 0).all()
    # The where-guard must not leak NaN into the gradient: d/dp log p = 1/p and
    # d/dl log sigmoid(l) = sigmoid(-l).
    assert_allclose(
        grad(lambda x: make_dist(x).log_prob(0))(param), grad_log_prob_0, atol=1e-6
    )


def test_lognormal_small_scale_variance():
    loc = np.array([-2.0, 0.0, 2.0])[:, None]
    scale = np.array([1e-8, 1e-4, 0.1, 1.0])
    expected = np.expm1(scale**2) * np.exp(2 * loc + scale**2)
    assert_allclose(dist.LogNormal(loc, scale).variance, expected, rtol=1e-6, atol=0)
    assert_allclose(
        grad(lambda x: dist.LogNormal(x, scale).variance.sum())(jnp.asarray(loc)),
        2 * expected.sum(axis=1, keepdims=True),
        rtol=1e-6,
        atol=0,
    )


def test_weibull_small_cdf():
    values = np.array([0.0, 1e-10, 1e-4, 0.5, 2.0, 6.0])
    expected = -np.expm1(-(values**2))
    assert_allclose(dist.Weibull(1.0, 2.0).cdf(values), expected, rtol=1e-6, atol=0)
    assert_allclose(
        grad(lambda x: dist.Weibull(1.0, 2.0).cdf(x).sum())(jnp.asarray(values)),
        2 * values * np.exp(-(values**2)),
        rtol=1e-5,
        atol=0,
    )


def test_geometric_logits_extreme_moments():
    logits = np.array([-20.0, -2.0, 0.0, 2.0, 20.0, 40.0])
    means = np.exp(-logits)
    variances = means * (1 + means)
    d = dist.GeometricLogits(logits)
    assert_allclose(d.mean, means, rtol=1e-6, atol=0)
    assert_allclose(d.variance, variances, rtol=1e-6, atol=0)
    assert_allclose(
        grad(lambda x: dist.GeometricLogits(x).mean.sum())(jnp.asarray(logits)),
        -means,
        rtol=1e-6,
        atol=0,
    )
    assert_allclose(
        grad(lambda x: dist.GeometricLogits(x).variance.sum())(jnp.asarray(logits)),
        -means - 2 * means**2,
        rtol=1e-6,
        atol=0,
    )

    assert np.isinf(dist.GeometricLogits(np.iinfo(np.int32).min).mean)
    assert np.isinf(dist.GeometricLogits(np.iinfo(np.int32).min).variance)


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("expand", [False, True])
def test_zero_inflated_support_excludes_gap(logits, validate, expand):
    base = dist.DiscreteUniform(3, 7, validate_args=validate)
    kwargs = {"gate_logits": jnp.log(0.4 / 0.6)} if logits else {"gate": 0.4}
    d = dist.ZeroInflatedDistribution(base, validate_args=validate, **kwargs)
    values = d.enumerate_support(expand=expand)
    assert_allclose(values, np.array([0, 3, 4, 5, 6, 7]))
    assert_allclose(jnp.exp(d.log_prob(values)), np.array([0.4] + [0.12] * 5))
    assert_allclose(jnp.exp(d.log_prob(values)).sum(), 1.0)
    assert d.support(0)
    assert not d.support(1)
    assert not d.support(2)
    assert_allclose(jax.jit(d.log_prob)(0), np.log(0.4))
    samples = d.sample(random.key(0), (100,))
    assert jnp.all(d.support(samples))
    assert_allclose(d.support.feasible_like(samples), jnp.zeros_like(samples))


@pytest.mark.parametrize("logits", [False, True])
def test_zero_inflated_outside_base_support_without_validation(logits):
    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    d = dist.ZeroInflatedDistribution(
        dist.DiscreteUniform(3, 7), validate_args=False, **kwargs
    )
    assert jnp.isneginf(d.log_prob(1))
    assert jnp.isneginf(d.log_prob(8))


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("expand", [False, True])
def test_zero_inflated_support_broadcast(logits, expand):
    gate = np.array([0.25, 0.75])
    kwargs = {"gate_logits": np.log(gate / (1 - gate))} if logits else {"gate": gate}
    d = dist.ZeroInflatedDistribution(dist.DiscreteUniform(3, 7), **kwargs)
    values = d.enumerate_support(expand=expand)
    assert values.shape == ((6, 2) if expand else (6, 1))
    assert_allclose(jnp.exp(d.log_prob(values)).sum(axis=0), np.ones(2))
    leaves, treedef = jax.tree_util.tree_flatten(d.support)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert restored == d.support
    assert_allclose(restored(values), d.support(values))


@pytest.mark.parametrize("gate", [0.0, 1.0])
def test_zero_inflated_shifted_base_gate_boundary(gate):
    d = dist.ZeroInflatedProbs(dist.DiscreteUniform(3, 7), gate=gate)
    assert_allclose(jnp.exp(d.log_prob(0)), gate)
    assert_allclose(jnp.exp(d.log_prob(3)), (1 - gate) / 5)


def test_zero_inflated_gate_gradients():
    base = dist.DiscreteUniform(3, 7)
    probs_gradient = jax.jit(
        jax.grad(lambda gate: dist.ZeroInflatedProbs(base, gate).log_prob(0))
    )(0.4)
    logits_gradient = jax.jit(
        jax.grad(lambda gate: dist.ZeroInflatedLogits(base, gate).log_prob(0))
    )(0.0)
    assert_allclose(probs_gradient, 2.5)
    assert_allclose(logits_gradient, 0.5)


@pytest.mark.parametrize("base", [dist.Bernoulli, dist.Poisson])
def test_zero_inflated_preserves_base_support_at_zero(base):
    d = dist.ZeroInflatedProbs(base(0.5), gate=0.4, validate_args=True)
    assert d.support is d.base_dist.support
    expected = 0.4 + 0.6 * jnp.exp(d.base_dist.log_prob(0))
    assert_allclose(jnp.exp(d.log_prob(0)), expected)
    assert_allclose(jax.jit(d.log_prob)(0), jnp.log(expected), rtol=1e-6, atol=1e-7)


def test_zero_inflated_enumeration_jit():
    d = dist.ZeroInflatedProbs(dist.Bernoulli(0.5), gate=0.4)
    assert_allclose(jax.jit(d.enumerate_support)(), d.enumerate_support())


@pytest.mark.parametrize("transform", [jax.jit, jax.vmap, jax.pmap])
def test_zero_inflated_binomial_support_with_traced_count(transform):
    def preserves_support(total_count):
        distribution = dist.ZeroInflatedProbs(
            dist.Binomial(total_count=total_count, probs=0.6), gate=0.4
        )
        return isinstance(distribution.support, constraints.integer_interval)

    assert np.all(transform(preserves_support)(jnp.array([5])))


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("array_module", [np, jnp])
def test_zero_inflated_support_array_type(logits, array_module):
    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    distribution = dist.ZeroInflatedDistribution(dist.DiscreteUniform(3, 7), **kwargs)
    result = distribution.support(array_module.array([0, 1, 3]))
    assert isinstance(result, np.ndarray if array_module is np else jax.Array)
    assert_allclose(result, [True, False, True])


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize(
    "lower, upper, contains_zero",
    [
        (-2, 3, True),
        (0, 4, True),
        (3, 7, False),
        (-5, -2, False),
        (np.array([-2, 0]), np.array([3, 4]), True),
        (np.array([-2, 3]), np.array([3, 7]), False),
    ],
)
def test_zero_inflated_interval_support_type(logits, lower, upper, contains_zero):
    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    distribution = dist.ZeroInflatedDistribution(
        dist.DiscreteUniform(lower, upper), **kwargs
    )
    assert (
        type(distribution.support) is type(distribution.base_dist.support)
    ) == contains_zero
    assert np.all(distribution.support(np.zeros(distribution.batch_shape)))


@pytest.mark.parametrize("gate_logits", [-np.inf, np.inf])
def test_zero_inflated_shifted_base_logits_boundary(gate_logits):
    distribution = dist.ZeroInflatedLogits(dist.DiscreteUniform(3, 7), gate_logits)
    expected = [1.0, 0.0, 0.0] if gate_logits > 0 else [0.0, 0.0, 0.2]
    assert_allclose(
        jnp.exp(jax.jit(distribution.log_prob)(jnp.array([0, 1, 3]))), expected
    )


@pytest.mark.parametrize("logits", [False, True])
def test_zero_inflated_distribution_pytree(logits):
    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    d = dist.ZeroInflatedDistribution(dist.DiscreteUniform(3, 7), **kwargs)
    leaves, treedef = jax.tree_util.tree_flatten(d)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert_allclose(
        jax.jit(lambda distribution: distribution.log_prob(0))(restored), d.log_prob(0)
    )


@pytest.mark.parametrize("logits", [False, True])
def test_zero_inflated_batched_base_scalar_value(logits):
    base = dist.DiscreteUniform(np.array([3, 5]), np.array([7, 9]), validate_args=True)
    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    d = dist.ZeroInflatedDistribution(base, validate_args=True, **kwargs)
    assert_allclose(jnp.exp(d.log_prob(0)), np.array([0.5, 0.5]))
    assert_allclose(jnp.exp(d.log_prob(np.array([3, 5]))), np.array([0.1, 0.1]))
    assert_allclose(jax.jit(d.log_prob)(0), np.log(np.array([0.5, 0.5])))
    assert_allclose(
        jax.jit(lambda distribution: distribution.log_prob(jnp.array(0)))(d),
        d.log_prob(0),
    )


@pytest.mark.parametrize("logits", [False, True])
def test_zero_inflated_custom_support_without_pytree(logits):
    class EvenSupport(constraints.Constraint):
        is_discrete = True

        def __call__(self, x):
            return (x % 2 == 0) & (x >= 0) & (x <= 6)

    class EvenUniform(dist.Distribution):
        arg_constraints = {}
        support = EvenSupport()

        def log_prob(self, value):
            return jnp.full_like(value, -jnp.log(4.0), dtype=float)

    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    distribution = dist.ZeroInflatedDistribution(
        EvenUniform(), validate_args=True, **kwargs
    )
    assert distribution.support(2)
    assert not distribution.support(3)
    assert_allclose(jnp.exp(distribution.log_prob(2)), 0.125)
    assert_allclose(jnp.exp(distribution.log_prob(0)), 0.625)
    assert distribution.support is distribution.base_dist.support


@pytest.mark.parametrize("logits", [False, True])
def test_zero_inflated_scalar_support_mask(logits):
    class ScalarMask(constraints.Constraint):
        is_discrete = True

        def __call__(self, value):
            return jnp.all(jnp.asarray(value) >= 3)

        def feasible_like(self, prototype):
            return jnp.full_like(prototype, 3)

    class ScalarMaskBase(dist.Distribution):
        arg_constraints = {}
        support = ScalarMask()

        def log_prob(self, value):
            return -jnp.asarray(value, dtype=float)

    kwargs = {"gate_logits": 0.0} if logits else {"gate": 0.5}
    distribution = dist.ZeroInflatedDistribution(ScalarMaskBase(), **kwargs)
    values = jnp.array([3, 4, 5])
    assert_allclose(distribution.log_prob(values), -values - np.log(2), rtol=1e-6)


def test_zero_inflated_custom_inhomogeneous_membership():
    class BatchedSupport(constraints.Constraint):
        is_discrete = True

        def __call__(self, value):
            return (value >= np.array([0, 1])) & (value <= np.array([1, 2]))

    class BatchedBase(dist.Distribution):
        arg_constraints = {}
        support = BatchedSupport()
        has_enumerate_support = True

        def __init__(self):
            super().__init__((2,))

        def enumerate_support(self, expand=True):
            return jnp.array([[0, 1], [1, 2]])

    distribution = dist.ZeroInflatedProbs(BatchedBase(), gate=0.5)
    with pytest.raises(NotImplementedError, match="Inhomogeneous zero membership"):
        distribution.enumerate_support()


def test_zero_inflated_traced_membership_enumeration_error():
    class TracedSupport(constraints.Constraint):
        is_discrete = True

        def __init__(self, lower):
            self.lower = lower

        def __call__(self, value):
            return value >= self.lower

    class TracedBase(dist.Distribution):
        arg_constraints = {}
        has_enumerate_support = True

        def __init__(self, lower):
            self._support = TracedSupport(lower)
            super().__init__()

        @property
        def support(self):
            return self._support

        def enumerate_support(self, expand=True):
            return jnp.arange(3)

    @jax.jit
    def enumerate_values(lower):
        return dist.ZeroInflatedProbs(TracedBase(lower), gate=0.5).enumerate_support()

    with pytest.raises(NotImplementedError, match="Zero membership must be concrete"):
        enumerate_values(1)


@pytest.mark.parametrize(
    "make_dist",
    [
        lambda p: dist.BernoulliProbs(p),
        lambda p: dist.ZeroInflatedPoisson(gate=p, rate=2.0),
        lambda p: dist.ZeroInflatedDistribution(dist.GeometricLogits(0), gate=p),
        lambda p: dist.HurdlePoisson(gate=p, rate=2.0),
        lambda p: dist.GeometricLogits(p),
    ],
    ids=[
        "bernoulli",
        "zero_inflated_poisson",
        "zero_inflated_geometric",
        "hurdle_poisson",
        "geometric_logits",
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("param", [0, np.array([0, 1, 0])])
def test_integer_parameter_predictive(make_dist, compiled, param):
    """Integer parameters work through seeding, plates and expanded distributions."""

    def model(p):
        with numpyro.plate("items", 3):
            numpyro.sample("y", make_dist(p))

    predictive = Predictive(model, num_samples=5)
    if compiled:
        predictive = jax.jit(predictive)
    integer_param = jnp.asarray(param)
    float_param = integer_param.astype(jnp.result_type(integer_param, float))
    actual = predictive(random.key(1), integer_param)["y"]
    expected = predictive(random.key(1), float_param)["y"]
    assert_array_equal(actual, expected)
    assert actual.shape == (5, 3)


@pytest.mark.parametrize(
    "make_dist, attribute, has_entropy, values",
    [
        (dist.GeometricProbs, "probs", True, [1, 1]),
        (dist.GeometricLogits, "logits", True, [0, 1]),
        (dist.BernoulliProbs, "probs", True, [0, 1]),
        (dist.BernoulliLogits, "logits", True, [0, 1]),
        (lambda p: dist.BinomialLogits(p, 3), "logits", False, [0, 1]),
        (lambda p: dist.NegativeBinomialLogits(3.0, p), "logits", False, [0, 1]),
        (dist.CategoricalLogits, "logits", True, [0, 1]),
        (dist.MultinomialLogits, "logits", False, [0, 1]),
        (
            lambda p: dist.ZeroInflatedLogits(dist.Poisson(2.0), p),
            "gate_logits",
            False,
            [0, 1],
        ),
        (
            lambda p: dist.HurdleLogits(dist.Poisson(2.0), p),
            "gate_logits",
            False,
            [0, 1],
        ),
        (lambda p: dist.ZeroInflatedPoisson(gate=p, rate=2.0), "gate", False, [0, 1]),
        (lambda p: dist.HurdlePoisson(gate=p, rate=2.0), "gate", False, [0, 1]),
    ],
)
@pytest.mark.parametrize("dtype", [int, np.uint8, np.bool_])
@pytest.mark.parametrize("compiled", [False, True])
def test_discrete_inexact_parameter_methods(
    make_dist, attribute, has_entropy, values, dtype, compiled
):
    parameter = np.array(values, dtype=dtype)
    expected_parameter = jnp.asarray(parameter).astype(jnp.result_type(float))

    def evaluate(p):
        d = make_dist(p)
        return (
            getattr(d, attribute),
            d.sample(random.key(3), (8,)),
            d.log_prob(
                jnp.array([[1, 0], [0, 1]])
                if d.event_shape
                else jnp.array([0, 1])[:, None]
            ),
            d.mean,
            d.variance,
            d.entropy() if has_entropy else 0.0,
        )

    if compiled:
        evaluate = jax.jit(evaluate)
    actual = evaluate(parameter)
    expected = evaluate(expected_parameter)
    assert jnp.issubdtype(actual[0].dtype, jnp.floating)
    for value, reference in zip(actual, expected):
        assert_allclose(value, reference, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "make_dist",
    [
        dist.GeometricProbs,
        dist.GeometricLogits,
        dist.BernoulliProbs,
        dist.BernoulliLogits,
        lambda p: dist.BinomialLogits(p, 3),
        lambda p: dist.NegativeBinomialLogits(3.0, p),
        dist.CategoricalLogits,
        dist.MultinomialLogits,
        lambda p: dist.ZeroInflatedLogits(dist.Poisson(2.0), p),
        lambda p: dist.HurdleLogits(dist.Poisson(2.0), p),
        lambda p: dist.ZeroInflatedPoisson(gate=p, rate=2.0),
        lambda p: dist.HurdlePoisson(gate=p, rate=2.0),
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
def test_discrete_list_parameters(make_dist, compiled):
    def evaluate(p):
        d = make_dist(p)
        return (
            d.sample(random.key(4), (8,)),
            d.log_prob(
                jnp.array([[1, 0], [0, 1]])
                if d.event_shape
                else jnp.array([0, 1])[:, None]
            ),
            d.mean,
            d.variance,
        )

    if compiled:
        evaluate = jax.jit(evaluate)
    actual = evaluate([0.3, 0.5])
    expected = evaluate(jnp.array([0.3, 0.5]))
    for value, reference in zip(actual, expected):
        assert_allclose(value, reference, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "make_dist, attribute",
    [
        (dist.GeometricProbs, "probs"),
        (dist.GeometricLogits, "logits"),
        (dist.BernoulliProbs, "probs"),
        (dist.CategoricalLogits, "logits"),
        (lambda p: dist.ZeroInflatedPoisson(gate=p, rate=2.0), "gate"),
        (lambda p: dist.HurdlePoisson(gate=p, rate=2.0), "gate"),
    ],
)
def test_discrete_host_parameter_storage(make_dist, attribute):
    parameter = np.array([0.3, 0.5])
    d = make_dist(parameter)
    assert isinstance(getattr(d, attribute), np.ndarray)


@pytest.mark.parametrize("make_dist", [dist.GeometricProbs, dist.GeometricLogits])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("compiled", [False, True])
def test_geometric_weak_parameter_dtype(make_dist, dtype, compiled):
    def evaluate(value):
        return make_dist(0.3).log_prob(value)

    if compiled:
        evaluate = jax.jit(evaluate)
    value = jnp.array(1.0, dtype=dtype)
    assert evaluate(value).dtype == value.dtype


@pytest.mark.parametrize("compiled", [False, True])
def test_zero_inflated_weak_parameter_dtype(compiled):
    def evaluate(rate):
        return dist.ZeroInflatedPoisson(0.3, rate).mean

    if compiled:
        evaluate = jax.jit(evaluate)
    rate = jnp.float32(2.0)
    assert evaluate(rate).dtype == rate.dtype


@pytest.mark.parametrize(
    "make_dist, parameter",
    [
        (dist.BernoulliLogits, 0),
        (dist.BernoulliLogits, True),
        (dist.GeometricProbs, 1),
        (dist.GeometricLogits, 0),
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
def test_discrete_integer_scalar_dtype(make_dist, parameter, compiled):
    def evaluate(value):
        return (
            make_dist(float(parameter)).log_prob(value),
            make_dist(parameter).log_prob(value),
        )

    if compiled:
        evaluate = jax.jit(evaluate)
    value = jnp.array(1.0, dtype=jnp.bfloat16)
    float_score, integer_score = evaluate(value)
    assert integer_score.dtype == value.dtype
    assert_array_equal(integer_score, float_score)


@pytest.mark.parametrize("rate", [0.3, 3.0, 100.0])
@pytest.mark.parametrize("compiled", [False, True])
def test_poisson_cdf_support_limits(rate, compiled):
    values = jnp.array([-jnp.inf, -3.0, -1.5, -1.0, -0.5, 0.0, 2.5, jnp.inf])

    def evaluate(r):
        return dist.Poisson(r).cdf(values)

    if compiled:
        evaluate = jax.jit(evaluate)
    actual = evaluate(rate)
    assert_allclose(actual, osp.poisson.cdf(np.asarray(values), rate), atol=1e-6)
    derivative = jax.jacfwd(evaluate)(rate)
    finite = np.isfinite(np.asarray(values))
    expected = np.zeros(values.shape)
    expected[finite] = -osp.poisson.pmf(np.floor(np.asarray(values)[finite]), rate)
    assert_allclose(derivative, expected, atol=1e-6)
    assert jnp.isnan(dist.Poisson(rate).cdf(jnp.nan))


def test_beta_icdf_median():
    # Just below 0.5, TFP's symmetry step rounds 1 - q back to 0.5.
    half = jnp.array(0.5)
    q = jnp.stack([half, jnp.nextafter(half, 0.0)])
    d = dist.Beta(0.5, 0.3)
    expected = osp.beta(0.5, 0.3).ppf(np.asarray(q))
    assert_allclose(d.icdf(q), expected, rtol=1e-4)
    assert_allclose(vmap(grad(d.icdf))(q), jnp.exp(-d.log_prob(expected)), rtol=1e-4)


def test_skew_multivariate_normal_matches_scipy_skewnorm():
    loc, scale, skewness = 0.5, 2.0, 4.0
    d = dist.SkewMultivariateNormal(
        np.array([loc]), np.array([[scale]]), np.array([skewness])
    )
    reference = osp.skewnorm(skewness, loc=loc, scale=scale)
    value = np.linspace(-15.0, 15.0, 31)
    assert_allclose(d.log_prob(value[:, None]), reference.logpdf(value), rtol=1e-5)
    assert_allclose(d.mean, [reference.mean()], rtol=1e-5)
    assert_allclose(d.variance, [reference.var()], rtol=1e-5)
    samples = d.sample(random.key(0), (20_000,))[:, 0]
    assert osp.kstest(np.asarray(samples), reference.cdf).pvalue > 0.01


@pytest.mark.parametrize("skewness", [(3.0, -1.0), (1e4, 1e4)])
def test_skew_multivariate_normal_sample_moments(skewness):
    scale_tril = np.array([[1.0, 0.0], [0.5, 1.2]])
    d = dist.SkewMultivariateNormal(np.ones(2), scale_tril, np.array(skewness))
    samples = np.asarray(d.sample(random.key(1), (200_000,)))
    assert_allclose(samples.mean(0), d.mean, atol=0.02)
    assert_allclose(np.cov(samples.T), d.covariance_matrix, atol=0.03)
    assert_allclose(jnp.diagonal(d.covariance_matrix), d.variance, rtol=1e-5)


def test_skew_multivariate_normal_density_matches_moments():
    scale_tril = np.array([[1.0, 0.0], [0.5, 1.2]])
    d = dist.SkewMultivariateNormal(0.0, scale_tril, np.array([3.0, -1.0]))
    grid = np.linspace(-9.0, 9.0, 361)
    points = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1)
    weight = np.exp(np.asarray(d.log_prob(points), dtype=np.float64))
    weight *= (grid[1] - grid[0]) ** 2
    assert_allclose(weight.sum(), 1.0, atol=1e-4)
    mean = np.einsum("ij,ijk->k", weight, points)
    second = np.einsum("ij,ijk,ijl->kl", weight, points, points)
    assert_allclose(mean, d.mean, atol=1e-4)
    assert_allclose(second - np.outer(mean, mean), d.covariance_matrix, atol=1e-4)


@pytest.mark.parametrize(
    "value, skewness",
    [
        ((-20.0, -20.0), (5.0, 5.0)),  # the normal cdf underflows
        ((0.0, 0.0), (0.0, 0.0)),
        ((1.0, -1.0), (1e6, 1e6)),
    ],
)
def test_skew_multivariate_normal_stability(value, skewness):
    value, skewness, loc = np.array(value), np.array(skewness), np.zeros(2)
    scale_tril = np.array([[1.0, 0.0], [0.5, 1.0]])

    def log_prob(value, *params):
        return dist.SkewMultivariateNormal(*params).log_prob(value)

    def total_sample(*params):
        d = dist.SkewMultivariateNormal(*params)
        return d.sample(random.key(0), (5,)).sum()

    precision = np.linalg.inv(scale_tril @ scale_tril.T)
    scaled = skewness / np.sqrt((scale_tril**2).sum(-1))
    arg = scaled @ value
    expected = (
        np.log(2.0)
        + osp.multivariate_normal(loc, scale_tril @ scale_tril.T).logpdf(value)
        + osp.norm.logcdf(arg)
    )
    assert_allclose(log_prob(value, loc, scale_tril, skewness), expected, rtol=1e-5)

    grads = grad(log_prob, (0, 1, 2, 3))(value, loc, scale_tril, skewness)
    # pdf / cdf; subtracting their logs would lose precision for large `arg`
    hazard = np.sqrt(2 / np.pi) / scipy.special.erfcx(-arg / np.sqrt(2))
    expected_grad = -precision @ value + hazard * scaled
    assert_allclose(grads[0], expected_grad, rtol=1e-4, atol=1e-5)
    assert_allclose(grads[1], -expected_grad, rtol=1e-4, atol=1e-5)
    sample_grads = grad(total_sample, (0, 1, 2))(loc, scale_tril, skewness)
    for g in (*grads, *sample_grads):
        assert jnp.all(jnp.isfinite(g))


def test_skew_multivariate_normal_vmap_log_prob():
    # `batch_shape` is static, so it is stale once the parameters are unbatched
    loc = np.arange(6.0).reshape((3, 2))
    scale_tril = np.broadcast_to(np.array([[1.0, 0.0], [0.5, 1.2]]), (3, 2, 2))
    d = dist.SkewMultivariateNormal(loc, scale_tril, loc - 2.0)
    actual = vmap(lambda d, x: d.log_prob(x))(d, loc)
    assert_allclose(actual, d.log_prob(loc), rtol=1e-6)


@pytest.mark.parametrize(
    "loc_batch, tril_batch, skew_batch, value_batch",
    [
        ((), (3,), (), ()),
        ((3,), (4, 1), (1,), (5, 4, 3)),
        ((), (), (3,), (4, 1)),
    ],
)
def test_skew_multivariate_normal_broadcasting(
    loc_batch, tril_batch, skew_batch, value_batch
):
    rng = np.random.default_rng(0)
    loc = rng.normal(size=loc_batch + (2,))
    scale_tril = np.tril(rng.uniform(0.5, 1.5, size=tril_batch + (2, 2)))
    skewness = rng.normal(size=skew_batch + (2,))
    value = rng.normal(size=value_batch + (2,))

    d = dist.SkewMultivariateNormal(loc, scale_tril, skewness)
    batch_shape = np.broadcast_shapes(loc_batch, tril_batch, skew_batch)
    assert d.batch_shape == batch_shape
    assert d.sample(random.key(0), (7,)).shape == (7, *batch_shape, 2)
    assert d.mean.shape == d.variance.shape == (*batch_shape, 2)
    assert d.covariance_matrix.shape == (*batch_shape, 2, 2)

    actual = d.log_prob(value)
    shape = np.broadcast_shapes(value_batch, batch_shape)
    assert actual.shape == shape
    values = np.broadcast_to(value, shape + (2,))
    locs = np.broadcast_to(loc, shape + (2,))
    trils = np.broadcast_to(scale_tril, shape + (2, 2))
    skews = np.broadcast_to(skewness, shape + (2,))
    expected = np.empty(shape)
    for i in np.ndindex(*shape):
        scaled = skews[i] / np.sqrt((trils[i] ** 2).sum(-1))
        expected[i] = (
            np.log(2.0)
            + osp.multivariate_normal(locs[i], trils[i] @ trils[i].T).logpdf(values[i])
            + osp.norm.logcdf(scaled @ (values[i] - locs[i]))
        )
    assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
