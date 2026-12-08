# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


from collections import namedtuple
import functools
import math
from math import pi
import operator
from typing import Any, Optional

import jax
from jax import Array, lax
import jax.numpy as jnp
import jax.random as random
from jax.scipy import special
from jax.scipy.special import i0e, i1e, logsumexp, ndtr
from jax.typing import ArrayLike

from numpyro.distributions import constraints
from numpyro.distributions.distribution import Distribution
from numpyro.distributions.util import (
    assert_one_of,
    lazy_property,
    promote_shapes,
    safe_normalize,
    validate_sample,
    von_mises_centered,
)
from numpyro.util import is_prng_key, while_loop


def _numel(shape: tuple[int, ...]) -> int:
    return functools.reduce(operator.mul, shape, 1)


def log_I1(orders: int, value: ArrayLike, terms: int = 250) -> Array:
    r"""Compute first n log modified bessel function of first kind
    .. math ::
        \log(I_v(z)) = v*\log(z/2) + \log(\sum_{k=0}^\inf \exp\left[2*k*\log(z/2) - \sum_kk^k log(kk)
        - \lgamma(v + k + 1)\right])
    :param orders: orders of the log modified bessel function.
    :param value: values to compute modified bessel function for
    :param terms: truncation of summation
    :return: 0 to orders modified bessel function
    """
    orders = orders + 1
    if jnp.ndim(value) == 0:
        vshape = (1,)
    else:
        vshape = jnp.shape(value)
    value = jnp.reshape(value, (-1, 1))
    flat_vshape = _numel(vshape)

    k = jnp.arange(terms)
    lgammas_all = special.gammaln(jnp.arange(1.0, terms + orders + 1))
    assert lgammas_all.shape == (orders + terms,)  # lgamma(0) = inf => start from 1

    lvalues = jnp.log(value / 2) * k.reshape(1, -1)
    assert lvalues.shape == (flat_vshape, terms)

    lfactorials = lgammas_all[:terms]
    assert lfactorials.shape == (terms,)

    lgammas = jnp.tile(lgammas_all, orders).reshape((orders, -1))
    assert lgammas.shape == (orders, terms + orders)  # lgamma(0) = inf => start from 1

    indices = k[:orders].reshape(-1, 1) + k.reshape(1, -1)
    assert indices.shape == (orders, terms)

    seqs = logsumexp(
        2 * lvalues[None, :, :]
        - lfactorials[None, None, :]
        - jnp.take_along_axis(lgammas, indices, axis=1)[:, None, :],
        -1,
    )
    assert seqs.shape == (orders, flat_vshape)

    i1s = lvalues[..., :orders].T + seqs
    assert i1s.shape == (orders, flat_vshape)
    return i1s.reshape(-1, *vshape)


class VonMises(Distribution):
    r"""The von Mises distribution (circular normal), a continuous distribution
    on the circle parameterized by location :math:`\mu` and concentration
    :math:`\kappa > 0`. It is the circular analogue of the Normal distribution
    and concentrates around :math:`\mu` as :math:`\kappa` grows.

    The Probability Density Function (PDF) is:

    .. math::
        f(x \mid \mu, \kappa) =
        \frac{\exp\!\bigl(\kappa \cos(x - \mu)\bigr)}{2\pi\, I_{0}(\kappa)},
        \quad x \in [-\pi, \pi]

    where :math:`\mu \in \mathbb{R}` is the location (:attr:`loc`),
    :math:`\kappa > 0` is the concentration (:attr:`concentration`), and
    :math:`I_{0}` is the modified Bessel function of the first kind of order
    zero. The closed interval matches :attr:`support`
    (:data:`~numpyro.distributions.constraints.circular`). The density is
    :math:`2\pi`-periodic in :math:`x`, and :meth:`log_prob` wraps ``value``
    modulo :math:`2\pi`. The implementation evaluates the log-density with the
    exponentially scaled Bessel :math:`I_{0}^{e}(\kappa) = I_{0}(\kappa)\,e^{-\kappa}`
    for numerical stability.

    This distribution is supported by a circular constraint from ``-pi`` to
    ``+pi``. By default, the circular support behaves like
    ``constraints.interval(-math.pi, math.pi)``. To avoid issues at the
    boundaries of this interval during sampling, you should reparameterize this
    distribution using ``handlers.reparam`` with a
    :class:`~numpyro.infer.reparam.CircularReparam` reparametrizer in
    the model, e.g.::

        @handlers.reparam(config={"direction": CircularReparam()})
        def model():
            direction = numpyro.sample("direction", VonMises(0.0, 4.0))
            ...
    """

    arg_constraints = {"loc": constraints.real, "concentration": constraints.positive}
    reparametrized_params = ["loc"]
    support = constraints.circular

    def __init__(
        self,
        loc: ArrayLike,
        concentration: ArrayLike,
        *,
        validate_args: Optional[bool] = None,
    ):
        r"""
        :param loc: Location (mean direction) :math:`\mu \in \mathbb{R}`;
            only :math:`\mu \bmod 2\pi` matters.
        :param concentration: Concentration :math:`\kappa > 0`.
        :param validate_args: If True, enforce domain constraints during initialization.
        """
        self.loc, self.concentration = promote_shapes(loc, concentration)

        batch_shape = lax.broadcast_shapes(jnp.shape(concentration), jnp.shape(loc))

        super(VonMises, self).__init__(
            batch_shape=batch_shape, validate_args=validate_args
        )

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        r"""Draw samples by generating a centered von Mises variate and
        shifting by :attr:`loc`, then wrapping into :math:`[-\pi, \pi]`.

        :param key: A JAX PRNG key.
        :param sample_shape: Sample dimensions to prepend to the batch shape.
        :return: Circular samples in :math:`[-\pi, \pi]` (endpoint
            :math:`-\pi` is reachable).
        """
        assert key is not None
        assert is_prng_key(key)
        samples = von_mises_centered(
            key, self.concentration, sample_shape + self.shape()
        )
        samples = samples + self.loc  # VM(0, concentration) -> VM(loc,concentration)
        samples = (samples + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

        return samples

    @validate_sample
    def log_prob(self, value: ArrayLike) -> Array:
        r"""Evaluate the log probability density function at ``value``:

        .. math::
            \ln f(x \mid \mu, \kappa) =
            \kappa\bigl(\cos(x - \mu) - 1\bigr)
            - \log(2\pi)
            - \log I_{0}^{e}(\kappa)

        which equals
        :math:`\kappa\cos(x-\mu) - \log(2\pi) - \log I_{0}(\kappa)`.

        :param value: Angle :math:`x` at which to evaluate the log PDF.
        :return: Log probability density under the von Mises distribution.
        """
        return -(
            jnp.log(2 * jnp.pi) + jnp.log(i0e(self.concentration))
        ) + self.concentration * (jnp.cos((value - self.loc) % (2 * jnp.pi)) - 1)

    @property
    def mean(self) -> Array:
        r"""Circular mean of the von Mises distribution, equal to :attr:`loc`
        wrapped into :math:`[-\pi, \pi]`:

        .. math::
            \mathbb{E}_{\mathrm{circ}}[X] =
            ((\mu + \pi) \bmod 2\pi) - \pi
        """
        return jnp.broadcast_to(
            (self.loc + jnp.pi) % (2.0 * jnp.pi) - jnp.pi, self.batch_shape
        )

    @property
    def variance(self) -> Array:
        r"""Circular variance of the von Mises distribution:

        .. math::
            \mathrm{Var}_{\mathrm{circ}}(X) =
            1 - \frac{I_{1}(\kappa)}{I_{0}(\kappa)}
            = 1 - \frac{I_{1}^{e}(\kappa)}{I_{0}^{e}(\kappa)}

        where :math:`I_{1}` is the modified Bessel function of the first kind
        of order one (evaluated via its exponentially scaled form).
        """
        return jnp.broadcast_to(
            1.0 - i1e(self.concentration) / i0e(self.concentration), self.batch_shape
        )


PhiMarginalState = namedtuple("PhiMarginalState", ["i", "done", "phi", "key"])


class SineSkewed(Distribution):
    r"""Sine-skewing [1] is a procedure for producing a distribution that breaks pointwise symmetry on a torus
    distribution. The new distribution is called the Sine Skewed X distribution, where X is the name of the (symmetric)
    base distribution. Torus distributions are distributions with support on products of circles
    (i.e., :math:`\otimes S^1` where :math:`S^1 = [-pi,pi)`).
    So, a 0-torus is a point, the 1-torus is a circle,
    and the 2-torus is commonly associated with the donut shape.

    Let :math:`f` be the density of ``base_dist`` on the :math:`d`-torus, symmetric
    about its location :math:`\boldsymbol\mu` (``base_dist.mean``), and let
    :math:`\boldsymbol\lambda \in \mathbb{R}^d` be the ``skewness`` with
    :math:`\sum_{i=1}^{d} |\lambda_i| \le 1`. The sine skewed density is

    .. math::
        p(\mathbf{x} \mid \boldsymbol\lambda) = f(\mathbf{x})
        \left(1 + \sum_{i=1}^{d} \lambda_i \sin(x_i - \mu_i)\right),
        \qquad \mathbf{x} \in [-\pi, \pi)^d ,

    so that ``log_prob`` is the base log density plus
    :math:`\log\big(1 + \sum_i \lambda_i \sin(x_i - \mu_i)\big)`. Normalization is
    preserved because :math:`f` is symmetric about :math:`\boldsymbol\mu` and
    :math:`\sin` is odd, so every :math:`\int f(\mathbf{x})\sin(x_i - \mu_i)\,
    d\mathbf{x}` vanishes; the :math:`\ell_1` constraint on
    :math:`\boldsymbol\lambda` keeps the bracket non-negative. Sampling follows
    Section 2.3 of [1]: draw :math:`\mathbf{Y} \sim f` and
    :math:`U \sim \mathrm{Uniform}(0, 1)`, and return :math:`\mathbf{Y}` if
    :math:`U \le \tfrac12\big(1 + \sum_i \lambda_i \sin(Y_i - \mu_i)\big)`, otherwise
    the reflection :math:`2\boldsymbol\mu - \mathbf{Y}`; the result is wrapped to
    :math:`[-\pi, \pi)^d`.

    The sine skewed X distribution is parameterized by a weight parameter for each dimension of the event of X.
    For example with a von Mises distribution over a circle (1-torus), the sine skewed von Mises distribution has one
    skew parameter. The skewness parameters can be inferred using :class:`~numpyro.infer.HMC` or
    :class:`~numpyro.infer.NUTS`. For example, the following will produce a prior over
    skewness for the 2-torus,::

        @numpyro.handlers.reparam(config={'phi_loc': CircularReparam(), 'psi_loc': CircularReparam()})
        def model(obs):
            # Sine priors
            phi_loc = numpyro.sample('phi_loc', VonMises(pi, 2.))
            psi_loc = numpyro.sample('psi_loc', VonMises(-pi / 2, 2.))
            phi_conc = numpyro.sample('phi_conc', Beta(1., 1.))
            psi_conc = numpyro.sample('psi_conc', Beta(1., 1.))
            corr_scale = numpyro.sample('corr_scale', Beta(2., 5.))

            # Skewing prior
            ball_trans = L1BallTransform()
            skewness = numpyro.sample('skew_phi', Normal(0, 0.5).expand((2,)))
            skewness = ball_trans(skewness)  # constraint sum |skewness_i| <= 1

            with numpyro.plate('obs_plate'):
                sine = SineBivariateVonMises(phi_loc=phi_loc, psi_loc=psi_loc,
                                             phi_concentration=70 * phi_conc,
                                             psi_concentration=70 * psi_conc,
                                             weighted_correlation=corr_scale)
                return numpyro.sample('phi_psi', SineSkewed(sine, skewness), obs=obs)

    To ensure the skewing does not alter the normalization constant of the (sine bivariate von Mises) base
    distribution the skewness parameters are constraint. The constraint requires the sum of the absolute values of
    skewness to be less than or equal to one. We can use the :class:`~numpyro.distributions.transforms.L1BallTransform`
    to achieve this.

    In the context of :class:`~numpyro.infer.svi.SVI`, this distribution can freely be used as a likelihood, but use as
    latent variables it will lead to slow inference for 2 and higher dim toruses. This is because the base_dist
    cannot be reparameterized.

    .. note:: An event in the base distribution must be on a d-torus, so the event_shape must be `(d,)`.

    .. note:: For the skewness parameter, it must hold that the sum of the absolute value of its weights for an event
        must be less than or equal to one. See eq. 2.1 in [1].

    .. note::
        ``mean`` returns the base location :math:`\boldsymbol\mu` (``base_dist.mean``),
        not the circular mean of the skewed distribution; ``variance`` is not
        implemented. The base distribution must expose ``mean``, which is used as
        the symmetry center, and must be symmetric about it for the density above
        to be normalized. When validation is enabled, the checks performed by this
        class itself only *warn* on values outside the support of this
        distribution or of the base distribution; however, a ``base_dist``
        constructed with validation enabled (the default) still masks
        out-of-support values to :math:`-\infty` inside its own ``log_prob``, and
        that value is what ``log_prob`` returns.

    **References**
        1. Sine-skewed toroidal distributions and their application in protein bioinformatics
            Ameijeiras-Alonso, J., Ley, C. (2019)

    :param numpyro.distributions.Distribution base_dist: base density on a d-dimensional torus. Supported base
        distributions include: 1D :class:`~numpyro.distributions.VonMises`,
        :class:`~numpyro.distributions.SineBivariateVonMises`, 1D :class:`~numpyro.distributions.ProjectedNormal`,
        and :class:`~numpyro.distributions.Uniform` (-pi, pi).
    :param jax.numpy.array skewness: skewness of the distribution.
    """

    arg_constraints = {"skewness": constraints.l1_ball}
    pytree_data_fields = ("base_dist", "skewness")

    support = constraints.independent(constraints.circular, 1)

    def __init__(
        self,
        base_dist: Distribution,
        skewness: ArrayLike,
        *,
        validate_args: Optional[bool] = None,
    ):
        skewness_shape = jnp.shape(skewness)
        assert base_dist.event_shape == skewness_shape[-1:], (
            "Sine Skewing is only valid with a skewness parameter for each dimension of `base_dist.event_shape`."
        )

        batch_shape = jnp.broadcast_shapes(base_dist.batch_shape, skewness_shape[:-1])
        event_shape = skewness_shape[-1:]
        self.skewness = jnp.broadcast_to(skewness, batch_shape + event_shape)
        self.base_dist = base_dist.expand(batch_shape)
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

    def __repr__(self) -> str:
        args_string = ", ".join(
            [
                "{}: {}".format(
                    p,
                    getattr(self, p)
                    if getattr(self, p).size == 1
                    else getattr(self, p).size,
                )
                for p in self.arg_constraints.keys()
            ]
        )
        return (
            self.__class__.__name__
            + "("
            + f"base_density: {str(self.base_dist)}, "
            + args_string
            + ")"
        )

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        assert key is not None
        base_key, skew_key = random.split(key)
        bd = self.base_dist
        ys = jnp.asarray(bd.sample(base_key, sample_shape))
        u = random.uniform(skew_key, sample_shape + self.batch_shape)

        # Section 2.3 step 3 in [1]
        mask = u <= 0.5 + 0.5 * (
            self.skewness * jnp.sin((ys - bd.mean) % (2 * jnp.pi))
        ).sum(-1)
        mask = mask[..., None]
        samples = (jnp.where(mask, ys, -ys + 2 * bd.mean) + jnp.pi) % (
            2 * jnp.pi
        ) - jnp.pi
        return samples

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> Array:
        if self._validate_args:
            self._validate_sample(value)
        if self.base_dist._validate_args:
            self.base_dist._validate_sample(value)

        # Eq. 2.1 in [1]
        skew_prob = jnp.log1p(
            (self.skewness * jnp.sin((value - self.base_dist.mean) % (2 * jnp.pi))).sum(
                -1
            )
        )
        return jnp.asarray(self.base_dist.log_prob(value)) + skew_prob

    @property
    def mean(self) -> Array:
        """Mean of the base distribution"""
        return self.base_dist.mean


class SineBivariateVonMises(Distribution):
    r"""Unimodal distribution of two dependent angles on the 2-torus
    (:math:`S^1 \otimes S^1`) given by

    .. math::
        C^{-1}\exp(\kappa_1\cos(x_1-\mu_1) + \kappa_2\cos(x_2 -\mu_2) + \rho\sin(x_1 - \mu_1)\sin(x_2 - \mu_2))

    and

    .. math::
        C = (2\pi)^2 \sum_{i=0} {2i \choose i}
        \left(\frac{\rho^2}{4\kappa_1\kappa_2}\right)^i I_i(\kappa_1)I_i(\kappa_2),

    where :math:`I_i(\cdot)` is the modified bessel function of first kind, mu's are the locations of the distribution,
    kappa's are the concentration and rho gives the correlation between angles :math:`x_1` and :math:`x_2`.
    This distribution is helpful for modeling coupled angles such as torsion angles in peptide chains.

    The density is unimodal when :math:`\rho^2 < \kappa_1\kappa_2` and bimodal when
    :math:`\rho^2 > \kappa_1\kappa_2` [1]. Passing ``weighted_correlation``
    :math:`w \in [-1, 1]` sets :math:`\rho = w\sqrt{\kappa_1\kappa_2}`, so
    :math:`|w| < 1` guarantees unimodality.

    The marginal density of the first angle and the conditional of the second
    angle, which ``sample`` uses, are

    .. math::
        f(\phi) \propto \exp\big(\kappa_1 \cos(\phi - \mu_1)\big)\,
        I_0\!\left(\sqrt{\kappa_2^2 + \rho^2 \sin^2(\phi - \mu_1)}\right), \qquad
        \psi \mid \phi \sim \mathrm{VonMises}\!\left(\mu_2 + \beta(\phi),\
        \alpha(\phi)\right),

    with :math:`\alpha(\phi) = \sqrt{\kappa_2^2 + \rho^2\sin^2(\phi - \mu_1)}` and
    :math:`\beta(\phi) = \arctan\!\big(\tfrac{\rho}{\kappa_2}\sin(\phi - \mu_1)\big)`.
    ``sample`` draws :math:`\phi` by rejection sampling from an angular central
    Gaussian envelope (Kent, Ganeiber & Mardia, 2018; see :meth:`sample`), running
    at most ``max_sample_iter`` (1000) rounds, and then draws :math:`\psi` from
    the conditional.

    .. note::
        ``norm_const`` evaluates :math:`\log C` with the series truncated at 50
        terms and :math:`\rho^2` clipped from below at the dtype ``tiny`` before
        taking logarithms. ``mean`` returns the locations :math:`(\mu_1, \mu_2)`
        wrapped to :math:`[-\pi, \pi)`; by the point symmetry of the density about
        :math:`(\mu_1, \mu_2)` this is the circular mean in both regimes, but in the
        bimodal regime it is a saddle point rather than a mode. ``variance`` is not
        implemented. If the rejection sampler has not accepted an entry after
        ``max_sample_iter`` (1000) rounds, that entry is not resampled: its
        :math:`\phi` silently falls back to :math:`\mu_1` (the zero initial state
        of the loop) and :math:`\psi` is drawn from the conditional at that value.

    To infer parameters, use :class:`~numpyro.infer.hmc.NUTS` or :class:`~numpyro.infer.hmc.HMC` with priors that
    avoid parameterizations where the distribution becomes bimodal; see note below.

    .. note:: Sample efficiency drops as

        .. math::
            \frac{\rho^2}{\kappa_1\kappa_2} \rightarrow 1

        because the distribution becomes increasingly bimodal. To avoid inefficient sampling use the
        `weighted_correlation` parameter with a skew away from one (e.g.,
        `TransformedDistribution(Beta(5,5), AffineTransform(loc=-1, scale=2))`).  The `weighted_correlation`
        should be in [-1,1].

    .. note:: The correlation and weighted_correlation params are mutually exclusive.

    .. note:: In the context of :class:`~numpyro.infer.svi.SVI`, this distribution can be used as a likelihood but not
        for latent variables.

    .. note:: Normalization remains accurate for concentrations up to 10,000. Unlike Pyro, there is no assertion to
        verify this during initialization, as JIT-compilation would invalidate such a check.

    **References**
        1. Singh, H., Hnizdo, V., & Demchuk, E. (2002). Probabilistic model for two
           dependent circular variables. *Biometrika*, 89(3), 719–723.

    :param np.ndarray phi_loc: location of first angle
    :param np.ndarray psi_loc: location of second angle
    :param np.ndarray phi_concentration: concentration of first angle
    :param np.ndarray psi_concentration: concentration of second angle
    :param np.ndarray correlation: correlation between the two angles
    :param np.ndarray weighted_correlation: set correlation to weighted_corr * sqrt(phi_conc*psi_conc)
        to avoid bimodality (see note). The `weighted_correlation` should be in [-1,1].
    """

    arg_constraints = {
        "phi_loc": constraints.circular,
        "psi_loc": constraints.circular,
        "phi_concentration": constraints.positive,
        "psi_concentration": constraints.positive,
        "correlation": constraints.real,
    }
    support = constraints.independent(constraints.circular, 1)
    max_sample_iter = 1000

    def __init__(
        self,
        phi_loc: ArrayLike,
        psi_loc: ArrayLike,
        phi_concentration: ArrayLike,
        psi_concentration: ArrayLike,
        correlation: Optional[ArrayLike] = None,
        weighted_correlation: Optional[ArrayLike] = None,
        *,
        validate_args: Optional[bool] = None,
    ):
        assert_one_of(
            correlation=correlation, weighted_correlation=weighted_correlation
        )

        if weighted_correlation is not None:
            correlation = weighted_correlation * jnp.sqrt(
                phi_concentration * psi_concentration
            )
        assert correlation is not None

        batch_shape = lax.broadcast_shapes(
            jnp.shape(phi_loc),
            jnp.shape(psi_loc),
            jnp.shape(phi_concentration),
            jnp.shape(psi_concentration),
            jnp.shape(correlation),
        )
        (
            self.phi_loc,
            self.psi_loc,
            self.phi_concentration,
            self.psi_concentration,
            self.correlation,
        ) = promote_shapes(
            phi_loc,
            psi_loc,
            phi_concentration,
            psi_concentration,
            correlation,
            shape=batch_shape,
        )

        super().__init__(batch_shape, (2,), validate_args=validate_args)

        self.phi_loc = jnp.broadcast_to(self.phi_loc, batch_shape)
        self.psi_loc = jnp.broadcast_to(self.psi_loc, batch_shape)
        self.phi_concentration = jnp.broadcast_to(self.phi_concentration, batch_shape)
        self.psi_concentration = jnp.broadcast_to(self.psi_concentration, batch_shape)
        self.correlation = jnp.broadcast_to(self.correlation, batch_shape)

    @lazy_property
    def norm_const(self) -> Array:
        corr = jnp.reshape(self.correlation, (1, -1))
        conc = jnp.stack(
            (self.phi_concentration, self.psi_concentration), axis=-1
        ).reshape(-1, 2)
        m = jnp.arange(50).reshape(-1, 1)
        num = special.gammaln(2 * m + 1.0)
        den = special.gammaln(m + 1.0)
        lbinoms = num - 2 * den

        fs = lbinoms.reshape(-1, 1) + m * (
            jnp.log(jnp.clip(corr**2, jnp.finfo(jnp.result_type(float)).tiny))
            - jnp.log(4 * jnp.prod(conc, axis=-1))
        )
        num_I1terms = 10_001
        fs += log_I1(49, conc, terms=num_I1terms).sum(-1)
        norm_const = 2 * jnp.log(jnp.array(2 * pi)) + logsumexp(fs, 0)
        return norm_const.reshape(jnp.shape(self.phi_loc))

    @validate_sample
    def log_prob(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        indv = self.phi_concentration * jnp.cos(
            value[..., 0] - self.phi_loc
        ) + self.psi_concentration * jnp.cos(value[..., 1] - self.psi_loc)
        corr = (
            self.correlation
            * jnp.sin(value[..., 0] - self.phi_loc)
            * jnp.sin(value[..., 1] - self.psi_loc)
        )
        return indv + corr - self.norm_const

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        """
        ** References: **
            1. A New Unified Approach for the Simulation of a Wide Class of Directional Distributions
               John T. Kent, Asaad M. Ganeiber & Kanti V. Mardia (2018)
        """
        assert key is not None
        assert is_prng_key(key)
        phi_key, psi_key = random.split(key)

        corr = self.correlation
        conc = jnp.stack((self.phi_concentration, self.psi_concentration))

        eig = 0.5 * (conc[0] - corr**2 / conc[1])
        eig = jnp.stack((jnp.zeros_like(eig), eig))
        eigmin = jnp.where(eig[1] < 0, eig[1], jnp.zeros_like(eig[1], dtype=eig.dtype))
        eig = eig - eigmin
        b0 = self._bfind(eig)

        total = _numel(sample_shape)
        phi_den = log_I1(0, conc[1]).squeeze(0)
        batch_size = _numel(self.batch_shape)
        phi_shape = (total, 2, batch_size)
        phi_state = SineBivariateVonMises._phi_marginal(
            phi_shape,
            phi_key,
            jnp.reshape(conc, (2, batch_size)),
            jnp.reshape(corr, (batch_size,)),
            jnp.reshape(eig, (2, batch_size)),
            jnp.reshape(b0, (batch_size,)),
            jnp.reshape(eigmin, (batch_size,)),
            jnp.reshape(phi_den, (batch_size,)),
        )

        phi = jnp.arctan2(phi_state.phi[:, 1], phi_state.phi[:, 0])

        alpha = jnp.sqrt(
            conc[1].reshape(-1) ** 2 + (corr.reshape(-1) * jnp.sin(phi)) ** 2
        )
        beta = jnp.arctan(corr.reshape(-1) / conc[1].reshape(-1) * jnp.sin(phi))

        psi = VonMises(beta, alpha).sample(psi_key)

        phi_psi = jnp.stack(
            (
                (phi + jnp.reshape(self.phi_loc, -1) + pi) % (2 * pi) - pi,
                (psi + jnp.reshape(self.psi_loc, -1) + pi) % (2 * pi) - pi,
            ),
            axis=-1,
        )

        return phi_psi.reshape(*sample_shape, *self.batch_shape, *self.event_shape)

    @staticmethod
    def _phi_marginal(shape, rng_key, conc, corr, eig, b0, eigmin, phi_den):
        def update_fn(curr: PhiMarginalState) -> PhiMarginalState:
            i, done, phi, key = curr
            phi_key, key = random.split(key)
            accept_key, acg_key, phi_key = random.split(phi_key, 3)

            x = lax.rsqrt(1 + 2 * eig / b0) * random.normal(acg_key, shape)
            x /= jnp.linalg.norm(
                x, axis=1, keepdims=True
            )  # Angular Central Gaussian distribution

            lf: Array = (
                conc[0] * (x[:, 0] - 1)
                + eigmin
                + log_I1(0, jnp.sqrt(conc[1] ** 2 + (corr * x[:, 1]) ** 2)).squeeze(0)
                - phi_den
            )

            lg_inv: Array = 1.0 - b0 / 2 + jnp.log(b0 / 2 + (eig * x**2).sum(1))
            assert lg_inv.shape == lf.shape

            accepted = random.uniform(accept_key, lf.shape) < jnp.exp(lf + lg_inv)
            accepted = accepted[:, None]

            phi = jnp.where(accepted, x, phi)
            return PhiMarginalState(i + 1, done | accepted, phi, key)

        def cond_fn(curr: PhiMarginalState) -> Array:
            return jnp.bitwise_and(
                curr.i < SineBivariateVonMises.max_sample_iter,
                jnp.logical_not(jnp.all(curr.done)),
            )

        phi_state = while_loop(
            cond_fn,
            update_fn,
            PhiMarginalState(
                i=jnp.array(0),
                done=jnp.zeros(shape, dtype=bool),
                phi=jnp.empty(shape, dtype=float),
                key=rng_key,
            ),
        )
        return PhiMarginalState(
            phi_state.i, phi_state.done, phi_state.phi, phi_state.key
        )

    @property
    def mean(self) -> Array:
        """Computes circular mean of distribution. Note: same as location when mapped to support [-pi, pi]"""
        mean = (jnp.stack((self.phi_loc, self.psi_loc), axis=-1) + jnp.pi) % (
            2.0 * jnp.pi
        ) - jnp.pi
        return jnp.broadcast_to(mean, (*self.batch_shape, 2))

    def _bfind(self, eig: Array) -> Array:
        b = eig.shape[0] / 2 * jnp.ones(self.batch_shape, dtype=eig.dtype)
        g1 = jnp.sum(1 / (b + 2 * eig) ** 2, axis=0)
        g2 = jnp.sum(-2 / (b + 2 * eig) ** 3, axis=0)
        return jnp.where(jnp.linalg.norm(eig, axis=0) != 0, b - g1 / g2, b)


class ProjectedNormal(Distribution):
    r"""
    Projected isotropic normal distribution of arbitrary dimension.

    This distribution over directional data is qualitatively similar to the von
    Mises and von Mises-Fisher distributions, but permits tractable variational
    inference via reparametrized gradients.

    If :math:`\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_d)`, then
    :math:`\mathbf{x} = \mathbf{z} / \lVert \mathbf{z} \rVert` follows a projected
    normal distribution on the unit sphere :math:`S^{d-1}`. Its support is
    :data:`~numpyro.distributions.constraints.sphere`, namely
    :math:`\{\mathbf{x} \in \mathbb{R}^d : \lVert \mathbf{x} \rVert = 1\}`.
    Its density with respect to the surface measure on the sphere is obtained by
    integrating the isotropic normal density along the ray through
    :math:`\mathbf{x}` [1],

    .. math::

        p(\mathbf{x} \mid \boldsymbol{\mu}) =
        \frac{e^{-\lVert \boldsymbol{\mu} \rVert^2 / 2}}{(2\pi)^{d/2}}
        \int_0^\infty r^{d-1}
        \exp\left( -\frac{r^2}{2} + r\, \boldsymbol{\mu}^\top \mathbf{x} \right) dr,

    where :math:`\boldsymbol{\mu}` is :attr:`concentration`. While the radial
    integral has a closed form for every nonnegative integer power,
    :meth:`log_prob` implements the resulting density only for :math:`d \in \{2, 3\}`.
    Writing :math:`t = \boldsymbol{\mu}^\top \mathbf{x}` and
    :math:`M_k(t) = \int_0^\infty r^k\, \phi(r-t)\, dr`, where :math:`\phi` is the
    standard normal density, these implemented forms are

    .. math::

        p(\mathbf{x} \mid \boldsymbol{\mu}) =
        \frac{e^{-(\lVert \boldsymbol{\mu} \rVert^2 - t^2) / 2}}{(2\pi)^{(d-1)/2}}
        M_{d-1}(t),

        M_1(t) = t\, \Phi(t) + \phi(t),

        M_2(t) = t\, \phi(t) + (1 + t^2)\, \Phi(t).

    The terms of these forms cancel for :math:`t < -3`, where :meth:`log_prob`
    evaluates :math:`M_k(t)` with a continued fraction instead.

    For :math:`\boldsymbol{\mu} \ne 0`, the intrinsic (Fréchet) mean direction
    and mode are both :math:`\boldsymbol{\mu} / \lVert \boldsymbol{\mu} \rVert`.
    For :math:`\boldsymbol{\mu} = 0`, the distribution is uniform on the sphere
    and has no unique mean direction or mode.

    To use this distribution with autoguides and HMC, use ``handlers.reparam``
    with a :class:`~numpyro.infer.reparam.ProjectedNormalReparam`
    reparametrizer in the model, e.g.::

        @handlers.reparam(config={"direction": ProjectedNormalReparam()})
        def model():
            direction = numpyro.sample("direction",
                                       ProjectedNormal(zeros(3)))
            ...

    [1] D. Hernandez-Stumpfhauser, F.J. Breidt, M.J. van der Woerd (2017)
        "The General Projected Normal Distribution of Arbitrary Dimension:
        Modeling and Bayesian Inference"
        https://doi.org/10.1214/16-BA1031
    """

    arg_constraints = {"concentration": constraints.real_vector}
    reparametrized_params = ["concentration"]
    support = constraints.sphere

    def __init__(
        self, concentration: ArrayLike, *, validate_args: Optional[bool] = None
    ):
        r"""
        :param concentration: Mean vector :math:`\boldsymbol{\mu} \in \mathbb{R}^d`
            of the isotropic normal distribution before projection.
        :param validate_args: If True, enforce domain constraints during initialization.
        """
        assert jnp.ndim(concentration) >= 1
        self.concentration = concentration
        batch_shape = jnp.shape(concentration)[:-1]
        event_shape = jnp.shape(concentration)[-1:]
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

    @property
    def mean(self) -> Array:
        """
        Note this is the mean in the sense of a centroid in the submanifold
        that minimizes expected squared geodesic distance.
        """
        return safe_normalize(self.concentration)

    @property
    def mode(self) -> jax.Array:
        """Mode direction for nonzero :attr:`concentration`."""
        return safe_normalize(self.concentration)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        assert key is not None
        shape = sample_shape + self.batch_shape + self.event_shape
        eps = random.normal(key, shape=shape)
        return safe_normalize(self.concentration + eps)

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> Array:
        r"""Evaluate the log probability density at ``value``.

        This method implements the closed forms described above for event
        dimensions 2 and 3 only.

        :param value: Point on :attr:`support` at which to evaluate the log PDF.
        :param intermediates: Not used.
        :return: Log probability density under the projected normal distribution.
        """
        if self._validate_args:
            event_shape = jnp.shape(value)[-1:]
            if event_shape != self.event_shape:
                raise ValueError(
                    f"Expected event shape {self.event_shape}, but got {event_shape}"
                )
            self._validate_sample(value)
        dim = int(jnp.shape(self.concentration)[-1])
        if dim == 2:
            return _projected_normal_log_prob_2(self.concentration, value)
        if dim == 3:
            return _projected_normal_log_prob_3(self.concentration, value)
        raise NotImplementedError(
            f"ProjectedNormal.log_prob() is not implemented for dim = {dim}. "
            "Consider using handlers.reparam with ProjectedNormalReparam."
        )

    @classmethod
    def infer_shapes(
        cls, concentration: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        batch_shape = concentration[:-1]
        event_shape = concentration[-1:]
        return batch_shape, event_shape


def _projected_normal_log_prob_2(concentration, value):
    def _dot(x, y):
        return (x[..., None, :] @ y[..., None])[..., 0, 0]

    # We integrate along a ray, factorizing the integrand as a product of:
    # a truncated normal distribution over coordinate t parallel to the ray, and
    # a univariate normal distribution over coordinate r perpendicular to the ray.
    t = _dot(concentration, value)
    t2 = t * t
    r2 = _dot(concentration, concentration) - t2
    perp_part = (-0.5) * r2 - 0.5 * math.log(2 * math.pi)

    # This is the log of a definite integral, computed by mathematica:
    # Integrate[x/(E^((x-t)^2/2) Sqrt[2 Pi]), {x, 0, Infinity}]
    # = (t + Sqrt[2/Pi]/E^(t^2/2) + t Erf[t/Sqrt[2]])/2
    para_part = _log_projected_normal_moment(t, 1)

    return para_part + perp_part


def _projected_normal_log_prob_3(concentration, value):
    def _dot(x: Array, y: Array) -> Array:
        return (x[..., None, :] @ y[..., None])[..., 0, 0]

    # We integrate along a ray, factorizing the integrand as a product of:
    # a truncated normal distribution over coordinate t parallel to the ray, and
    # a bivariate normal distribution over coordinate r perpendicular to the ray.
    t = _dot(concentration, value)
    t2 = t * t
    r2 = _dot(concentration, concentration) - t2
    perp_part = (-0.5) * r2 - math.log(2 * math.pi)

    # This is the log of a definite integral, computed by mathematica:
    # Integrate[x^2/(E^((x-t)^2/2) Sqrt[2 Pi]), {x, 0, Infinity}]
    # = t/(E^(t^2/2) Sqrt[2 Pi]) + ((1 + t^2) (1 + Erf[t/Sqrt[2]]))/2
    para_part = _log_projected_normal_moment(t, 2)

    return para_part + perp_part


def _log_projected_normal_moment(t: Array, order: int) -> Array:
    r"""Evaluate :math:`\log M_k(t) = \log \int_0^\infty r^k \phi(r - t)\, dr` for
    ``order`` :math:`k \in \{1, 2\}`.

    For :math:`t \ge -3`, this uses the closed forms given in :class:`ProjectedNormal`.
    For :math:`a = -t > 3`, their two terms cancel almost exactly (and underflow for
    large :math:`a`), so they are rewritten with Laplace's continued fraction for the
    Mills ratio, :math:`\Phi(-a) / \phi(a) = 1 / (a + 1 / (a + 2 / (a + 3 / \dots)))`:

    .. math::

        M_1(t) = \frac{\phi(a)}{a^2 + a g + 1}, \quad
        M_2(t) = \frac{g\, \phi(a)}{a^2 + a g + 1}, \quad
        g = \cfrac{2}{a + \cfrac{3}{a + \cfrac{4}{a + \dots}}},

    which only add positive terms. Truncated after 50 terms, the continued fraction
    is accurate to double precision for :math:`a \ge 3`.
    """
    use_cf = t < -3.0
    # clamp the input of each branch to the region where it is used, so that the
    # branch that is not selected cannot produce nan gradients
    t_direct = jnp.where(use_cf, -3.0, t)
    pdf = jnp.exp(-0.5 * t_direct**2) / math.sqrt(2 * math.pi)
    cdf = ndtr(t_direct)
    if order == 1:
        direct = pdf + t_direct * cdf
    else:
        direct = t_direct * pdf + (1 + t_direct**2) * cdf

    a = jnp.where(use_cf, -t, 3.0)
    g = jnp.zeros_like(a)
    for m in range(50, 1, -1):
        g = m / (a + g)
    log_cf = -0.5 * a**2 - 0.5 * math.log(2 * math.pi) - jnp.log(a * (a + g) + 1)
    if order == 2:
        log_cf = log_cf + jnp.log(g)
    return jnp.where(use_cf, log_cf, jnp.log(direct))
