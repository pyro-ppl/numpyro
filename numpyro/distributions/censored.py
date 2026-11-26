# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


from typing import Optional
import warnings

import numpy as np

import jax
from jax import Array, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from numpyro.distributions import constraints
from numpyro.distributions.constraints import Constraint
from numpyro.distributions.distribution import Distribution
from numpyro.distributions.util import log1mexp, promote_shapes, validate_sample
from numpyro.util import find_stack_level, not_jax_tracer


class LeftCensoredDistribution(Distribution):
    r"""
    Distribution wrapper for left-censored outcomes.

    This distribution augments a base distribution with left-censoring,
    so that the likelihood contribution depends on the censoring indicator.

    Let :math:`f` and :math:`F` be the density and cumulative distribution
    function of ``base_dist``. For a reported value :math:`y` with censoring
    indicator :math:`c \in \{0, 1\}` (``censored``), the likelihood is

    .. math::
        p(y \mid c) = f(y)^{1 - c} \, F(y)^{c},

    so that ``log_prob`` evaluates

    .. math::
        \log p(y \mid c) = (1 - c) \log f(y) + c \log F(y).

    When :math:`c = 1` the latent event time :math:`T` is only known to satisfy
    :math:`T \le y`, and the contribution is :math:`P(T \le y) = F(y)`.

    .. note::
        ``log_prob`` evaluates :math:`\log F(y)` as
        ``log(clip(base_dist.cdf(y), 100 * tiny, 1))``, where ``tiny`` is the
        smallest positive normal number of the value dtype, to avoid
        :math:`\log 0`. ``sample`` draws from the *uncensored* base distribution
        and ignores ``censored``. ``mean`` and ``variance`` are not implemented.
        ``support`` is the support of ``base_dist``. ``validate_args`` defaults
        to ``False``; when ``True``, the constructor evaluates ``base_dist.cdf``
        once on a feasible value and raises ``TypeError`` if it is not
        implemented.

    :param base_dist: Parametric distribution for the *uncensored* values
            (e.g., Exponential, Weibull, LogNormal, Normal, etc.).
            This distribution must implement a ``cdf`` method.
    :type base_dist: numpyro.distributions.Distribution
    :param censored: Censoring indicator per observation:
            0 → value is observed exactly
            1 → observation is left-censored at the reported value
            (true value occurred *on or before* the reported value)
    :type censored: array-like of {0,1}

    .. note::
            The ``log_prob(value)`` method expects ``value`` to be the observed upper bound
            for each observation. The contribution to the log-likelihood is:

                    log f(value)    if censored == 0
                    log F(value)    if censored == 1

            where f is the density and F the cumulative distribution function of ``base_dist``.

            This is commonly used in survival analysis, where event times are positive,
            but the approach is more general and can be applied to any distribution
            with a cumulative distribution function, regardless of support.

            In R's ``survival`` package notation, this corresponds to
            ``Surv(time, event, type = 'left')``.

            Example:

                    Surv(time = c(2, 4, 6), event = c(0, 1, 0), type='left')

            means:

                    subject 1 had an event exactly at t=2
                    subject 2 had an event before or at t=4 (left-censored)
                    subject 3 had an event exactly at t=6

    **Example:**

    .. doctest::

            >>> from jax import numpy as jnp
            >>> from numpyro import distributions as dist
            >>> base = dist.LogNormal(0., 1.)
            >>> surv_dist = dist.LeftCensoredDistribution(base, censored=jnp.array([0, 1, 1]))
            >>> loglik = surv_dist.log_prob(jnp.array([2., 4., 6.]))
    """

    _pytree_derived_shapes = ("batch_shape",)
    _shape_params = (("censored", 0),)

    def _infer_batch_shape(self) -> tuple[int, ...]:
        return lax.broadcast_shapes(
            Distribution._infer_batch_shape(self), self.base_dist.batch_shape
        )

    arg_constraints = {"censored": constraints.boolean}
    pytree_data_fields = ("base_dist", "censored", "_support")

    def __init__(
        self,
        base_dist: Distribution,
        censored: ArrayLike = False,
        *,
        validate_args: bool = False,
    ):
        # test if base_dist has an implemented cdf method
        if not hasattr(base_dist, "cdf"):
            raise TypeError(
                f"{type(base_dist).__name__} does not have a 'cdf' method. "
                "Censored distributions require a base distribution with an "
                "implemented cumulative distribution function."
            )

        # Optionally test that cdf actually works (in validate_args mode)
        if validate_args:
            try:
                assert base_dist.support is not None
                test_val = base_dist.support.feasible_like(jnp.zeros(base_dist.shape()))
                _ = base_dist.cdf(test_val)
            except (NotImplementedError, AttributeError) as e:
                raise TypeError(
                    f"{type(base_dist).__name__}.cdf() is not properly implemented."
                ) from e
        batch_shape = lax.broadcast_shapes(base_dist.batch_shape, jnp.shape(censored))
        self.base_dist = base_dist._with_batch_ndims(len(batch_shape))
        self.censored = jnp.array(
            promote_shapes(censored, shape=batch_shape)[0], dtype=jnp.bool
        )
        self._support = self.base_dist.support
        super().__init__(batch_shape, validate_args=validate_args)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        return jnp.asarray(
            self.base_dist.expand(self.batch_shape).sample(key, sample_shape)
        )

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> Constraint:
        assert self._support is not None
        return self._support

    @validate_sample
    def log_prob(self, value: ArrayLike) -> Array:
        dtype = jnp.result_type(value, float)
        minval = 100.0 * jnp.finfo(dtype).tiny

        def log_cdf_censored(x):
            # log(F(x)) with stability
            return jnp.log(jnp.clip(self.base_dist.cdf(x), minval, 1.0))

        return jnp.where(
            self.censored,
            log_cdf_censored(value),  # left-censored observations: log F(t)
            self.base_dist.log_prob(value),  # observed values: log f(t)
        )


class RightCensoredDistribution(Distribution):
    r"""
    Distribution wrapper for right-censored outcomes.

    This distribution augments a base distribution with right-censoring,
    so that the likelihood contribution depends on the censoring indicator.

    Let :math:`f` and :math:`F` be the density and cumulative distribution
    function of ``base_dist``, with survival function :math:`S = 1 - F`. For a
    reported value :math:`y` with censoring indicator :math:`c \in \{0, 1\}`
    (``censored``), the likelihood is

    .. math::
        p(y \mid c) = f(y)^{1 - c} \, S(y)^{c},

    so that ``log_prob`` evaluates

    .. math::
        \log p(y \mid c) = (1 - c) \log f(y) + c \log\big(1 - F(y)\big).

    When :math:`c = 1` the latent event time :math:`T` is only known to satisfy
    :math:`T \ge y`, and the contribution is :math:`P(T \ge y) = 1 - F(y)`.

    .. note::
        ``log_prob`` evaluates :math:`\log(1 - F(y))` as
        ``log1p(-clip(base_dist.cdf(y), 0, 1 - eps))``, where ``eps`` is the
        machine epsilon of the value dtype, to avoid :math:`\log 0`. ``sample``
        draws from the *uncensored* base distribution and ignores ``censored``.
        ``mean`` and ``variance`` are not implemented. ``support`` is the
        support of ``base_dist``. ``validate_args`` defaults to ``False``; when
        ``True``, the constructor evaluates ``base_dist.cdf`` once on a feasible
        value and raises ``TypeError`` if it is not implemented.

    :param base_dist: Parametric distribution for the *uncensored* values
            (e.g., Exponential, Weibull, LogNormal, Normal, etc.).
            This distribution must implement a ``cdf`` method.
    :type base_dist: numpyro.distributions.Distribution
    :param censored: Censoring indicator per observation:
            0 → value is observed exactly
            1 → observation is right-censored at the reported value
            (true value occurred *on or after* the reported value)
    :type censored: array-like of {0,1}

    .. note::
            The ``log_prob(value)`` method expects ``value`` to be the observed lower bound
            for each observation. The contribution to the log-likelihood is:

                    log f(value)    if censored == 0
                    log (1 - F(value))    if censored == 1

            where f is the density and F the cumulative distribution function of ``base_dist``.

            This is commonly used in survival analysis, where event times are positive,
            but the approach is more general and can be applied to any distribution
            with a cumulative distribution function, regardless of support.

            In R's ``survival`` package notation, this corresponds to
            ``Surv(time, event, type = 'right')``.

            Example:

                    Surv(time = c(5, 8, 10), event = c(1, 0, 1))

            means:

                    subject 1 had an event at t=5
                    subject 2 was censored at t=8
                    subject 3 had an event at t=10

    **Example:**

    .. doctest::

            >>> from jax import numpy as jnp
            >>> from numpyro import distributions as dist
            >>> base = dist.Exponential(rate=0.1)
            >>> surv_dist = dist.RightCensoredDistribution(base, censored=jnp.array([0, 1, 0]))
            >>> loglik = surv_dist.log_prob(jnp.array([5., 8., 10.]))
    """

    _pytree_derived_shapes = ("batch_shape",)
    _shape_params = (("censored", 0),)

    def _infer_batch_shape(self) -> tuple[int, ...]:
        return lax.broadcast_shapes(
            Distribution._infer_batch_shape(self), self.base_dist.batch_shape
        )

    arg_constraints = {"censored": constraints.boolean}
    pytree_data_fields = ("base_dist", "censored", "_support")

    def __init__(
        self,
        base_dist: Distribution,
        censored: ArrayLike = False,
        *,
        validate_args: bool = False,
    ):
        # test if base_dist has an implemented cdf method
        if not hasattr(base_dist, "cdf"):
            raise TypeError(
                f"{type(base_dist).__name__} does not have a 'cdf' method. "
                "Censored distributions require a base distribution with an "
                "implemented cumulative distribution function."
            )

        # Optionally test that cdf actually works (in validate_args mode)
        if validate_args:
            try:
                assert base_dist.support is not None
                test_val = base_dist.support.feasible_like(jnp.zeros(base_dist.shape()))
                _ = base_dist.cdf(test_val)
            except (NotImplementedError, AttributeError) as e:
                raise TypeError(
                    f"{type(base_dist).__name__}.cdf() is not properly implemented."
                ) from e
        batch_shape = lax.broadcast_shapes(base_dist.batch_shape, jnp.shape(censored))
        self.base_dist = base_dist._with_batch_ndims(len(batch_shape))
        self.censored = jnp.array(
            promote_shapes(censored, shape=batch_shape)[0], dtype=jnp.bool
        )
        self._support = self.base_dist.support
        super().__init__(batch_shape, validate_args=validate_args)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        return jnp.asarray(
            self.base_dist.expand(self.batch_shape).sample(key, sample_shape)
        )

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> Constraint:
        assert self._support is not None
        return self._support

    @validate_sample
    def log_prob(self, value: ArrayLike) -> Array:
        dtype = jnp.result_type(value, float)
        eps = jnp.finfo(dtype).eps

        def log_survival_censored(x):
            # log(1 - F(x)) with stability
            Fx = jnp.clip(self.base_dist.cdf(x), 0.0, 1 - eps)
            return jnp.log1p(-Fx)

        return jnp.where(
            self.censored,
            log_survival_censored(value),  # censored observations: log S(t)
            self.base_dist.log_prob(value),  # observed values: log f(t)
        )


class IntervalCensoredDistribution(Distribution):
    r"""
    Distribution wrapper for interval-censored outcomes.

    This distribution augments a base distribution with interval censoring,
    so that the likelihood contribution depends on whether the observation is
    exactly observed,
    left-censored, right-censored, interval-censored, or doubly-censored
    (i.e., known to lie outside the observed interval).

    :param base_dist: Parametric distribution for the *uncensored* values
            (e.g., Exponential, Weibull, LogNormal, Normal, etc.).
            This distribution must implement a ``cdf`` method.
    :type base_dist: numpyro.distributions.Distribution
    :param left_censored: Indicator per observation:
            1 → observation is left-censored at the reported upper bound
            0 → not left-censored
    :type left_censored: array-like of {0,1}
    :param right_censored: Indicator per observation:
            1 → observation is right-censored at the reported lower bound
            0 → not right-censored
    :type right_censored: array-like of {0,1}

    .. note::
            The ``log_prob(value)`` method expects ``value`` to be a two-dimensional array
            of shape ``(batch_size, 2)``, where each row is ``(lower, upper)``.
            The contribution to the log-likelihood is determined as follows. With
            value :math:`(l, u)` and indicators :math:`\ell` (``left_censored``) and
            :math:`r` (``right_censored``),

            .. math::
                \log p(l, u \mid \ell, r) =
                \begin{cases}
                    \log F(u) & \ell = 1,\ r = 0 \\
                    \log\big(1 - F(l)\big) & \ell = 0,\ r = 1 \\
                    \log\big(F(u) - F(l)\big) & \ell = 0,\ r = 0,\ l < u \\
                    \log f(l) & \ell = 0,\ r = 0,\ l = u \\
                    \log\big(1 - [F(u) - F(l)]\big) & \ell = 1,\ r = 1
                \end{cases}

            where :math:`f` is the density and :math:`F` the cumulative distribution
            function of ``base_dist``. The five rows correspond to the event lying in
            :math:`(-\infty, u]` (left-censored), in :math:`[l, \infty)`
            (right-censored), in :math:`(l, u]` (interval-censored), exactly at
            :math:`l` (point observation), or outside :math:`(l, u]`
            (doubly-censored).

            This is commonly used in survival analysis, where event times are positive,
            but the approach is general and can be applied to any distribution
            with a cumulative distribution function, regardless of support.

            In R's ``survival`` package notation, this corresponds to
            ``Surv(l, r, type = 'interval2')``.

            Example:

                    Surv(l = c(2, 4, 6), r = c(5, Inf, 9), type = 'interval2')

            means:

                    subject 1 had an event in (2, 5]
                    subject 2 was right-censored at 4
                    subject 3 had an event in (6, 9]

    .. note::
        For numerical stability, :math:`F(l)` and :math:`F(u)` are clipped to
        :math:`[100\,\text{tiny}, 1 - \epsilon]` (``tiny`` the smallest positive
        normal number and ``eps`` the machine epsilon of the value dtype) after
        substituting :math:`F(l) = 0` on left-censored rows and :math:`F(u) = 1`
        on right-censored rows. The interval term is evaluated as
        :math:`\log F(u) + \log\big(1 - e^{\log F(l) - \log F(u)}\big)`, and the
        doubly-censored row applies ``log1mexp`` to it. The point case is detected
        with ``jnp.isclose(l, u)`` and only when neither indicator is set.
        ``event_shape`` is ``(2,)``. ``sample`` draws uncensored scalar values from
        ``base_dist`` (one per batch element, without the interval structure) and
        ignores the censoring indicators. ``mean`` and ``variance`` are not
        implemented. ``validate_args`` defaults to ``False``; when ``True``, the
        constructor evaluates ``base_dist.cdf`` once on a feasible value and
        raises ``TypeError`` if it is not implemented.

    **Example:**

    .. doctest::

            >>> from jax import numpy as jnp
            >>> from numpyro import distributions as dist
            >>> base = dist.Weibull(concentration=2.0, scale=3.0)
            >>> left_censored = jnp.array([0, 0, 0])
            >>> right_censored = jnp.array([0, 1, 0])
            >>> surv_dist = dist.IntervalCensoredDistribution(base, left_censored, right_censored)
            >>> values = jnp.array([
            ...     [2.0, 5.0],
            ...     [4.0, jnp.inf],
            ...     [6.0, 9.0],
            ... ])
            >>> loglik = surv_dist.log_prob(values)
    """

    _pytree_derived_shapes = ("batch_shape",)
    _shape_params = (("left_censored", 0), ("right_censored", 0))

    def _infer_batch_shape(self) -> tuple[int, ...]:
        return lax.broadcast_shapes(
            Distribution._infer_batch_shape(self), self.base_dist.batch_shape
        )

    arg_constraints = {
        "left_censored": constraints.boolean,
        "right_censored": constraints.boolean,
    }
    pytree_data_fields = ("base_dist", "left_censored", "right_censored", "_support")

    def __init__(
        self,
        base_dist: Distribution,
        left_censored: ArrayLike,
        right_censored: ArrayLike,
        *,
        validate_args: bool = False,
    ):
        # Optionally test that cdf actually works (in validate_args mode)
        if validate_args:
            try:
                assert base_dist.support is not None
                test_val = base_dist.support.feasible_like(jnp.zeros(base_dist.shape()))
                _ = base_dist.cdf(test_val)
            except (NotImplementedError, AttributeError) as e:
                raise TypeError(
                    f"{type(base_dist).__name__}.cdf() is not properly implemented."
                ) from e
        batch_shape = lax.broadcast_shapes(
            base_dist.batch_shape, jnp.shape(left_censored), jnp.shape(right_censored)
        )
        self.base_dist = base_dist._with_batch_ndims(len(batch_shape))
        self.left_censored = jnp.array(
            promote_shapes(left_censored, shape=batch_shape)[0], dtype=jnp.bool
        )
        self.right_censored = jnp.array(
            promote_shapes(right_censored, shape=batch_shape)[0], dtype=jnp.bool
        )
        self._support = self.base_dist.support
        super().__init__(batch_shape, event_shape=(2,), validate_args=validate_args)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> Array:
        return jnp.asarray(
            self.base_dist.expand(self.batch_shape).sample(key, sample_shape)
        )

    @constraints.dependent_property(is_discrete=False, event_dim=1)
    def support(self) -> Constraint:
        assert self._support is not None
        return self._support

    def _get_censoring_masks(self, value):
        """Helper to get censoring masks."""

        x1 = jnp.take(value, 0, axis=-1)  # left bound
        x2 = jnp.take(value, 1, axis=-1)  # right bound

        m_left = self.left_censored & (~self.right_censored)  # left-censored only
        m_right = self.right_censored & (~self.left_censored)  # right-censored only
        m_int = (~self.left_censored) & (~self.right_censored)  # interval censored
        m_double = self.left_censored & self.right_censored  # doubly censored
        m_point = jnp.isclose(x1, x2) & m_int  # point observation
        m_int = m_int & (~m_point)  # update interval mask to exclude point obs
        return m_left, m_right, m_int, m_double, m_point

    @validate_sample
    def log_prob(self, value) -> Array:
        dtype = jnp.result_type(value, float)
        minval = 100.0 * jnp.finfo(dtype).tiny  # for values close to 0
        eps = jnp.finfo(dtype).eps  # otherwise

        x1 = jnp.take(value, 0, axis=-1)  # left bound
        x2 = jnp.take(value, 1, axis=-1)  # right bound

        # make masks based on censoring indicators
        m_left, m_right, m_int, m_double, m_point = self._get_censoring_masks(value)

        # Replace potential out-of-support values with finite placeholder BEFORE cdf
        # (value doesn't matter; it will be overwritten)
        feasible_value = self.support.feasible_like(
            jnp.broadcast_to(x1, lax.broadcast_shapes(jnp.shape(x1), self.batch_shape))
        )
        x1_finite = jnp.where(m_left, feasible_value, x1)
        x2_finite = jnp.where(m_right, feasible_value, x2)

        # Calculate CDF on safe values
        F1_tmp = self.base_dist.cdf(x1_finite)
        F2_tmp = self.base_dist.cdf(x2_finite)

        # Overwrite with correct limit values on censored rows
        # Left-censored: F1 := 0
        F1 = jnp.where(m_left, 0.0, F1_tmp)
        # Right-censored: F2 := 1
        F2 = jnp.where(m_right, 1.0, F2_tmp)

        # Stabilize against log(0) and tiny intervals
        F1 = jnp.clip(F1, minval, 1.0 - eps)
        F2 = jnp.clip(F2, minval, 1.0 - eps)

        # Use a stable log-diff for intervals (also covers left/right cases)
        # log(F2 - F1) = logF2 + log1p(-exp(logF1 - logF2))
        logF1 = jnp.log(F1)
        logF2 = jnp.log(F2)

        # jnp.where propagates NaN gradients from unselected branches, so each
        # branch is evaluated on safe inputs before selecting.
        log_diff = jnp.clip(logF1 - logF2, max=-minval)
        safe_log_diff = jnp.where(m_point, -1.0, log_diff)
        lp_interval = logF2 + jnp.log1p(-jnp.exp(safe_log_diff))
        # handle point intervals (x1 == x2) by returning log density instead of log prob
        lp_interval = jnp.where(
            m_point, self.base_dist.log_prob(x1_finite), lp_interval
        )

        # for doubly censored data, the value is not in the interval, so computation is 1 - exp(lp_interval)
        lp_double = log1mexp(jnp.where(m_double, lp_interval, -1.0))

        # Select the right expression per row
        # left: log F(x2)
        lp_left = logF2
        # right: log (1 - F(x1)) = log1p(-F1)
        lp_right = jnp.log1p(-F1)

        logp = jnp.zeros_like(logF1)
        logp = jnp.where(m_left, lp_left, logp)
        logp = jnp.where(m_right, lp_right, logp)
        logp = jnp.where(m_int | m_point, lp_interval, logp)
        logp = jnp.where(m_double, lp_double, logp)
        return logp

    def _validate_sample(self, value: ArrayLike) -> Array:
        if jnp.shape(value)[-1] != 2:
            raise ValueError(
                f"Expected last dimension of `value` to be 2 (lower, upper), but got shape {jnp.shape(value)}"
            )
        x1 = jnp.take(value, 0, axis=-1)  # left bound
        x2 = jnp.take(value, 1, axis=-1)  # right bound
        m_left, m_right, m_int, m_double, m_point = self._get_censoring_masks(value)

        # check validity under base_dist of x1 and x2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x1_mask = self.base_dist._validate_sample(x1)
            x2_mask = self.base_dist._validate_sample(x2)

        mask = jnp.ones_like(x1, dtype=jnp.bool)
        # for left-censored, the upper bound must be in the support of base_dist
        mask = jnp.where(m_left, x2_mask, mask)
        if not_jax_tracer(mask):
            if not np.all(mask):
                warnings.warn(
                    "For left-censored observations, upper bound should be within the support of base_dist. ",
                    stacklevel=find_stack_level(),
                )

        # for right-censored, the lower bound must be in the support of base_dist
        mask = jnp.where(m_right, x1_mask, mask)
        if not_jax_tracer(mask):
            if not np.all(mask):
                warnings.warn(
                    "For right-censored observations, lower bound should be within the support of base_dist. ",
                    stacklevel=find_stack_level(),
                )
        # for interval-censored, doubly censored and point, both bounds must be in the support of base_dist
        mask = jnp.where(
            m_int | m_double | m_point,
            jnp.asarray(x1_mask) & jnp.asarray(x2_mask),
            mask,
        )
        if not_jax_tracer(mask):
            if not np.all(mask):
                warnings.warn(
                    "For interval-censored, doubly-censored, or exact observations,"
                    "lower bound should be within the support of base_dist. ",
                    stacklevel=find_stack_level(),
                )
        # for interval-censored and doubly-censored, upper bound must be > lower bound
        mask = jnp.where(m_int | m_double, mask & (x2 > x1), mask)
        if not_jax_tracer(mask):
            if not np.all(mask):
                warnings.warn(
                    "For interval-censored and doubly-censored observations,"
                    "upper bound should greater than lower bound. ",
                    stacklevel=find_stack_level(),
                )
        return mask
