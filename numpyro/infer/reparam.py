# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
import math
from typing import Iterable, Optional

import numpy as np

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

import numpyro
import numpyro.distributions as dist
from numpyro.distributions import biject_to, constraints
from numpyro.distributions.distribution import Distribution, _peel_event
from numpyro.distributions.stable import (
    _interpolate_hole,
    _positive_stable,
    _standard_stable,
    _tan_half_pi,
)
from numpyro.distributions.transforms import (
    ComposeTransform,
    DiscreteCosineTransform,
    HaarTransform,
    Transform,
)
from numpyro.distributions.util import (
    is_identically_one,
    safe_normalize,
    sum_rightmost,
)
from numpyro.infer.autoguide import AutoContinuous
from numpyro.ops.gaussian import is_gaussian_noise
from numpyro.util import not_jax_tracer


class Reparam(ABC):
    """
    Base class for reparameterizers.
    """

    @abstractmethod
    def __call__(self, name, fn, obs):
        """
        :param str name: A sample site name.
        :param ~numpyro.distributions.Distribution fn: A distribution.
        :param numpy.ndarray obs: Observed value or None.
        :return: A pair (``new_fn``, ``value``).
        """
        return fn, obs

    def _unwrap(self, fn):
        """
        Unwrap Independent(...) and ExpandedDistribution(...) distributions.
        We can recover the input `fn` from the result triple `(fn, expand_shape, event_dim)`
        with `fn.expand(expand_shape).to_event(event_dim - fn.event_dim)`.
        """
        shape = fn.shape()
        event_dim = fn.event_dim
        while isinstance(fn, (dist.Independent, dist.ExpandedDistribution)):
            fn = fn.base_dist
        expand_shape = shape[: len(shape) - fn.event_dim]
        return fn, expand_shape, event_dim

    def _wrap(self, fn, expand_shape, event_dim):
        """
        Wrap in Independent and ExpandedDistribution distributions.
        """
        # Match batch_shape.
        assert fn.event_dim <= event_dim
        fn = fn.expand(expand_shape)  # no-op if expand_shape == fn.batch_shape

        # Match event_dim.
        if fn.event_dim < event_dim:
            fn = fn.to_event(event_dim - fn.event_dim)
        assert fn.event_dim == event_dim
        return fn


class LocScaleReparam(Reparam):
    """
    Generic decentering reparameterizer [1] for latent variables parameterized
    by ``loc`` and ``scale`` (and possibly additional ``shape_params``).

    This reparameterization works only for latent variables, not likelihoods.

    **References:**

    1. *Automatic Reparameterisation of Probabilistic Programs*,
       Maria I. Gorinova, Dave Moore, Matthew D. Hoffman (2019)

    :param float centered: optional centered parameter. If None (default) learn
        a per-site per-element centering parameter in ``[0,1]`` initialized at value 0.5.
        To sample the parameter, consider using :class:`~numpyro.handlers.lift` handler with a
        prior like ``Uniform(0, 1)`` to cast the parameter to a latent variable. If 0, fully
        decenter the distribution; if 1, preserve the centered distribution
        unchanged.
    :param shape_params: list of additional parameter names to copy unchanged from
        the centered to decentered distribution.
    :type shape_params: tuple or list
    """

    def __init__(self, centered=None, shape_params=()):
        assert centered is None or isinstance(
            centered, (int, float, np.generic, np.ndarray, jnp.ndarray)
        )
        assert isinstance(shape_params, (tuple, list))
        assert all(isinstance(name, str) for name in shape_params)
        if centered is not None:
            is_valid = constraints.unit_interval.check(centered)
            if not_jax_tracer(is_valid):
                if not np.all(is_valid):
                    raise ValueError(
                        "`centered` argument does not satisfy `0 <= centered <= 1`."
                    )

        self.centered = centered
        self.shape_params = shape_params

    def __call__(self, name, fn, obs):
        assert obs is None, "LocScaleReparam does not support observe statements"
        support = fn.support
        if isinstance(support, constraints.independent):
            support = fn.support.base_constraint
        if support is not constraints.real:
            raise ValueError(
                "LocScaleReparam only supports distributions with real "
                f"support, but got {support} support at site {name}."
            )

        centered = self.centered
        if is_identically_one(centered):
            return fn, obs
        event_shape = fn.event_shape
        fn, expand_shape, event_dim = self._unwrap(fn)

        # Apply a partial decentering transform.
        params = {key: getattr(fn, key) for key in self.shape_params}
        if self.centered is None:
            centered = numpyro.param(
                "{}_centered".format(name),
                jnp.full(event_shape, 0.5),
                constraint=constraints.unit_interval,
            )
        if isinstance(centered, (int, float, np.generic)) and centered == 0.0:
            params["loc"] = jnp.zeros_like(fn.loc)
            params["scale"] = jnp.ones_like(fn.scale)
        else:
            params["loc"] = fn.loc * centered
            params["scale"] = fn.scale**centered
        decentered_fn = self._wrap(type(fn)(**params), expand_shape, event_dim)

        # Draw decentered noise.
        decentered_value = numpyro.sample("{}_decentered".format(name), decentered_fn)

        # Differentiably transform.
        delta = decentered_value - centered * fn.loc
        value = fn.loc + jnp.power(fn.scale, 1 - centered) * delta

        # Simulate a pyro.deterministic() site.
        return None, value


class TransformReparam(Reparam):
    """
    Reparameterizer for
    :class:`~numpyro.distributions.TransformedDistribution` latent variables.

    This is useful for transformed distributions with complex,
    geometry-changing transforms, where the posterior has simple shape in
    the space of ``base_dist``.

    This reparameterization works only for latent variables, not likelihoods.
    """

    def __call__(self, name, fn, obs):
        assert obs is None, "TransformReparam does not support observe statements"
        fn, expand_shape, event_dim = self._unwrap(fn)
        if not isinstance(fn, dist.TransformedDistribution):
            raise ValueError(
                "TransformReparam does not automatically work with {}"
                " distribution anymore. Please explicitly using"
                " TransformedDistribution(base_dist, AffineTransform(...)) pattern"
                " with TransformReparam.".format(type(fn).__name__)
            )

        # Draw noise from the base distribution.
        base_event_dim = event_dim
        for t in reversed(fn.transforms):
            base_event_dim += t.domain.event_dim - t.codomain.event_dim
        x = numpyro.sample(
            "{}_base".format(name),
            self._wrap(fn.base_dist, expand_shape, base_event_dim),
        )

        # Differentiably transform.
        for t in fn.transforms:
            x = t(x)

        # Simulate a pyro.deterministic() site.
        return None, x


class ProjectedNormalReparam(Reparam):
    """
    Reparametrizer for :class:`~numpyro.distributions.ProjectedNormal` latent
    variables.

    This reparameterization works only for latent variables, not likelihoods.
    """

    def __call__(self, name, fn, obs):
        assert obs is None, "ProjectedNormalReparam does not support observe statements"
        fn, expand_shape, event_dim = self._unwrap(fn)
        assert isinstance(fn, dist.ProjectedNormal)

        # Draw parameter-free noise.
        new_fn = dist.Normal(jnp.zeros(fn.concentration.shape), 1).to_event(1)
        x = numpyro.sample(
            "{}_normal".format(name), self._wrap(new_fn, expand_shape, event_dim)
        )

        # Differentiably transform.
        value = safe_normalize(x + fn.concentration)

        # Simulate a pyro.deterministic() site.
        return None, value


class NeuTraReparam(Reparam):
    """
    Neural Transport reparameterizer [1] of multiple latent variables.

    This uses a trained :class:`~numpyro.infer.autoguide.AutoContinuous`
    guide to alter the geometry of a model, typically for use e.g. in MCMC.
    Example usage::

        # Step 1. Train a guide
        guide = AutoIAFNormal(model)
        svi = SVI(model, guide, ...)
        # ...train the guide...

        # Step 2. Use trained guide in NeuTra MCMC
        neutra = NeuTraReparam(guide)
        model = neutra.reparam(model)
        nuts = NUTS(model)
        # ...now use the model in HMC or NUTS...

    This reparameterization works only for latent variables, not likelihoods.
    Note that all sites must share a single common :class:`NeuTraReparam`
    instance, and that the model must have static structure.

    [1] Hoffman, M. et al. (2019)
        "NeuTra-lizing Bad Geometry in Hamiltonian Monte Carlo Using Neural Transport"
        https://arxiv.org/abs/1903.03704

    :param ~numpyro.infer.autoguide.AutoContinuous guide: A guide.
    :param params: trained parameters of the guide.
    """

    def __init__(self, guide, params):
        if not isinstance(guide, AutoContinuous):
            raise TypeError(
                "NeuTraReparam expected an AutoContinuous guide, but got {}".format(
                    type(guide)
                )
            )
        self.guide = guide
        self.params = params
        try:
            self.transform = self.guide.get_transform(params)
        except (NotImplementedError, TypeError) as e:
            raise ValueError(
                "NeuTraReparam only supports guides that implement "
                "`get_transform` method that does not depend on the "
                "model's `*args, **kwargs`"
            ) from e
        self._x_unconstrained = {}

    def _reparam_config(self, site):
        if site["name"] in self.guide.prototype_trace:
            # We only reparam if this is an unobserved site in the guide
            # prototype trace.
            guide_site = self.guide.prototype_trace[site["name"]]
            if not guide_site.get("is_observed", False):
                return self

    def reparam(self, fn=None):
        return numpyro.handlers.reparam(fn, config=self._reparam_config)

    def __call__(self, name, fn, obs):
        if name not in self.guide.prototype_trace:
            return fn, obs
        assert obs is None, "NeuTraReparam does not support observe statements"

        log_density = 0.0
        compute_density = numpyro.get_mask() is not False
        if not self._x_unconstrained:  # On first sample site.
            # Sample a shared latent.
            model_plates = {
                msg["name"]
                for msg in self.guide.prototype_trace.values()
                if msg["type"] == "plate"
            }
            z_unconstrained = numpyro.sample(
                "{}_shared_latent".format(self.guide.prefix),
                self.guide.get_base_dist().mask(False),
                infer={"block_plates": model_plates},
            )

            # Differentiably transform.
            x_unconstrained = self.transform(z_unconstrained)
            if compute_density:
                # Add the Jacobian of the shared transform once, outside the plates
                # of this site, so that it is not broadcast over their elements.
                log_det = dist.Unit(
                    self.transform.log_abs_det_jacobian(
                        z_unconstrained, x_unconstrained
                    )
                )
                numpyro.sample(
                    "_{}_shared_latent_log_det".format(self.guide.prefix),
                    log_det,
                    obs=log_det.sample(None),
                    infer={"is_auxiliary": True, "block_plates": model_plates},
                )
            self._x_unconstrained = self.guide._unpack_latent(x_unconstrained)

        # Extract a single site's value from the shared latent.
        unconstrained_value = self._x_unconstrained.pop(name)
        transform = biject_to(fn.support)
        value = transform(unconstrained_value)
        if compute_density:
            logdet = transform.log_abs_det_jacobian(unconstrained_value, value)
            logdet = sum_rightmost(
                logdet, jnp.ndim(logdet) - jnp.ndim(value) + len(fn.event_shape)
            )
            log_density = log_density + fn.log_prob(value) + logdet
        numpyro.factor("_{}_log_prob".format(name), log_density)
        return None, value

    def transform_sample(self, latent):
        """
        Given latent samples from the warped posterior (with possible batch dimensions),
        return a `dict` of samples from the latent sites in the model.

        :param latent: sample from the warped posterior (possibly batched).
        :return: a `dict` of samples keyed by latent sites in the model.
        :rtype: dict
        """
        x_unconstrained = self.transform(latent)
        return self.guide._unpack_and_constrain(x_unconstrained, self.params)


class CircularReparam(Reparam):
    """
    Reparametrizer for :class:`~numpyro.distributions.VonMises` latent
    variables.
    """

    def __call__(self, name, fn, obs):
        # Support must be circular
        support = fn.support
        if isinstance(support, constraints.independent):
            support = fn.support.base_constraint
        assert support is constraints.circular
        assert obs is None, "CircularReparam does not support observe statements"

        # Draw parameter-free noise.
        new_fn = dist.ImproperUniform(constraints.real, fn.batch_shape, fn.event_shape)
        value = numpyro.sample(
            f"{name}_unwrapped",
            new_fn,
            obs=obs,
        )

        # Differentiably transform.
        value = jnp.remainder(value + math.pi, 2 * math.pi) - math.pi

        # Simulate a pyro.deterministic() site.
        numpyro.factor(f"{name}_factor", fn.log_prob(value))
        return None, value


class ExplicitReparam(Reparam):
    """
    Explicit reparametrizer of a latent variable :code:`x` to a transformed space
    :code:`y = transform(x)` with more amenable geometry. This reparametrizer is similar
    to :class:`.TransformReparam` but allows reparametrizations to be decoupled from the
    model declaration.

    :param transform: Bijective transform to the reparameterized space.

    **Example:**

    .. doctest::

        >>> from jax import random
        >>> from jax import numpy as jnp
        >>> import numpyro
        >>> from numpyro import handlers, distributions as dist
        >>> from numpyro.infer import MCMC, NUTS
        >>> from numpyro.infer.reparam import ExplicitReparam
        >>>
        >>> def model():
        ...    numpyro.sample("x", dist.Gamma(4, 4))
        >>>
        >>> # Sample in unconstrained space using a soft-plus instead of exp transform.
        >>> reparam = ExplicitReparam(dist.transforms.SoftplusTransform().inv)
        >>> reparametrized = handlers.reparam(model, {"x": reparam})
        >>> kernel = NUTS(model=reparametrized)
        >>> mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=1)
        >>> mcmc.run(random.key(2))  # doctest: +SKIP
        sample: 100%|██████████| 2000/2000 [00:00<00:00, 2306.47it/s, 3 steps of size 9.65e-01. acc. prob=0.93]
    """

    def __init__(self, transform):
        if isinstance(transform, Iterable) and all(
            isinstance(t, dist.transforms.Transform) for t in transform
        ):
            transform = dist.transforms.ComposeTransform(transform)
        self.transform = transform

    def __call__(self, name, fn, obs):
        assert obs is None, "ExplicitReparam does not support observe statements"
        transformed = dist.TransformedDistribution(fn, self.transform)
        x = numpyro.sample(f"{name}_base", transformed)
        return None, self.transform.inv(x)


class UnitJacobianReparam(Reparam):
    """
    Reparameterizer for a :class:`~numpyro.distributions.transforms.Transform`
    whose Jacobian determinant is one.

    The latent variable is reparameterized to a new space ``y = transform(x)``
    via a transform applied to the unconstrained representation of the latent.
    Because the Jacobian determinant is one, the log density of the model is
    unchanged. This reparameterization works only for latent variables, not
    likelihoods. The targeted (e.g. time) axis must be an event dimension.

    This is intended for latent variables with real or independent positive
    support (the transform is applied in the unconstrained representation, via
    ``biject_to(support).inv``). It is not meaningful for non-trivial
    constrained supports such as simplex, ordered, or correlation matrices,
    where the axis-wise transform does not correspond to a useful change of
    geometry.

    :param transform: A transform whose Jacobian has determinant one.
    :param str suffix: A suffix to append to the auxiliary site name.
    """

    def __init__(self, transform: Transform, suffix: str = "transformed") -> None:
        self.transform = transform
        self.suffix = suffix

    def __call__(self, name, fn, obs):
        assert obs is None, "UnitJacobianReparam does not support observe statements"
        fn, expand_shape, event_dim = self._unwrap(fn)

        # Map the constrained latent to the (unconstrained) reparameterized space.
        transform = ComposeTransform([biject_to(fn.support).inv, self.transform])
        base_event_dim = max(event_dim, self.transform.domain.event_dim)

        # Draw noise in the reparameterized space.
        x = numpyro.sample(
            f"{name}_{self.suffix}",
            dist.TransformedDistribution(
                self._wrap(fn, expand_shape, base_event_dim), transform
            ),
        )

        # Differentiably transform back. This simulates a deterministic site.
        return None, transform.inv(x)


class HaarReparam(UnitJacobianReparam):
    """
    Haar wavelet reparameterizer, using a
    :class:`~numpyro.distributions.transforms.HaarTransform`.

    This is useful for sequential models where coupling along a time-like axis
    (e.g. a banded precision matrix) introduces long-range correlation. This
    reparameterizes to a frequency-domain representation where the posterior
    covariance should be closer to diagonal, thereby improving the accuracy of
    diagonal guides in SVI and the effectiveness of a diagonal mass matrix in
    HMC.

    This reparameterization works only for latent variables, not likelihoods.
    The time axis must be an event dimension (e.g. via ``.to_event(1)``).

    :param int dim: Dimension along which to transform. Must be negative. This
        is an absolute dim counting from the right.
    :param bool flip: Whether to flip the time axis before applying the Haar
        transform. Defaults to False.
    """

    def __init__(self, dim: int = -1, flip: bool = False) -> None:
        super().__init__(HaarTransform(dim=dim, flip=flip), suffix="haar")


class DiscreteCosineReparam(UnitJacobianReparam):
    """
    Discrete Cosine reparameterizer, using a
    :class:`~numpyro.distributions.transforms.DiscreteCosineTransform`.

    This is useful for sequential models where coupling along a time-like axis
    (e.g. a banded precision matrix) introduces long-range correlation. This
    reparameterizes to a frequency-domain representation where the posterior
    covariance should be closer to diagonal, thereby improving the accuracy of
    diagonal guides in SVI and the effectiveness of a diagonal mass matrix in
    HMC.

    When reparameterizing variables that are approximately continuous along the
    time dimension, set ``smooth=1``. For variables that are approximately
    continuously differentiable along the time axis, set ``smooth=2``.

    This reparameterization works only for latent variables, not likelihoods.
    The time axis must be an event dimension (e.g. via ``.to_event(1)``).

    :param int dim: Dimension along which to transform. Must be negative. This
        is an absolute dim counting from the right.
    :param float smooth: Smoothing parameter. When 0, this transforms white
        noise to white noise; when 1 this transforms Brownian noise to white
        noise; when -1 this transforms violet noise to white noise; etc. Any
        real number is allowed. See https://en.wikipedia.org/wiki/Colors_of_noise.
    """

    def __init__(self, dim: int = -1, smooth: float = 0.0) -> None:
        super().__init__(DiscreteCosineTransform(dim=dim, smooth=smooth), suffix="dct")


class StudentTReparam(Reparam):
    """
    Auxiliary-variable reparameterizer for
    :class:`~numpyro.distributions.StudentT` latent or observed variables.

    Represents ``StudentT(df, loc, scale)`` as ``Normal(loc, scale / sqrt(gamma))``
    with ``gamma ~ Gamma(df / 2, df / 2)`` sampled at an auxiliary site
    ``{name}_gamma``. The site's distribution becomes conditionally Gaussian,
    which lets :class:`LinearHMMReparam` marginalize it exactly.
    """

    def __call__(
        self, name: str, fn: Distribution, obs: Optional[ArrayLike]
    ) -> tuple[Distribution, Optional[ArrayLike]]:
        fn, expand_shape, event_dim = self._unwrap(fn)
        if not isinstance(fn, dist.StudentT):
            raise ValueError(
                f"StudentTReparam expects a StudentT distribution, got {type(fn).__name__}"
            )
        half_df = 0.5 * fn.df
        gamma = numpyro.sample(
            f"{name}_gamma",
            self._wrap(dist.Gamma(half_df, half_df), expand_shape, event_dim),
        )
        scale = fn.scale * jax.lax.rsqrt(gamma)
        return self._wrap(dist.Normal(fn.loc, scale), expand_shape, event_dim), obs


class LinearHMMReparam(Reparam):
    """
    Reparameterizer for :class:`~numpyro.distributions.LinearHMM` sites,
    optionally wrapped in :class:`~numpyro.distributions.IndependentHMM`.

    Each of ``init``, ``trans`` and ``obs`` is an optional sub-reparameterizer
    applied to the corresponding noise distribution at an auxiliary site
    ``{name}_init``, ``{name}_trans`` or ``{name}_obs``. After
    reparameterization every noise distribution must be Gaussian
    (``MultivariateNormal`` or ``Independent(Normal, 1)``, for example the
    result of :class:`StudentTReparam`); the site is then replaced by a
    :class:`~numpyro.distributions.GaussianHMM` with the hidden states
    marginalized out, wrapped in a
    :class:`~numpyro.distributions.TransformedDistribution` when the
    ``LinearHMM`` has observation transforms.

    Sub-reparameterizers receive ``obs=None`` and must return a distribution
    without a value: the observed data stays on the ``LinearHMM`` site and is
    never forwarded to the ``obs`` sub-reparameterizer (unlike Pyro's
    ``LinearHMMReparam``). This restricts ``obs`` to distribution-rewriting
    reparameterizers such as :class:`StudentTReparam`.

    :param Optional[Reparam] init: sub-reparameterizer for the initial noise.
    :param Optional[Reparam] trans: sub-reparameterizer for the transition
        noise.
    :param Optional[Reparam] obs: sub-reparameterizer for the observation
        noise.
    """

    def __init__(
        self,
        init: Optional[Reparam] = None,
        trans: Optional[Reparam] = None,
        obs: Optional[Reparam] = None,
    ) -> None:
        self.init = init
        self.trans = trans
        self.obs = obs

    def _apply(
        self, reparam: Optional[Reparam], name: str, fn: Distribution, event_dim: int
    ) -> Distribution:
        """
        Reparameterize one noise distribution and check that the result is
        Gaussian.

        :param Optional[Reparam] reparam: sub-reparameterizer, or ``None`` to
            use ``fn`` as is.
        :param str name: auxiliary site name passed to ``reparam``.
        :param Distribution fn: noise distribution whose trailing ``event_dim``
            batch dimensions have been folded into the event.
        :param int event_dim: number of folded dimensions to restore.
        :return: Gaussian noise distribution with the folded dimensions
            restored as batch dimensions.
        :rtype: Distribution
        :raises ValueError: if ``reparam`` returns a value or anything other
            than a distribution, or if the resulting distribution is not
            Gaussian.
        """
        if reparam is not None:
            new_fn, value = reparam(name, fn, None)
            if value is not None:
                raise ValueError(
                    f"sub-reparameterizer for {name} must not return a value"
                )
            if not isinstance(new_fn, Distribution):
                raise ValueError(
                    f"sub-reparameterizer for {name} must return a distribution"
                )
            fn = new_fn
        fn = _peel_event(fn, event_dim)
        if not is_gaussian_noise(fn):
            raise ValueError(
                f"{name} must be a MultivariateNormal or Independent(Normal, 1) "
                f"after reparameterization, got {type(self._unwrap(fn)[0]).__name__}"
            )
        return fn

    def __call__(
        self, name: str, fn: Distribution, obs: Optional[ArrayLike]
    ) -> tuple[Distribution, Optional[ArrayLike]]:
        fn, expand_shape, event_dim = self._unwrap(fn)
        if isinstance(fn, dist.IndependentHMM):
            # The base carries obs_dim as its trailing batch dim; treat it as
            # an extra event dim so enclosing plates only see the outer batch.
            hmm = dist.IndependentHMM(
                self._reparam_linear(name, fn.base_dist, event_dim + 1),
                validate_args=fn._validate_args,
            )
        else:
            hmm = self._reparam_linear(name, fn, event_dim)
        return self._wrap(hmm, expand_shape, event_dim), obs

    def _reparam_linear(
        self, name: str, fn: Distribution, event_dim: int
    ) -> Distribution:
        if not isinstance(fn, dist.LinearHMM):
            raise ValueError(
                "LinearHMMReparam expects a LinearHMM or IndependentHMM, "
                f"got {type(fn).__name__}"
            )
        # Fold time and any reinterpreted batch dims into the event so that
        # enclosing plates broadcast against batch dims only, then restore the
        # per-step noise distributions.
        extra = event_dim - 2
        time_shape = fn.batch_shape + (fn.num_steps,)
        init_dist = self._apply(
            self.init, f"{name}_init", fn.initial_dist.to_event(extra), extra
        )
        trans_dist = self._apply(
            self.trans,
            f"{name}_trans",
            fn.transition_dist.expand(time_shape).to_event(1 + extra),
            1 + extra,
        )
        obs_dist = self._apply(
            self.obs,
            f"{name}_obs",
            fn.observation_dist.expand(time_shape).to_event(1 + extra),
            1 + extra,
        )
        hmm = dist.GaussianHMM(
            init_dist,
            fn.transition_matrix,
            trans_dist,
            fn.observation_matrix,
            obs_dist,
            num_steps=fn.num_steps,
            validate_args=fn._validate_args,
        )
        if fn.transforms:
            hmm = dist.TransformedDistribution(
                hmm, fn.transforms, validate_args=fn._validate_args
            )
        return hmm


def _sample_stable_noise(reparam, name, expand_shape, event_dim):
    # Parameter-free noise of the Chambers-Mallows-Stuck method.
    uniform = numpyro.sample(
        f"{name}_uniform",
        reparam._wrap(dist.Uniform(-math.pi / 2, math.pi / 2), expand_shape, event_dim),
    )
    exponential = numpyro.sample(
        f"{name}_exponential",
        reparam._wrap(dist.Exponential(), expand_shape, event_dim),
    )
    return uniform, exponential


class LatentStableReparam(Reparam):
    """
    Auxiliary variable reparameterizer for :class:`~numpyro.distributions.Stable`
    latent variables.

    This avoids the expensive :meth:`~numpyro.distributions.Stable.log_prob`.
    Following the Chambers-Mallows-Stuck method [1], it draws two
    parameter-free auxiliary variables ``{name}_uniform ~ Uniform(-pi/2, pi/2)``
    and ``{name}_exponential ~ Exponential(1)`` and differentiably transforms
    them into the stable variable, which becomes a deterministic site.

    This reparameterization works only for latent variables, not likelihoods.
    For likelihoods see :class:`SymmetricStableReparam` or
    :class:`StableReparam`.

    **References**

    1. *Univariate Stable Distributions: Models for Heavy Tailed Data*,
       J. P. Nolan (2020)
    """

    def __call__(self, name, fn, obs):
        assert obs is None, "LatentStableReparam does not support observe statements"
        fn, expand_shape, event_dim = self._unwrap(fn)
        assert isinstance(fn, dist.Stable) and fn.coords == "S0", (
            "LatentStableReparam expects a Stable distribution with coords='S0'"
        )

        # Draw parameter-free noise.
        u, e = _sample_stable_noise(self, name, expand_shape, event_dim)

        # Differentiably transform.
        value = fn.loc + fn.scale * _standard_stable(fn.stability, fn.skew, u, e)

        # Simulate a pyro.deterministic() site.
        return None, value


class SymmetricStableReparam(Reparam):
    """
    Auxiliary variable reparameterizer for symmetric
    :class:`~numpyro.distributions.Stable` random variables (those with
    ``skew=0``).

    This avoids the expensive :meth:`~numpyro.distributions.Stable.log_prob`.
    It writes the symmetric stable variable as a
    :class:`~numpyro.distributions.Normal` scale mixture, whose mixing variable
    is a totally skewed stable variable with stability ``stability / 2`` [1]. The
    mixing variable is drawn from the auxiliary sites ``{name}_uniform`` and
    ``{name}_exponential``, and the site keeps a ``Normal`` likelihood, so this
    works for both latent and observed variables.

    **References**

    1. *Option Pricing with Levy-Stable Processes Generated by Levy-Stable
       Integrated Variance*, Á. Cartea and S. Howison (2009)
    """

    def __call__(self, name, fn, obs):
        fn, expand_shape, event_dim = self._unwrap(fn)
        assert isinstance(fn, dist.Stable) and fn.coords == "S0", (
            "SymmetricStableReparam expects a Stable distribution with coords='S0'"
        )
        if not_jax_tracer(fn.skew) and not np.all(np.asarray(fn.skew) == 0):
            raise ValueError(
                f"SymmetricStableReparam requires skew=0, but site {name} has "
                "nonzero skew."
            )

        # Draw parameter-free noise.
        u, e = _sample_stable_noise(self, name, expand_shape, event_dim)

        # Differentiably transform to the mixing variable. Stable(2, 0, s, m) is
        # Normal(m, s * sqrt(2)), which fixes the factor 2.
        mixing = _positive_stable(fn.stability / 2, u, e)
        scale = fn.scale * jnp.sqrt(2 * mixing)
        scale = jnp.maximum(scale, jnp.finfo(jnp.result_type(scale)).tiny)

        new_fn = self._wrap(dist.Normal(fn.loc, scale), expand_shape, event_dim)
        return new_fn, obs


class StableReparam(Reparam):
    """
    Auxiliary variable reparameterizer for arbitrary
    :class:`~numpyro.distributions.Stable` random variables.

    This avoids the expensive :meth:`~numpyro.distributions.Stable.log_prob`.
    It writes the stable variable as the sum of a symmetric and a totally
    skewed stable variable (Property 2.3.a of [1]). The totally skewed part is
    drawn as in :class:`LatentStableReparam`, from the auxiliary sites
    ``{name}_t_uniform`` and ``{name}_t_exponential``. The symmetric part is a
    :class:`~numpyro.distributions.Normal` scale mixture as in
    :class:`SymmetricStableReparam`, with mixing variable drawn from
    ``{name}_z_uniform`` and ``{name}_z_exponential``. The site keeps a
    ``Normal`` likelihood, so this works for both latent and observed
    variables.

    **References**

    1. *One-dimensional Stable Distributions*, V. M. Zolotarev (1986)
    """

    def __call__(self, name, fn, obs):
        fn, expand_shape, event_dim = self._unwrap(fn)
        assert isinstance(fn, dist.Stable) and fn.coords == "S0", (
            "StableReparam expects a Stable distribution with coords='S0'"
        )

        # Strategy: Let X ~ S0(a,b,s,m) be the stable variable of interest.
        # 1. WLOG scale and shift so s=1 and m=0, additionally shifting to convert
        #    from Zolotarev's S parameterization to Nolan's S0 parameterization.
        # 2. Decompose X = S + T, where
        #    S ~ S(a,0,...,0) is symmetric and
        #    T ~ S(a,sgn(b),...,0) is totally skewed.
        # 3. Decompose S = G * sqrt(2 * Z) via the symmetric strategy, where
        #    Z is a positive (a/2)-stable variable and G ~ Normal(0,1).
        # 4. Draw Z and T from parameter-free noise: Z = f(Unif,Exp), T = g(Unif,Exp).
        #
        # Solving for the parameters of S and T with s = 1 gives
        #   T.scale = |b| ** (1/a)     S.scale = (1 - |b|) ** (1/a)

        # Draw parameter-free noise.
        z_noise = _sample_stable_noise(self, f"{name}_z", expand_shape, event_dim)
        t_noise = _sample_stable_noise(self, f"{name}_t", expand_shape, event_dim)

        # Differentiably transform.
        a = fn.stability
        mixing = _positive_stable(a / 2, *z_noise)
        t = _standard_stable(a, 1.0, *t_noise)
        eps = jnp.finfo(jnp.result_type(t)).eps
        skew_abs = jnp.clip(jnp.abs(fn.skew), eps, 1 - eps)
        t_scale = skew_abs ** (1 / a)
        s_scale = (1 - skew_abs) ** (1 / a)

        # The S0 shift multiplies a root by an asymptote at stability=1, so it
        # is interpolated across the band that Pyro uses.
        def unsafe_shift(stability):
            root = jnp.sign(fn.skew) * skew_abs ** (1 / stability) - fn.skew
            return root * _tan_half_pi(stability)

        shift = _interpolate_hole(unsafe_shift, a, radius=0.005)
        loc = fn.loc + fn.scale * (jnp.sign(fn.skew) * t_scale * t + shift)
        scale = fn.scale * s_scale * jnp.sqrt(2 * mixing)
        scale = jnp.maximum(scale, jnp.finfo(jnp.result_type(scale)).tiny)

        new_fn = self._wrap(dist.Normal(loc, scale), expand_shape, event_dim)
        return new_fn, obs
