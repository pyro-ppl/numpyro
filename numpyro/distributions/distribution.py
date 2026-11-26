# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

# The implementation follows the design in PyTorch: torch.distributions.distribution.py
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

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import functools
import inspect
from typing import (
    Any,
    Callable,
    ClassVar,
    Generator,
    Literal,
    Optional,
    Self,
    Sequence,
    TypeVar,
    Union,
    cast,
    overload,
)
import warnings

import numpy as np

import jax
from jax import Array, lax, tree_util
from jax.core import Tracer
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from numpyro.distributions.transforms import AbsTransform, ComposeTransform, Transform
from numpyro.distributions.util import (
    _reshape,
    _shape,
    lazy_property,
    promote_shapes,
    sum_rightmost,
    validate_sample,
)
from numpyro.util import find_stack_level, not_jax_tracer

from . import constraints

_VALIDATION_ENABLED = True


def enable_validation(is_validate: bool = True) -> None:
    """
    Enable or disable validation checks in NumPyro. Validation checks provide useful warnings and
    errors, e.g. NaN checks, validating distribution arguments and support values, etc. which is
    useful for debugging.

    .. note:: This utility does not take effect under JAX's JIT compilation or vectorized
        transformation :func:`jax.vmap`.

    :param bool is_validate: whether to enable validation checks.
    """
    global _VALIDATION_ENABLED
    _VALIDATION_ENABLED = is_validate
    Distribution.set_default_validate_args(is_validate)


@contextmanager
def validation_enabled(is_validate: bool = True) -> Generator[None, None, None]:
    """
    Context manager that is useful when temporarily enabling/disabling validation checks.

    :param bool is_validate: whether to enable validation checks.
    """
    distribution_validation_status = _VALIDATION_ENABLED
    try:
        enable_validation(is_validate)
        yield
    finally:
        enable_validation(distribution_validation_status)


COERCIONS: list[Any] = []

_DistributionT = TypeVar("_DistributionT", bound="Distribution")


class DistributionMeta(type):
    def __init__(
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        init_method = getattr(cls, "__init__")
        signature = inspect.signature(functools.partial(init_method, None))
        cls.__signature__ = signature
        return super().__init__(*args, **kwargs)

    def __call__(
        cls: type[_DistributionT],
        *args: Any,
        **kwargs: Any,
    ) -> _DistributionT:
        for coerce_ in COERCIONS:
            result = coerce_(cls, args, kwargs)
            if result is not None:
                return result
        return super().__call__(*args, **kwargs)


class Distribution(metaclass=DistributionMeta):
    r"""
    Base class for probability distributions in NumPyro. The design largely
    follows from :mod:`torch.distributions`.

    :param batch_shape: The batch shape for the distribution. This designates
        independent (possibly non-identical) dimensions of a sample from the
        distribution. This is fixed for a distribution instance and is inferred
        from the shape of the distribution parameters.
    :param event_shape: The event shape for the distribution. This designates
        the dependent dimensions of a sample from the distribution. These are
        collapsed when we evaluate the log probability density of a batch of
        samples using `.log_prob`.
    :param validate_args: Whether to enable validation of distribution
        parameters and arguments to `.log_prob` method.

    This class defines no density of its own; what every subclass honors is the
    batch/event contract. An instance with ``batch_shape`` :math:`B` and
    ``event_shape`` :math:`E` represents a family :math:`\{p_b : b \in B\}` of
    densities (or mass functions) on :math:`\mathbb{R}^{E}`, one per batch index
    :math:`b`. In terms of this family:

    - ``sample(key, sample_shape=S)`` returns :math:`x` of shape
      :math:`S + B + E` where, for every :math:`s \in S` and :math:`b \in B`,
      :math:`x_{s,b} \sim p_b` independently.
    - ``log_prob(x)`` returns an array of shape
      :math:`\mathrm{broadcast}(x.\mathrm{shape}[:-|E|], B)` with entries
      :math:`\log p_b(x_{\ldots,b})`; event dimensions are never broadcast and
      are summed over inside the density.
    - ``to_event(k)`` (returning :class:`Independent`) moves the :math:`k`
      rightmost batch dimensions into the event, so that
      :math:`\log p(x) = \sum_{i} \log p_{b,i}(x_{b,i})` over the moved indices.
    - ``expand(B')`` (returning :class:`ExpandedDistribution`, or ``self`` when
      :math:`B' = B`) broadcasts :math:`p_b` to the larger batch shape
      :math:`B'`; ``mask(m)`` (returning :class:`MaskedDistribution`, or
      ``self`` when ``m is True``) replaces :math:`\log p_b` by :math:`0` where
      :math:`m_b` is ``False``.
    - ``support`` is a :class:`~numpyro.distributions.constraints.Constraint`
      describing the set on which :math:`p_b` is positive; ``arg_constraints``
      gives the domain of each parameter and drives ``validate_args`` and, unless
      a subclass sets ``pytree_data_fields``, the pytree flattening of the
      instance.
    - ``has_rsample`` is by default ``True`` iff the set of
      ``reparametrized_params`` equals the set of ``arg_constraints`` keys, in
      which case ``rsample`` returns a pathwise-differentiable draw; wrapper
      distributions delegate to their base.

    .. note::
        ``sample``, ``log_prob``, ``mean``, ``variance``, ``mode``, ``cdf``,
        ``icdf``, ``entropy`` and ``enumerate_support`` raise
        ``NotImplementedError`` unless a subclass defines them.

    As an example:

    .. doctest::

       >>> import jax.numpy as jnp
       >>> import numpyro.distributions as dist
       >>> d = dist.Dirichlet(jnp.ones((2, 3, 4)))
       >>> d.batch_shape
       (2, 3)
       >>> d.event_shape
       (4,)
    """

    arg_constraints: dict[str, Any] = {}
    _support: Optional[constraints.Constraint] = None
    _validate_args: bool = _VALIDATION_ENABLED
    _arg_names: ClassVar[Optional[tuple[str, ...]]] = None
    pytree_data_fields: tuple[str, ...] = ()
    pytree_aux_fields: tuple[str, ...] = ("_batch_shape", "_event_shape")
    # Opt-in is deliberately concrete-class-local: subclasses may change their
    # constructor's shape contract without overriding these protected hooks.
    _pytree_derived_shapes: ClassVar[tuple[str, ...]] = ()
    _shape_params: ClassVar[tuple[tuple[str, int], ...]] = ()

    @property
    def support(self) -> Optional[constraints.Constraint]:
        """
        The support of this distribution.
        Subclasses can override this as a class attribute or as a property.
        """
        return self._support

    has_enumerate_support: bool = False
    reparametrized_params: list[str] = []

    # register Distribution as a pytree
    # ref: https://github.com/jax-ml/jax/issues/2916
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        tree_util.register_pytree_node(cls, cls.tree_flatten, cls.tree_unflatten)

    @classmethod
    def gather_pytree_data_fields(cls) -> tuple[str, ...]:
        bases = inspect.getmro(cls)

        all_pytree_data_fields: list[str] = []
        for base in bases:
            if issubclass(base, Distribution):
                all_pytree_data_fields.extend(
                    base.__dict__.get(
                        "pytree_data_fields",
                        tuple(
                            arg
                            for arg in base.__dict__.get("arg_constraints", {})
                            if not isinstance(getattr(cls, arg, None), lazy_property)
                        ),
                    )
                )
        # remove duplicates, keeping MRO order (subclass fields first)
        return tuple(dict.fromkeys(all_pytree_data_fields))

    @classmethod
    def gather_pytree_aux_fields(cls) -> tuple[str, ...]:
        bases = inspect.getmro(cls)

        all_pytree_aux_fields: tuple[str, ...] = ("_validate_args",)
        for base in bases:
            if issubclass(base, Distribution):
                all_pytree_aux_fields += base.__dict__.get("pytree_aux_fields", ())
        # remove duplicates, keeping MRO order (subclass fields first)
        all_pytree_aux_fields = tuple(dict.fromkeys(all_pytree_aux_fields))
        derived = {
            "_" + name for name in cls.__dict__.get("_pytree_derived_shapes", ())
        }
        return tuple(f for f in all_pytree_aux_fields if f not in derived)

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        all_pytree_data_fields_names = type(self).gather_pytree_data_fields()
        all_pytree_data_fields_vals = tuple(
            # getattr(self, attr_name) for attr_name in all_pytree_data_fields_names
            self.__dict__.get(attr_name)
            for attr_name in all_pytree_data_fields_names
        )
        all_pytree_aux_fields_names = type(self).gather_pytree_aux_fields()
        all_pytree_aux_fields_vals = tuple(
            # getattr(self, attr_name) for attr_name in all_pytree_aux_fields_names
            self._validate_args
            if attr_name == "_validate_args"
            else self.__dict__.get(attr_name)
            for attr_name in all_pytree_aux_fields_names
        )
        return (
            all_pytree_data_fields_vals,
            all_pytree_aux_fields_vals,
        )

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[Any, ...], params: tuple[Any, ...]
    ) -> Distribution:
        pytree_data_fields = cls.gather_pytree_data_fields()
        pytree_aux_fields = cls.gather_pytree_aux_fields()

        pytree_data_fields_dict = dict(zip(pytree_data_fields, params))
        pytree_aux_fields_dict = dict(zip(pytree_aux_fields, aux_data))

        d = cls.__new__(cls)

        for k, v in pytree_data_fields_dict.items():
            if v is not None or not isinstance(getattr(cls, k, None), lazy_property):
                setattr(d, k, v)

        for k, v in pytree_aux_fields_dict.items():
            if v is not None or not isinstance(getattr(cls, k, None), lazy_property):
                setattr(d, k, v)

        # Reconstruction must be passive. JAX also unflattens axis specifications
        # and opaque placeholders, neither of which is a valid distribution.
        return d

    @staticmethod
    def set_default_validate_args(value: bool) -> None:
        if value not in [True, False]:
            raise ValueError
        Distribution._validate_args = value

    def __init__(
        self,
        batch_shape: tuple[int, ...] = (),
        event_shape: tuple[int, ...] = (),
        *,
        validate_args: Optional[bool] = None,
    ):
        self._batch_shape = batch_shape
        self._event_shape = event_shape
        if "batch_shape" in type(self).__dict__.get("_pytree_derived_shapes", ()):
            for name, event_ndims in self._shape_params:
                value = self.__dict__.get(name)
                if value is not None:
                    if isinstance(value, (list, tuple)):
                        value = np.asarray(value)
                        setattr(self, name, value)
                    shape = _shape(value)
                    padding = len(batch_shape) + event_ndims - len(shape)
                    if padding > 0:
                        setattr(self, name, _reshape(value, (1,) * padding + shape))
        if validate_args is not None:
            self._validate_args = validate_args
        if self._validate_args:
            self.validate_args(strict=False)
        super(Distribution, self).__init__()

    def get_args(self) -> dict[str, Any]:
        """
        Get arguments of the distribution.
        """
        return {
            param: getattr(self, param)
            for param in self.arg_constraints
            if param in self.__dict__
            or not isinstance(getattr(type(self), param), lazy_property)
        }

    def validate_args(self, strict: bool = True) -> None:
        """
        Validate the arguments of the distribution.

        :param strict: Require strict validation, raising an error if the function is
            called inside jitted code.
        """
        with jax.ensure_compile_time_eval():
            for param, value in self.get_args().items():
                constraint = self.arg_constraints[param]
                if constraints.is_dependent(constraint):
                    continue  # skip constraints that cannot be checked
                is_valid = constraint(value)
                if not_jax_tracer(is_valid):
                    if not np.all(is_valid):
                        raise ValueError(
                            "{} distribution got invalid {} parameter.".format(
                                self.__class__.__name__, param
                            )
                        )
                elif strict:
                    raise RuntimeError("Cannot validate arguments inside jitted code.")

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """
        Returns the shape over which the distribution parameters are batched.

        :return: batch shape of the distribution.
        :rtype: tuple[int, ...]
        """
        if "batch_shape" in type(self).__dict__.get("_pytree_derived_shapes", ()):
            return self._infer_batch_shape()
        return self._batch_shape

    @property
    def event_shape(self) -> tuple[int, ...]:
        """
        Returns the shape of a single sample from the distribution without
        batching.

        :return: event shape of the distribution.
        :rtype: tuple[int, ...]
        """
        if "event_shape" in type(self).__dict__.get("_pytree_derived_shapes", ()):
            return self._infer_event_shape()
        return self._event_shape

    def _infer_batch_shape(self) -> tuple[int, ...]:
        """Infer from canonical stored parameters, without evaluating properties."""
        shapes = []
        for name, event_ndims in self._shape_params:
            value = self.__dict__.get(name)
            if value is not None:
                shape = _shape(value)
                shapes.append(shape[: len(shape) - event_ndims])
        if not shapes:
            return ()
        if len(shapes) == 1 or all(shape == shapes[0] for shape in shapes[1:]):
            return shapes[0]
        return lax.broadcast_shapes(*shapes)

    def _infer_event_shape(self) -> tuple[int, ...]:
        """Override when event sizes are determined by canonical parameters."""
        raise NotImplementedError

    def _with_batch_ndims(self, batch_ndims: int) -> Self:
        """Copy with leading singleton batch axes, without expanding any values.

        This is a constructor-time layout operation, never an unflatten repair.
        Nested distributions keep their concrete type and declared event axes.
        """
        if "batch_shape" not in type(self).__dict__.get("_pytree_derived_shapes", ()):
            # A legacy subclass can have arbitrary internal parameter layouts.
            # Declared shapes do not authorize changing those layouts.
            return self
        padding = batch_ndims - len(self.batch_shape)
        if padding <= 0:
            return self

        def pad(value: Any) -> Any:
            if isinstance(value, Distribution):
                return value._with_batch_ndims(len(value.batch_shape) + padding)
            if isinstance(
                value,
                (
                    np.ndarray,
                    jax.Array,
                    Tracer,
                    np.number,
                    np.bool_,
                    int,
                    float,
                    complex,
                ),
            ):
                # Keep concrete host parameters concrete under jit, since
                # enumeration can need their values to size the support.
                return _reshape(value, (1,) * padding + _shape(value))
            return value

        data, aux = self.tree_flatten()
        data = tree_util.tree_map(
            pad, data, is_leaf=lambda x: isinstance(x, Distribution)
        )
        result = type(self).tree_unflatten(aux, data)
        return cast(Self, result)

    @property
    def event_dim(self) -> int:
        """
        :return: Number of dimensions of individual events.
        :rtype: int
        """
        return len(self.event_shape)

    @property
    def has_rsample(self) -> bool:
        return set(self.reparametrized_params) == set(self.arg_constraints)

    def rsample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        if self.has_rsample:
            return self.sample(key, sample_shape=sample_shape)

        raise NotImplementedError

    def shape(self, sample_shape: tuple[int, ...] = ()) -> tuple[int, ...]:
        """
        The tensor shape of samples from this distribution.

        Samples are of shape::

            d.shape(sample_shape) == sample_shape + d.batch_shape + d.event_shape

        :param tuple sample_shape: the size of the iid batch to be drawn from the
            distribution.
        :return: shape of samples.
        :rtype: tuple
        """
        return sample_shape + self.batch_shape + self.event_shape

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        """
        Returns a sample from the distribution having shape given by
        `sample_shape + batch_shape + event_shape`. Note that when `sample_shape` is non-empty,
        leading dimensions (of size `sample_shape`) of the returned sample will
        be filled with iid draws from the distribution instance.

        :param jax.random.key key: the rng_key key to be used for the distribution.
        :param tuple sample_shape: the sample shape for the distribution.
        :return: an array of shape `sample_shape + batch_shape + event_shape`
        :rtype: numpy.ndarray
        """
        raise NotImplementedError

    def sample_with_intermediates(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> tuple[ArrayLike, list[Any]]:
        """
        Same as ``sample`` except that any intermediate computations are
        returned (useful for `TransformedDistribution`).

        :param jax.random.key key: the rng_key key to be used for the distribution.
        :param tuple sample_shape: the sample shape for the distribution.
        :return: an array of shape `sample_shape + batch_shape + event_shape`
        :rtype: numpy.ndarray
        """
        return self.sample(key, sample_shape=sample_shape), []

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        """
        Evaluates the log probability density for a batch of samples given by
        `value`.

        :param value: A batch of samples from the distribution.
        :param intermediates: Optional intermediates computed during sampling
            (e.g. from :meth:`sample_with_intermediates`) that some
            distributions can reuse to avoid recomputation.
        :return: an array with shape `value.shape[:-self.event_shape]`
        :rtype: ArrayLike
        """
        raise NotImplementedError

    @property
    def mean(self) -> Array:
        """
        Mean of the distribution.
        """
        raise NotImplementedError

    @property
    def variance(self) -> Array:
        """
        Variance of the distribution.
        """
        raise NotImplementedError

    @property
    def mode(self) -> Array:
        """
        Mode of the distribution.
        """
        raise NotImplementedError

    def _validate_sample(self, value: ArrayLike) -> ArrayLike:
        assert self.support is not None
        mask = self.support(value)
        if not_jax_tracer(mask):
            if not np.all(mask):
                warnings.warn(
                    "Out-of-support values provided to log prob method. "
                    "The value argument should be within the support.",
                    stacklevel=find_stack_level(),
                )
        return mask

    @overload
    def __call__(
        self,
        *args: Any,
        rng_key: Optional[ArrayLike] = ...,
        sample_shape: tuple[int, ...] = ...,
        sample_intermediates: Literal[False] = ...,
        **kwargs: Any,
    ) -> ArrayLike: ...

    @overload
    def __call__(
        self,
        *args: Any,
        rng_key: Optional[ArrayLike] = ...,
        sample_shape: tuple[int, ...] = ...,
        sample_intermediates: Literal[True] = ...,
        **kwargs: Any,
    ) -> tuple[ArrayLike, list[Any]]: ...

    def __call__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Union[ArrayLike, tuple[ArrayLike, list[Any]]]:
        key = kwargs.pop("rng_key")
        sample_intermediates = kwargs.pop("sample_intermediates", False)
        if sample_intermediates:
            return self.sample_with_intermediates(key, *args, **kwargs)
        return self.sample(key, *args, **kwargs)

    def to_event(
        self, reinterpreted_batch_ndims: Optional[int] = None
    ) -> "Distribution":
        """
        Interpret the rightmost `reinterpreted_batch_ndims` batch dimensions as
        dependent event dimensions.

        :param reinterpreted_batch_ndims: Number of rightmost batch dims to
            interpret as event dims.
        :return: An instance of `Independent` distribution.
        :rtype: numpyro.distributions.distribution.Independent
        """
        if reinterpreted_batch_ndims is None:
            reinterpreted_batch_ndims = len(self.batch_shape)
        if reinterpreted_batch_ndims == 0:
            return self
        return Independent(self, reinterpreted_batch_ndims)

    def enumerate_support(self, expand: bool = True) -> Array:
        """
        Returns an array with shape `len(support) x batch_shape`
        containing all values in the support.
        """
        raise NotImplementedError

    def entropy(self) -> Array:
        """
        Returns the entropy of the distribution.
        """
        raise NotImplementedError

    def expand(self, batch_shape: Sequence[int]) -> "Distribution":
        """
        Returns a new :class:`ExpandedDistribution` instance with batch
        dimensions expanded to `batch_shape`.

        :param tuple batch_shape: batch shape to expand to.
        :return: an instance of `ExpandedDistribution`.
        :rtype: :class:`ExpandedDistribution`
        """
        batch_shape = tuple(batch_shape)
        if batch_shape == self.batch_shape:
            return self
        return ExpandedDistribution(self, batch_shape)

    def expand_by(self, sample_shape: Sequence[int]) -> "Distribution":
        """
        Expands a distribution by adding ``sample_shape`` to the left side of
        its :attr:`~numpyro.distributions.distribution.Distribution.batch_shape`.
        To expand internal dims of ``self.batch_shape`` from 1 to something
        larger, use :meth:`expand` instead.

        :param tuple sample_shape: The size of the iid batch to be drawn
            from the distribution.
        :return: An expanded version of this distribution.
        :rtype: :class:`ExpandedDistribution`
        """
        return self.expand(tuple(sample_shape) + self.batch_shape)

    def mask(self, mask: Array) -> "MaskedDistribution":
        """
        Masks a distribution by a boolean or boolean-valued array that is
        broadcastable to the distributions
        :attr:`Distribution.batch_shape` .

        :param mask: A boolean or boolean valued array (`True` includes
            a site, `False` excludes a site).
        :type mask: bool or jnp.ndarray
        :return: A masked copy of this distribution.
        :rtype: :class:`MaskedDistribution`

        **Example:**

        .. doctest::

            >>> from jax import random
            >>> import jax.numpy as jnp
            >>> import numpyro
            >>> import numpyro.distributions as dist
            >>> from numpyro.distributions import constraints
            >>> from numpyro.infer import SVI, Trace_ELBO

            >>> def model(data, m):
            ...     f = numpyro.sample("latent_fairness", dist.Beta(1, 1))
            ...     with numpyro.plate("N", data.shape[0]):
            ...         # only take into account the values selected by the mask
            ...         masked_dist = dist.Bernoulli(f).mask(m)
            ...         numpyro.sample("obs", masked_dist, obs=data)


            >>> def guide(data, m):
            ...     alpha_q = numpyro.param("alpha_q", 5., constraint=constraints.positive)
            ...     beta_q = numpyro.param("beta_q", 5., constraint=constraints.positive)
            ...     numpyro.sample("latent_fairness", dist.Beta(alpha_q, beta_q))


            >>> data = jnp.concatenate([jnp.ones(5), jnp.zeros(5)])
            >>> # select values equal to one
            >>> masked_array = jnp.where(data == 1, True, False)
            >>> optimizer = numpyro.optim.Adam(step_size=0.05)
            >>> svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
            >>> svi_result = svi.run(random.key(0), 300, data, masked_array)
            >>> params = svi_result.params
            >>> # inferred_mean is closer to 1
            >>> inferred_mean = params["alpha_q"] / (params["alpha_q"] + params["beta_q"])

        """
        if mask is True:
            return self
        return MaskedDistribution(self, mask)

    @classmethod
    def infer_shapes(
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        r"""
        Infers ``batch_shape`` and ``event_shape`` given shapes of args to
        :meth:`__init__`.

        .. note:: This assumes distribution shape depends only on the shapes
            of tensor inputs, not in the data contained in those inputs.

        :param \*args: Positional args replacing each input arg with a
            tuple representing the sizes of each tensor input.
        :param \*\*kwargs: Keywords mapping name of input arg to tuple
            representing the sizes of each tensor input.
        :returns: A pair ``(batch_shape, event_shape)`` of the shapes of a
            distribution that would be created with input args of the given
            shapes.
        :rtype: tuple
        """
        # Check support at class level - access via cls.support which handles
        # class attributes, properties, and dependent_property correctly.
        # Note: accessing cls.support on a class returns the descriptor or
        # class attribute; dependent_property.event_dim raises NotImplementedError
        # for dynamic supports, which causes infer_shapes to be skipped.
        if (
            cls.support is not None
            and hasattr(cls.support, "event_dim")
            and cast(int, cls.support.event_dim) > 0
        ):
            raise NotImplementedError

        # Convert args to kwargs.
        if cls._arg_names is None:
            sig = inspect.signature(cls.__init__)
            cls._arg_names = tuple(sig.parameters)[1:]
        arg_names = cls._arg_names
        kwargs.update(zip(arg_names, args))

        # Assumes distribution is univariate.
        batch_shapes = []
        for name, shape in kwargs.items():
            if shape is not None:
                event_dim = cls.arg_constraints.get(name, constraints.real).event_dim
                batch_shapes.append(shape[: len(shape) - event_dim])
        batch_shape = lax.broadcast_shapes(*batch_shapes) if batch_shapes else ()
        event_shape = ()
        return batch_shape, event_shape

    def cdf(self, value: ArrayLike) -> Array:
        """
        The cumulative distribution function of this distribution.

        :param value: samples from this distribution.
        :return: output of the cumulative distribution function evaluated at `value`.
        """
        raise NotImplementedError

    def icdf(self, q: ArrayLike) -> Array:
        """
        The inverse cumulative distribution function of this distribution.

        :param q: quantile values, should belong to [0, 1].
        :return: the samples whose cdf values equals to `q`.
        """
        raise NotImplementedError

    @property
    def is_discrete(self) -> bool:
        assert self.support is not None
        return self.support.is_discrete

    def __repr__(self) -> str:
        cls = self.__class__
        return (
            f"<{cls.__module__}.{cls.__name__} object at {id(self):#x} with batch "
            f"shape {self.batch_shape} and event shape {self.event_shape}>"
        )


class ExpandedDistribution(Distribution):
    r"""
    Broadcasts the batch shape of a distribution to a larger ``batch_shape``.

    If the base distribution has batch shape :math:`B_0` (densities
    :math:`p_{b_0}`) and the target batch shape is :math:`B \supseteq B_0` under
    NumPy broadcasting, the expanded distribution has density
    :math:`p_b = p_{\pi(b)}` where :math:`\pi: B \to B_0` maps each batch index
    to the base index it broadcasts from. Consequently

    .. math::
        \log p(x)_b = \log p_{\pi(b)}(x_b), \qquad
        \mathbb{E}[X_b] = \mathbb{E}[X_{\pi(b)}], \qquad
        \operatorname{Var}[X_b] = \operatorname{Var}[X_{\pi(b)}],

    and ``entropy`` broadcasts the same way. Samples are **independent** draws
    for every expanded batch index (not tiled copies of one base draw):
    :math:`x_b \sim p_{\pi(b)}` independently over :math:`b \in B`.

    :param base_dist: The distribution to expand.
    :param batch_shape: The target batch shape; must be broadcastable from
        ``base_dist.batch_shape``.
    :raises ValueError: if ``base_dist.batch_shape`` cannot be broadcast to
        ``batch_shape``.

    .. note::
        Parameter-derived bases are padded with leading singleton batch axes
        without broadcasting their values. Only declared expansion sizes and
        their right-relative batch positions are stored; the current expansion
        layout is inferred from the base parameters. ``sample`` draws independent
        base samples and transposes expanded singleton axes into place.
        ``log_prob`` is the base log density broadcast to
        ``broadcast(batch_shape, value.shape[:-event_dim])``; the value itself
        is passed to the base unchanged. Expanding an ``ExpandedDistribution``
        flattens it to its inner base distribution. The constructor takes no
        ``validate_args`` and ``log_prob`` performs no sample validation.
        ``support``, ``has_rsample`` and ``has_enumerate_support`` are those of
        the base distribution. Usually constructed via
        :meth:`Distribution.expand`.
    """

    arg_constraints = {}
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    pytree_data_fields = ("base_dist",)
    pytree_aux_fields = ("_expansion_sizes", "has_enumerate_support")
    base_dist: Distribution

    def __init__(
        self, base_dist: Distribution, batch_shape: tuple[int, ...] = ()
    ) -> None:
        # Validate against the current wrapper before flattening nested expansion.
        new_shape, _, _ = self._broadcast_shape(base_dist.batch_shape, batch_shape)
        actual_base_dist: Distribution = base_dist
        if isinstance(base_dist, ExpandedDistribution):
            actual_base_dist = base_dist.base_dist
        self.base_dist = actual_base_dist._with_batch_ndims(len(new_shape))
        # Record only explicit expansion dimensions, relative to the right batch
        # boundary. Mapped axes can then be added or removed without stale ranks.
        _, expanded_sizes, interstitial_sizes = self._broadcast_shape(
            self.base_dist.batch_shape, new_shape
        )
        self._expansion_sizes = tuple(expanded_sizes.items()) + tuple(
            interstitial_sizes.items()
        )
        self.has_enumerate_support = bool(actual_base_dist.has_enumerate_support)
        super().__init__(new_shape, actual_base_dist.event_shape)

    def _infer_batch_shape(self) -> tuple[int, ...]:
        shape = list(self.base_dist.batch_shape)
        # Legacy/custom bases retain their original representation, so some
        # declared leading axes may not have corresponding parameter axes.
        declared_rank = max((-axis for axis, _ in self._expansion_sizes), default=0)
        shape = [1] * max(0, declared_rank - len(shape)) + shape
        for axis, size in self._expansion_sizes:
            if shape[axis] not in (1, size):
                raise ValueError(
                    "An expanded batch axis is incompatible with its base."
                )
            shape[axis] = size
        return tuple(shape)

    def _infer_event_shape(self) -> tuple[int, ...]:
        return self.base_dist.event_shape

    @property
    def _expanded_sizes(self) -> OrderedDict:
        return self._broadcast_shape(self.base_dist.batch_shape, self.batch_shape)[1]

    @property
    def _interstitial_sizes(self) -> OrderedDict:
        return self._broadcast_shape(self.base_dist.batch_shape, self.batch_shape)[2]

    @staticmethod
    def _broadcast_shape(
        existing_shape: tuple[int, ...], new_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], OrderedDict, OrderedDict]:
        if len(new_shape) < len(existing_shape):
            raise ValueError(
                "Cannot broadcast distribution of shape {} to shape {}".format(
                    existing_shape, new_shape
                )
            )
        reversed_shape = list(reversed(existing_shape))
        expanded_sizes, interstitial_sizes = [], []
        for i, size in enumerate(reversed(new_shape)):
            if i >= len(reversed_shape):
                reversed_shape.append(size)
                expanded_sizes.append((-i - 1, size))
            elif reversed_shape[i] == 1:
                if size != 1:
                    reversed_shape[i] = size
                    interstitial_sizes.append((-i - 1, size))
            elif reversed_shape[i] != size:
                raise ValueError(
                    "Cannot broadcast distribution of shape {} to shape {}".format(
                        existing_shape, new_shape
                    )
                )
        return (
            tuple(reversed(reversed_shape)),
            OrderedDict(reversed(expanded_sizes)),
            OrderedDict(interstitial_sizes),
        )

    @property
    def has_rsample(self) -> bool:
        return self.base_dist.has_rsample

    def _sample(
        self,
        sample_fn: Callable[..., tuple[ArrayLike, list[ArrayLike]]],
        key: Optional[jax.Array],
        sample_shape: tuple[int, ...] = (),
    ) -> tuple[ArrayLike, list[ArrayLike]]:
        current_batch_shape = self.batch_shape
        _, expanded, interstitial = self._broadcast_shape(
            self.base_dist.batch_shape, current_batch_shape
        )
        interstitial_sizes = tuple(interstitial.values())
        expanded_sizes = tuple(expanded.values())
        batch_shape = expanded_sizes + interstitial_sizes
        # shape = sample_shape + expanded_sizes + interstitial_sizes + base_dist.shape()
        samples, intermediates = sample_fn(key, sample_shape + batch_shape)
        if not interstitial_sizes:
            return samples, intermediates

        interstitial_dims = tuple(interstitial.keys())
        # Infer the sampling layout from the requested sample and batch axes.
        # IntervalCensoredDistribution, for example, accepts pairs in log_prob
        # but samples scalar latent values; its declared event rank differs.
        batch_ndims = (
            len(sample_shape)
            + len(expanded_sizes)
            + len(interstitial_sizes)
            + len(self.base_dist.batch_shape)
        )
        interstitial_dims = tuple(batch_ndims + i for i in interstitial_dims)
        interstitial_idx = len(sample_shape) + len(expanded_sizes)
        interstitial_sample_dims = range(
            interstitial_idx, interstitial_idx + len(interstitial_dims)
        )
        permutation = list(range(batch_ndims))
        for dim1, dim2 in zip(interstitial_dims, interstitial_sample_dims):
            permutation[dim1], permutation[dim2] = permutation[dim2], permutation[dim1]

        def reshape_sample(x: ArrayLike) -> ArrayLike:
            """
            Reshapes samples and intermediates to ensure that the output
            shape is correct: This implicitly replaces the interstitial dims
            of size 1 in the original batch_shape of base_dist with those
            in the expanded dims.
            """
            x = jnp.transpose(x, permutation + list(range(batch_ndims, jnp.ndim(x))))
            event_shape = jnp.shape(x)[batch_ndims:]
            return x.reshape(sample_shape + current_batch_shape + event_shape)

        intermediates = jax.tree.map(reshape_sample, intermediates)
        samples = reshape_sample(samples)
        return samples, intermediates

    def rsample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self._sample(
            lambda *args, **kwargs: (self.base_dist.rsample(*args, **kwargs), []),
            key,
            sample_shape,
        )[0]

    @property
    def support(self) -> constraints.Constraint:
        assert self.base_dist.support is not None
        return self.base_dist.support

    def sample_with_intermediates(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> tuple[ArrayLike, list[ArrayLike]]:
        return self._sample(self.base_dist.sample_with_intermediates, key, sample_shape)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self.sample_with_intermediates(key, sample_shape)[0]

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        shape = lax.broadcast_shapes(
            self.batch_shape,
            jnp.shape(value)[: max(jnp.ndim(value) - self.event_dim, 0)],
        )
        if intermediates is None:
            log_prob = self.base_dist.log_prob(value)
        else:
            log_prob = self.base_dist.log_prob(value, intermediates)
        return jnp.broadcast_to(log_prob, shape)

    def enumerate_support(self, expand: bool = True) -> Array:
        samples = jnp.asarray(self.base_dist.enumerate_support(expand=False))
        enum_shape = samples.shape[:1]
        samples = samples.reshape(enum_shape + (1,) * len(self.batch_shape))
        if expand:
            samples = jnp.broadcast_to(
                samples, enum_shape + self.batch_shape + self.event_shape
            )
        return samples

    @property
    def mean(self) -> Array:
        return jnp.broadcast_to(
            self.base_dist.mean, self.batch_shape + self.event_shape
        )

    @property
    def variance(self) -> Array:
        return jnp.broadcast_to(
            self.base_dist.variance, self.batch_shape + self.event_shape
        )

    def entropy(self) -> Array:
        return jnp.broadcast_to(self.base_dist.entropy(), self.batch_shape)


class ImproperUniform(Distribution):
    r"""
    A helper distribution with zero :meth:`log_prob` over the `support` domain.

    The density is flat on the support :math:`\mathcal{S}`,

    .. math::
        p(x) \propto 1, \qquad \log p(x) = 0 \quad \text{for } x \in \mathcal{S},

    and is *improper*: it does not integrate to one, so it only contributes a
    constant to the joint log density of a model. This makes it useful as a flat
    prior whose posterior is determined by the likelihood and by the support
    constraint alone. When ``validate_args`` is enabled, values outside the
    support get :math:`\log p(x) = -\infty` (the check is reduced over the event
    dimensions, so a single invalid event entry rejects the whole event).

    .. note:: `sample` method is not implemented for this distribution. In autoguide and mcmc,
        initial parameters for improper sites are derived from `init_to_uniform` or `init_to_value`
        strategies.

    **Usage:**

    .. doctest::

       >>> from numpyro import sample
       >>> from numpyro.distributions import ImproperUniform, Normal, constraints
       >>>
       >>> def model():
       ...     # ordered vector with length 10
       ...     x = sample('x', ImproperUniform(constraints.ordered_vector, (), event_shape=(10,)))
       ...
       ...     # real matrix with shape (3, 4)
       ...     y = sample('y', ImproperUniform(constraints.real, (), event_shape=(3, 4)))
       ...
       ...     # a shape-(6, 8) batch of length-5 vectors greater than 3
       ...     z = sample('z', ImproperUniform(constraints.greater_than(3), (6, 8), event_shape=(5,)))

    If you want to set improper prior over all values greater than `a`, where `a` is
    another random variable, you might use

       >>> def model():
       ...     a = sample('a', Normal(0, 1))
       ...     x = sample('x', ImproperUniform(constraints.greater_than(a), (), event_shape=()))

    or if you want to reparameterize it

       >>> from numpyro.distributions import TransformedDistribution, transforms
       >>> from numpyro.handlers import reparam
       >>> from numpyro.infer.reparam import TransformReparam
       >>>
       >>> def model():
       ...     a = sample('a', Normal(0, 1))
       ...     with reparam(config={'x': TransformReparam()}):
       ...         x = sample('x',
       ...                    TransformedDistribution(ImproperUniform(constraints.positive, (), ()),
       ...                                            transforms.AffineTransform(a, 1)))

    :param ~numpyro.distributions.constraints.Constraint support: the support of this distribution.
    :param tuple batch_shape: batch shape of this distribution. It is usually safe to
        set `batch_shape=()`.
    :param tuple event_shape: event shape of this distribution.
    """

    arg_constraints = {}
    support: constraints.Constraint = constraints.dependent
    pytree_data_fields = ("support",)

    def __init__(
        self,
        support: constraints.Constraint,
        batch_shape: tuple[int, ...],
        event_shape: tuple[int, ...],
        *,
        validate_args: Optional[bool] = None,
    ):
        self.support: constraints.Constraint = constraints.independent(
            support, len(event_shape) - support.event_dim
        )
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

    @validate_sample
    def log_prob(self, value: ArrayLike) -> ArrayLike:
        batch_shape = jnp.shape(value)[: jnp.ndim(value) - len(self.event_shape)]
        batch_shape = lax.broadcast_shapes(batch_shape, self.batch_shape)
        return jnp.zeros(batch_shape)

    def _validate_sample(self, value: ArrayLike) -> ArrayLike:
        mask = super(ImproperUniform, self)._validate_sample(value)
        batch_dim = jnp.ndim(value) - len(self.event_shape)
        if batch_dim < jnp.ndim(mask):
            mask = jnp.all(jnp.reshape(mask, jnp.shape(mask)[:batch_dim] + (-1,)), -1)
        return mask


class Independent(Distribution):
    r"""
    Reinterprets batch dimensions of a distribution as event dims by shifting
    the batch-event dim boundary further to the left.

    If the base distribution has density :math:`p_{\text{base}}` with batch shape
    :math:`(b_1, \ldots, b_n)` and :math:`k` is ``reinterpreted_batch_ndims``, the
    resulting distribution has batch shape :math:`(b_1, \ldots, b_{n-k})`, event
    shape :math:`(b_{n-k+1}, \ldots, b_n)` followed by the base event shape, and
    density

    .. math::
        \log p(x) = \sum_{i_1=1}^{b_{n-k+1}} \cdots \sum_{i_k=1}^{b_n}
        \log p_{\text{base}}\big(x_{i_1, \ldots, i_k}\big),

    i.e. the reinterpreted components are treated as independent and their log
    densities are summed. The entropy sums the same way, while ``mean`` and
    ``variance`` are unchanged elementwise. The support becomes
    ``constraints.independent(base_dist.support, k)``.

    From a practical standpoint, this is useful when changing the result of
    :meth:`log_prob`. For example, a univariate Normal distribution can be
    interpreted as a multivariate Normal with diagonal covariance:

    .. doctest::

        >>> import numpyro.distributions as dist
        >>> normal = dist.Normal(jnp.zeros(3), jnp.ones(3))
        >>> [normal.batch_shape, normal.event_shape]
        [(3,), ()]
        >>> diag_normal = dist.Independent(normal, 1)
        >>> [diag_normal.batch_shape, diag_normal.event_shape]
        [(), (3,)]

    :param numpyro.distribution.Distribution base_dist: a distribution instance.
    :param int reinterpreted_batch_ndims: the number of batch dims to reinterpret as event dims.
    """

    arg_constraints = {}
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    pytree_data_fields = ("base_dist",)
    pytree_aux_fields = ("reinterpreted_batch_ndims", "has_enumerate_support")
    base_dist: Distribution

    def __init__(
        self,
        base_dist: Distribution,
        reinterpreted_batch_ndims: int,
        *,
        validate_args: Optional[bool] = None,
    ):
        if reinterpreted_batch_ndims > len(base_dist.batch_shape):
            raise ValueError(
                "Expected reinterpreted_batch_ndims <= len(base_distribution.batch_shape), "
                "actual {} vs {}".format(
                    reinterpreted_batch_ndims, len(base_dist.batch_shape)
                )
            )
        shape = base_dist.batch_shape + base_dist.event_shape
        event_dim = reinterpreted_batch_ndims + len(base_dist.event_shape)
        batch_shape = shape[: len(shape) - event_dim]
        event_shape = shape[len(shape) - event_dim :]
        self.base_dist = base_dist
        self.reinterpreted_batch_ndims = reinterpreted_batch_ndims
        self.reparametrized_params = base_dist.reparametrized_params
        self.has_enumerate_support = bool(base_dist.has_enumerate_support)
        super(Independent, self).__init__(
            batch_shape, event_shape, validate_args=validate_args
        )

    def _infer_batch_shape(self) -> tuple[int, ...]:
        shape = self.base_dist.batch_shape
        cut = len(shape) - self.reinterpreted_batch_ndims
        return shape[:cut]

    def _infer_event_shape(self) -> tuple[int, ...]:
        shape = self.base_dist.batch_shape
        cut = len(shape) - self.reinterpreted_batch_ndims
        return shape[cut:] + self.base_dist.event_shape

    @property
    def support(self) -> constraints.Constraint:
        assert self.base_dist.support is not None
        return constraints.independent(
            self.base_dist.support, self.reinterpreted_batch_ndims
        )

    @property
    def mean(self) -> Array:
        return self.base_dist.mean

    @property
    def variance(self) -> Array:
        return self.base_dist.variance

    @property
    def has_rsample(self) -> bool:
        return self.base_dist.has_rsample

    def rsample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self.base_dist.rsample(key, sample_shape=sample_shape)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self.base_dist.sample(key, sample_shape)

    def sample_with_intermediates(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> tuple[ArrayLike, list[Any]]:
        # Reinterpreting batch dims as event dims does not reshape the sample, so
        # the base distribution's intermediates carry over unchanged. Forwarding
        # them lets ``log_prob`` reuse cached intermediates (e.g. the pre-transform
        # value of a ``TransformedDistribution``) instead of recomputing them.
        return self.base_dist.sample_with_intermediates(key, sample_shape)

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        if intermediates is None:
            log_prob = self.base_dist.log_prob(value)
        else:
            log_prob = self.base_dist.log_prob(value, intermediates)
        return sum_rightmost(log_prob, self.reinterpreted_batch_ndims)

    def expand(self, batch_shape: Sequence[int]) -> Distribution:
        batch_shape = tuple(batch_shape)
        base_batch_shape = (
            batch_shape + self.event_shape[: self.reinterpreted_batch_ndims]
        )
        return self.base_dist.expand(base_batch_shape).to_event(
            self.reinterpreted_batch_ndims
        )

    def entropy(self) -> Array:
        axes = range(-self.reinterpreted_batch_ndims, 0)
        return jnp.asarray(self.base_dist.entropy()).sum(axes)


class MaskedDistribution(Distribution):
    r"""
    Masks a distribution by a boolean array that is broadcastable to the
    distribution's :attr:`Distribution.batch_shape`.
    In the special case ``mask is False``, computation of :meth:`log_prob` , is skipped,
    and constant zero values are returned instead.

    With a boolean mask :math:`m` broadcastable to the batch shape,

    .. math::
        \log p(x)_b = \begin{cases}
            \log p_{\text{base}}(x_b) & m_b = \text{True} \\
            0 & m_b = \text{False},
        \end{cases}

    i.e. masked-out batch entries contribute a likelihood factor of :math:`1`.
    This is the standard device for missing or padded observations: the joint
    density of the kept entries is unchanged while the rest are marginalized
    out of the likelihood.

    :param mask: A boolean or boolean-valued array.
    :type mask: jnp.ndarray or bool

    .. note::
        When ``mask is False``, ``log_prob`` returns zeros of the broadcast
        batch shape without evaluating the base distribution; when
        ``mask is True`` it returns the base ``log_prob`` unchanged. Otherwise
        masked-out values are first replaced by ``support.feasible_like(value)``
        so the base density never sees out-of-support entries (avoiding ``nan``
        gradients; falls back to the raw value when ``feasible_like`` is
        unavailable), and the result is ``where(mask, base_log_prob, 0)``. The
        ``intermediates`` argument is accepted but not forwarded to the base.
        ``sample``, ``mean``, ``variance``, ``support`` and
        ``enumerate_support`` are those of the base distribution; the mask does
        not affect them. A non-scalar mask broadcasts the base distribution to
        ``broadcast(mask.shape, base.batch_shape)``. Usually constructed via
        :meth:`Distribution.mask`.
    """

    arg_constraints = {}
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    pytree_data_fields = ("base_dist", "_mask")
    pytree_aux_fields = ("_mask", "has_enumerate_support")
    base_dist: Distribution

    def __init__(self, base_dist: Distribution, mask: Union[bool, Array]):
        self._mask: Union[bool, Array]
        if isinstance(mask, bool):
            self._mask = mask
        else:
            batch_shape = lax.broadcast_shapes(
                jnp.shape(mask), tuple(base_dist.batch_shape)
            )
            if mask.shape != batch_shape:
                mask = jnp.reshape(
                    mask, (1,) * (len(batch_shape) - mask.ndim) + mask.shape
                )
            if base_dist.batch_shape != batch_shape:
                base_dist = base_dist.expand(batch_shape)
            self._mask = mask.astype("bool")
        self.base_dist = base_dist
        self.has_enumerate_support = bool(base_dist.has_enumerate_support)
        super().__init__(base_dist.batch_shape, base_dist.event_shape)

    def _infer_batch_shape(self) -> tuple[int, ...]:
        shape = self.base_dist.batch_shape
        return (
            shape
            if isinstance(self._mask, bool)
            else lax.broadcast_shapes(shape, self._mask.shape)
        )

    def _infer_event_shape(self) -> tuple[int, ...]:
        return self.base_dist.event_shape

    @property
    def has_rsample(self) -> bool:
        return self.base_dist.has_rsample

    def rsample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self.base_dist.rsample(key, sample_shape=sample_shape)

    @property
    def support(self) -> constraints.Constraint:
        assert self.base_dist.support is not None
        return self.base_dist.support

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return self.base_dist.sample(key, sample_shape)

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        if self._mask is False:
            shape = lax.broadcast_shapes(
                tuple(self.base_dist.batch_shape),
                jnp.shape(value)[: max(jnp.ndim(value) - len(self.event_shape), 0)],
            )
            return jnp.zeros(shape)
        if self._mask is True:
            return self.base_dist.log_prob(value)
        try:
            assert self.base_dist.support is not None
            default_value = self.base_dist.support.feasible_like(
                jnp.broadcast_to(
                    value, lax.broadcast_shapes(jnp.shape(value), self.shape())
                )
            )
        except NotImplementedError:
            pass
        else:
            mask = jnp.reshape(
                self._mask, jnp.shape(self._mask) + (1,) * self.event_dim
            )
            value = jnp.where(mask, value, default_value)
        return jnp.where(self._mask, self.base_dist.log_prob(value), 0.0)

    def enumerate_support(self, expand: bool = True) -> Array:
        return self.base_dist.enumerate_support(expand=expand)

    @property
    def mean(self) -> Array:
        return self.base_dist.mean

    @property
    def variance(self) -> Array:
        return self.base_dist.variance

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        data, aux = super().tree_flatten()
        _mask_data_idx = type(self).gather_pytree_data_fields().index("_mask")
        _mask_aux_idx = type(self).gather_pytree_aux_fields().index("_mask")

        if isinstance(self._mask, bool):
            data_list = list(data)
            data_list[_mask_data_idx] = None
            data = tuple(data_list)
        else:
            aux_list = list(aux)
            aux_list[_mask_aux_idx] = None
            aux = tuple(aux_list)
        return data, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[Any, ...], params: tuple[Any, ...]
    ) -> MaskedDistribution:
        d = super().tree_unflatten(aux_data, params)
        _mask_data_idx = cls.gather_pytree_data_fields().index("_mask")
        _mask_aux_idx = cls.gather_pytree_aux_fields().index("_mask")
        if aux_data[_mask_aux_idx] is None:
            setattr(d, "_mask", params[_mask_data_idx])
        else:
            setattr(d, "_mask", aux_data[_mask_aux_idx])
        return cast(MaskedDistribution, d)


class TransformedDistribution(Distribution):
    r"""
    Returns a distribution instance obtained as a result of applying
    a sequence of transforms to a base distribution. For an example,
    see :class:`~numpyro.distributions.LogNormal` and
    :class:`~numpyro.distributions.HalfNormal`.

    If :math:`X \sim p_X` and :math:`Y = g_m \circ \cdots \circ g_1(X)` for
    bijective transforms :math:`g_1, \ldots, g_m`, the change-of-variables formula
    gives

    .. math::
        \log p_Y(y) = \log p_X(x_0)
        - \sum_{i=1}^{m} \log\left|\det J_{g_i}(x_{i-1})\right|,
        \qquad x_m = y, \quad x_{i-1} = g_i^{-1}(x_i),

    where :math:`J_{g_i}` is the Jacobian of :math:`g_i`. For univariate
    transforms the cdf is :math:`F_Y(y) = F_X(g^{-1}(y))` when the composition
    :math:`g` is increasing and :math:`1 - F_X(g^{-1}(y))` when it is decreasing,
    with the direction given by the product of the transforms' ``sign``
    attributes; ``icdf`` applies the same rule.

    .. note::
        ``sample`` applies the transforms in list order; ``log_prob`` inverts them
        in reverse order and subtracts each ``log_abs_det_jacobian``, summed over the
        event dimensions that the transform treats as batch dimensions.
        :meth:`sample_with_intermediates` records the input of every transform so
        that ``log_prob(value, intermediates)`` can skip the inverses. Nesting a
        ``TransformedDistribution`` flattens its transforms into the list; the base
        distribution is expanded and its batch dimensions reinterpreted as event
        dimensions as needed to match the domain of the composed transform. The
        ``support`` is the codomain of the last transform, lifted with
        ``constraints.independent`` over any extra event dimensions; ``mean`` and
        ``variance`` are not implemented.

    :param base_distribution: the base distribution over which to apply transforms.
    :param transforms: a single transform or a list of transforms.
    :param validate_args: Whether to enable validation of distribution
        parameters and arguments to `.log_prob` method. If enabled, a
        `ValueError` is also raised when the support of the base distribution
        is known to extend beyond the domain of the first transform. Only the
        bounds are compared, so end points are not checked.
    """

    arg_constraints = {}
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    pytree_data_fields = ("base_dist", "transforms")
    pytree_aux_fields = ("_transform_event_ndims",)
    base_dist: Distribution

    def __init__(
        self,
        base_distribution: Distribution,
        transforms: Union[Transform, list[Transform]],
        *,
        validate_args: Optional[bool] = None,
    ):
        transform_list: list[Transform]
        if isinstance(transforms, Transform):
            transform_list = [transforms]
        elif isinstance(transforms, list):
            if not all(isinstance(t, Transform) for t in transforms):
                raise ValueError(
                    "transforms must be a Transform or a list of Transforms"
                )
            transform_list = transforms
        else:
            raise ValueError(
                "transforms must be a Transform or list, but was {}".format(transforms)
            )
        base_dist: Distribution
        if isinstance(base_distribution, TransformedDistribution):
            base_dist = base_distribution.base_dist
            self.transforms: list[Transform] = (
                base_distribution.transforms + transform_list
            )
        else:
            base_dist = base_distribution
            self.transforms = transform_list
        base_shape = base_dist.shape()
        base_event_dim = base_dist.event_dim
        transform = ComposeTransform(self.transforms)
        domain_event_dim = transform.domain.event_dim
        if len(base_shape) < domain_event_dim:
            raise ValueError(
                "Base distribution needs to have shape with size at least {}, but got {}.".format(
                    domain_event_dim, base_shape
                )
            )
        shape = base_shape
        aligned_transforms = []
        for part in self.transforms:
            part = part._with_shape(shape)
            aligned_transforms.append(part)
            shape = part.forward_shape(shape)
        self.transforms = aligned_transforms
        transform = ComposeTransform(self.transforms)
        expanded_base_shape = transform.inverse_shape(shape)
        if base_shape != expanded_base_shape:
            base_batch_shape = expanded_base_shape[
                : len(expanded_base_shape) - base_event_dim
            ]
            base_dist = base_dist.expand(base_batch_shape)
        reinterpreted_batch_ndims = domain_event_dim - base_event_dim
        if reinterpreted_batch_ndims > 0:
            base_dist = base_dist.to_event(reinterpreted_batch_ndims)
        self.base_dist = base_dist
        if base_shape != expanded_base_shape:
            current_shape = base_dist.shape()
            aligned_transforms = []
            for part in self.transforms:
                part = part._with_shape(current_shape)
                aligned_transforms.append(part)
                current_shape = part.forward_shape(current_shape)
            self.transforms = aligned_transforms
        self._transform_event_ndims = (domain_event_dim, transform.codomain.event_dim)

        # Compute shapes.
        event_dim = transform.codomain.event_dim + max(
            base_event_dim - domain_event_dim, 0
        )
        assert len(shape) >= event_dim
        cut = len(shape) - event_dim
        batch_shape = shape[:cut]
        event_shape = shape[cut:]
        super(TransformedDistribution, self).__init__(
            batch_shape, event_shape, validate_args=validate_args
        )

    def _infer_shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        base_event_shape = self.base_dist.event_shape
        shape = self.base_dist.batch_shape + base_event_shape
        for transform in self.transforms:
            shape = transform.forward_shape(shape)
        domain_ndims, codomain_ndims = self._transform_event_ndims
        event_ndims = codomain_ndims + max(len(base_event_shape) - domain_ndims, 0)
        cut = len(shape) - event_ndims
        return shape[:cut], shape[cut:]

    def _infer_batch_shape(self) -> tuple[int, ...]:
        return self._infer_shapes()[0]

    def _infer_event_shape(self) -> tuple[int, ...]:
        domain_ndims, codomain_ndims = self._transform_event_ndims
        if codomain_ndims == 0 and self.base_dist.event_dim == domain_ndims:
            return ()
        return self._infer_shapes()[1]

    def validate_args(self, strict: bool = True) -> None:
        super().validate_args(strict=strict)
        domain = ComposeTransform(self.transforms).domain
        support = self.base_dist.support
        with jax.ensure_compile_time_eval():
            if (
                support is not None
                and support._bounds_within(domain, strict=strict) is False
            ):
                raise ValueError(
                    f"The support {support} of the base distribution is not "
                    f"contained in the domain {domain} of the first transform."
                )

    @property
    def has_rsample(self) -> bool:
        return self.base_dist.has_rsample

    def rsample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        x = self.base_dist.rsample(key, sample_shape=sample_shape)
        for transform in self.transforms:
            x = transform(x)
        return x

    @property
    def support(self) -> constraints.Constraint:
        codomain = self.transforms[-1].codomain
        codomain_event_dim = codomain.event_dim
        assert self.event_dim >= codomain_event_dim
        if self.event_dim == codomain_event_dim:
            return codomain
        else:
            return constraints.independent(
                codomain, self.event_dim - codomain_event_dim
            )

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        x = self.base_dist.sample(key, sample_shape)
        for transform in self.transforms:
            x = transform(x)
        return x

    def sample_with_intermediates(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> tuple[ArrayLike, list[Any]]:
        x = self.base_dist.sample(key, sample_shape)
        intermediates: list[Any] = []
        for transform in self.transforms:
            x_tmp = x
            x, t_inter = transform.call_with_intermediates(x)
            intermediates.append([x_tmp, t_inter])
        return x, intermediates

    @validate_sample
    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        if intermediates is not None:
            if len(intermediates) != len(self.transforms):
                raise ValueError(
                    "Intermediates array has length = {}. Expected = {}.".format(
                        len(intermediates), len(self.transforms)
                    )
                )
        event_dim = len(self.event_shape)
        log_prob = 0.0
        y = value
        for i, transform in enumerate(reversed(self.transforms)):
            x = transform.inv(y) if intermediates is None else intermediates[-i - 1][0]
            t_inter = None if intermediates is None else intermediates[-i - 1][1]
            t_log_det = transform.log_abs_det_jacobian(x, y, t_inter)
            batch_ndim = event_dim - transform.codomain.event_dim
            log_prob = log_prob - sum_rightmost(t_log_det, batch_ndim)
            event_dim = transform.domain.event_dim + batch_ndim
            y = x

        log_prob = log_prob + sum_rightmost(
            self.base_dist.log_prob(y), event_dim - len(self.base_dist.event_shape)
        )
        return log_prob

    @property
    def mean(self) -> Array:
        raise NotImplementedError

    @property
    def variance(self) -> Array:
        raise NotImplementedError

    def cdf(self, value: ArrayLike) -> Array:
        sign: Any = 1
        for transform in reversed(self.transforms):
            sign = sign * transform.sign
            value = transform.inv(value)
        q = self.base_dist.cdf(value)
        return jnp.where(sign < 0, 1 - q, q)

    def icdf(self, q: ArrayLike) -> Array:
        sign: Any = 1
        for transform in self.transforms:
            sign = sign * transform.sign
        q = jnp.where(sign < 0, 1 - q, q)
        value = self.base_dist.icdf(q)
        for transform in self.transforms:
            value = transform(value)
        return jnp.asarray(value)


class FoldedDistribution(TransformedDistribution):
    r"""
    Equivalent to ``TransformedDistribution(base_dist, AbsTransform())``,
    but additionally supports :meth:`log_prob` .

    If :math:`X` has density :math:`p_X`, then :math:`Y = |X|` has density

    .. math::
      p_Y(y) = p_X(y) + p_X(-y), \qquad y \ge 0,

    so :meth:`log_prob` computes
    :math:`\log p_Y(y) = \operatorname{logsumexp}\{\log p_X(y), \log p_X(-y)\}`.

    :param Distribution base_dist: A univariate continuous distribution to reflect.
    """

    support = constraints.positive
    _pytree_derived_shapes = ("batch_shape", "event_shape")

    def __init__(
        self, base_dist: Distribution, *, validate_args: Optional[bool] = None
    ):
        if base_dist.event_shape:
            raise ValueError("Only univariate distributions can be folded.")
        super().__init__(base_dist, AbsTransform(), validate_args=validate_args)

    @validate_sample
    def log_prob(self, value: ArrayLike) -> ArrayLike:
        dim = max(len(self.batch_shape), jnp.ndim(value))
        plus_minus = jnp.array([1.0, -1.0]).reshape((2,) + (1,) * dim)
        return logsumexp(self.base_dist.log_prob(plus_minus * value), axis=0)


class Delta(Distribution):
    r"""
    Degenerate distribution that places all of its mass on a single point
    ``v``, optionally reweighted by an additive ``log_density`` term.

    Writing :math:`v` for the support point and :math:`c` for the
    ``log_density`` offset, the log density is

    .. math::
      \log p(x) = \log c + \begin{cases}
        0 & \text{if } x = v, \\
        -\infty & \text{otherwise,}
      \end{cases}

    so with the default ``log_density = 0`` the distribution reduces to the
    Dirac delta :math:`\delta(x - v)`. The ``log_density`` term does not move
    the support; it only shifts the log density by a constant, which is useful
    for representing deterministic values while tracking an accompanying
    log-weight (for example a change-of-variables Jacobian). When
    ``event_dim > 0`` the trailing dimensions of ``v`` are treated as event
    dimensions and the per-element indicators are summed over them.

    :param numpy.ndarray v: The support point on which all mass is placed.
    :param numpy.ndarray log_density: An additive offset applied to the log
        density, broadcast to the batch shape.
    :param int event_dim: The number of trailing dimensions of ``v`` to treat
        as event dimensions.
    """

    arg_constraints = {
        "v": constraints.dependent(is_discrete=False),
        "log_density": constraints.real,
    }
    reparametrized_params = ["v", "log_density"]
    _pytree_derived_shapes = ("batch_shape", "event_shape")
    pytree_aux_fields = ("_event_ndims",)

    def __init__(
        self,
        v: ArrayLike = 0.0,
        log_density: ArrayLike = 0.0,
        event_dim: int = 0,
        *,
        validate_args: Optional[bool] = None,
    ):
        if isinstance(v, (list, tuple)):
            v = np.asarray(v)
        if isinstance(log_density, (list, tuple)):
            log_density = np.asarray(log_density)
        if event_dim > jnp.ndim(v):
            raise ValueError(
                "Expected event_dim <= v.dim(), actual {} vs {}".format(
                    event_dim, jnp.ndim(v)
                )
            )
        batch_dim = jnp.ndim(v) - event_dim
        batch_shape = lax.broadcast_shapes(
            jnp.shape(v)[:batch_dim], jnp.shape(log_density)
        )
        event_shape = jnp.shape(v)[batch_dim:]
        self.v = promote_shapes(v, shape=batch_shape + event_shape)[0]
        self._event_ndims = event_dim
        # NB: following Pyro implementation, log_density should be broadcasted to batch_shape
        self.log_density = promote_shapes(log_density, shape=batch_shape)[0]
        super(Delta, self).__init__(
            batch_shape, event_shape, validate_args=validate_args
        )

    def _infer_batch_shape(self) -> tuple[int, ...]:
        shape = _shape(self.v)
        return lax.broadcast_shapes(
            shape[: len(shape) - self._event_ndims], _shape(self.log_density)
        )

    def _infer_event_shape(self) -> tuple[int, ...]:
        shape = _shape(self.v)
        return shape[len(shape) - self._event_ndims :]

    @constraints.dependent_property
    def support(self) -> constraints.Constraint:
        r"""Support of the distribution.

        The support is the real line (extended to ``event_dim`` event
        dimensions), even though all probability mass is concentrated at
        ``v``.
        """
        return constraints.independent(constraints.real, self.event_dim)

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        r"""Draw samples from the distribution.

        Sampling is deterministic: every draw equals the support point
        :math:`v`, broadcast to ``sample_shape + batch_shape + event_shape``.
        The PRNG ``key`` is therefore unused.

        :param key: A JAX PRNG key (unused).
        :param sample_shape: Sample dimensions to prepend to the batch shape.
        :return: Samples that are all equal to ``v``.
        :rtype: ArrayLike
        """
        shape = sample_shape + self.batch_shape + self.event_shape
        if not sample_shape and _shape(self.v) == shape:
            return self.v
        return jnp.broadcast_to(self.v, shape)

    @validate_sample
    def log_prob(self, value: ArrayLike) -> ArrayLike:
        r"""Calculate the log density.

        .. math::
            \log p(x) = \log c + \sum_{\text{event}} \begin{cases}
              0 & \text{if } x = v, \\
              -\infty & \text{otherwise,}
            \end{cases}

        where :math:`c` is ``log_density``. Elementwise indicators are summed
        over the event dimensions before the ``log_density`` offset is added,
        so any coordinate differing from ``v`` yields :math:`-\infty`.

        :param value: Values at which to evaluate the log density.
        :return: Log density.
        :rtype: ArrayLike
        """
        log_prob = jnp.where(value == self.v, 0, -jnp.inf)
        log_prob = sum_rightmost(log_prob, len(self.event_shape))
        return log_prob + self.log_density

    @property
    def mean(self) -> Array:
        r"""Mean of the distribution.

        .. math:: E[X] = v
        """
        return jnp.broadcast_to(self.v, self.shape())

    @property
    def variance(self) -> Array:
        r"""Variance of the distribution.

        Because all mass sits on the single point ``v``, the variance is zero.

        .. math:: \operatorname{Var}(X) = 0
        """
        return jnp.zeros(self.batch_shape + self.event_shape)

    def entropy(self) -> Array:
        r"""Entropy of the distribution.

        .. math:: H(X) = -\log c

        where :math:`c` is ``log_density``; with the default
        ``log_density = 0`` the point mass has zero entropy.
        """
        return -jnp.broadcast_to(self.log_density, self.batch_shape)


class Unit(Distribution):
    r"""
    Trivial nonnormalized distribution representing the unit type.

    The unit type has a single value with no data, i.e. ``value.size == 0``.
    Writing :math:`c` for ``log_factor``, the unnormalized log density at that
    value is

    .. math::
        \log p(\varnothing) = c,

    so the distribution contributes the constant :math:`c` to the joint log
    density. The batch shape is ``jnp.shape(log_factor)`` and the event shape is
    ``(0,)``; :meth:`sample` returns an empty array of that shape, and
    :meth:`log_prob` ignores the contents of ``value`` and broadcasts
    ``log_factor`` against its batch dimensions.

    This is used for :func:`numpyro.factor` statements.

    :param numpy.ndarray log_factor: A possibly batched log probability factor.
    """

    arg_constraints = {"log_factor": constraints.real}
    support = constraints.real
    _pytree_derived_shapes = ("batch_shape",)
    _shape_params = (("log_factor", 0),)

    def __init__(self, log_factor: ArrayLike, *, validate_args: bool = False):
        batch_shape = jnp.shape(log_factor)
        event_shape = (0,)  # This satisfies .size == 0.
        self.log_factor = log_factor
        super(Unit, self).__init__(
            batch_shape, event_shape, validate_args=validate_args
        )

    def sample(
        self, key: Optional[jax.Array], sample_shape: tuple[int, ...] = ()
    ) -> ArrayLike:
        return jnp.empty(sample_shape + self.batch_shape + self.event_shape)

    def log_prob(
        self, value: ArrayLike, intermediates: Optional[list[Any]] = None
    ) -> ArrayLike:
        shape = lax.broadcast_shapes(self.batch_shape, jnp.shape(value)[:-1])
        return jnp.broadcast_to(self.log_factor, shape)
