# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from collections import namedtuple
from collections.abc import Sequence
from contextlib import contextmanager
from functools import partial
import inspect
import sys
from typing import Callable, NamedTuple, Optional
import warnings

import numpy as np

import jax
from jax import device_get, jacfwd, lax, random, value_and_grad
from jax.flatten_util import ravel_pytree
from jax.lax import broadcast_shapes
import jax.numpy as jnp

import numpyro
from numpyro import distributions as dist
from numpyro._typing import ModelT, SiteValues, TraceT
from numpyro.distributions import constraints
from numpyro.distributions.transforms import biject_to
from numpyro.distributions.util import is_identically_one, sum_rightmost
from numpyro.handlers import condition, replay, seed, substitute, trace
from numpyro.infer.initialization import _value_shape, init_to_uniform, init_to_value
from numpyro.primitives import Messenger
from numpyro.util import (
    _validate_model,
    find_stack_level,
    is_prng_key,
    not_jax_tracer,
    soft_vmap,
    while_loop,
)

if sys.version_info >= (3, 14):
    from annotationlib import Format


__all__ = [
    "find_valid_initial_params",
    "get_potential_fn",
    "log_density",
    "log_likelihood",
    "potential_energy",
    "initialize_model",
    "Predictive",
]

ModelInfo = namedtuple(
    "ModelInfo", ["param_info", "potential_fn", "postprocess_fn", "model_trace"]
)
ParamInfo = namedtuple("ParamInfo", ["z", "potential_energy", "z_grad"])


class _substitute_default_key(Messenger):
    def process_message(self, msg):
        if msg["type"] == "prng_key" and msg["value"] is None:
            msg["value"] = random.key(0)


def compute_log_probs(
    model,
    model_args: tuple,
    model_kwargs: dict,
    params: dict,
    sum_log_prob: bool = True,
) -> tuple[dict[str, jax.Array], TraceT]:
    """
    (EXPERIMENTAL INTERFACE) Computes log of density for each site of the model given
    latent values ``params``.

    :param model: Python callable containing NumPyro primitives.
    :param model_args: args provided to the model.
    :param model_kwargs: kwargs provided to the model.
    :param params: Dictionary of current parameter values keyed by site name.
    :param sum_log_prob: sum log probability over batch dimensions.
    :return: Dictionary mapping site names to log of density and a corresponding model
        trace.
    """
    model = substitute(model, data=params)
    model_trace = trace(model).get_trace(*model_args, **model_kwargs)
    log_joint = {}
    for site in model_trace.values():
        if site["type"] == "sample":
            value = site["value"]
            intermediates = site["intermediates"]
            scale = site["scale"]
            if intermediates:
                log_prob = site["fn"].log_prob(value, intermediates)
            else:
                guide_shape = jnp.shape(value)
                model_shape = tuple(
                    site["fn"].shape()
                )  # TensorShape from tfp needs casting to tuple
                try:
                    broadcast_shapes(guide_shape, model_shape)
                except ValueError:
                    raise ValueError(
                        "Model and guide shapes disagree at site: '{}': {} vs {}".format(
                            site["name"], model_shape, guide_shape
                        )
                    )
                log_prob = site["fn"].log_prob(value)

            if (scale is not None) and (not is_identically_one(scale)):
                log_prob = scale * log_prob

            log_joint[site["name"]] = jnp.sum(log_prob) if sum_log_prob else log_prob
    return log_joint, model_trace


def log_density(model, model_args: tuple, model_kwargs: dict, params: dict):
    """
    (EXPERIMENTAL INTERFACE) Computes log of joint density for the model given latent
    values ``params``.

    :param model: Python callable containing NumPyro primitives.
    :param model_args: args provided to the model.
    :param model_kwargs: kwargs provided to the model.
    :param params: Dictionary of current parameter values keyed by site name.
    :return: Log of joint density and a corresponding model trace.
    """
    log_joint, model_trace = compute_log_probs(model, model_args, model_kwargs, params)
    # We need to start with 0.0 instead of 0 because log_joint may be empty or only
    # contain integers, but log_density must be a floating point value to be
    # differentiable by jax.
    return sum(log_joint.values(), start=0.0), model_trace


class _without_rsample_stop_gradient(numpyro.primitives.Messenger):
    """
    Stop gradient for samples at latent sample sites for which has_rsample=False.
    """

    def postprocess_message(self, msg):
        if (
            msg["type"] == "sample"
            and (not msg["is_observed"])
            and (not msg["fn"].has_rsample)
        ):
            msg["value"] = lax.stop_gradient(msg["value"])
            # TODO: reconsider this logic
            # here we clear all the cached value so that gradients of log_prob(value) w.r.t.
            # all parameters of the transformed distributions match the behavior of
            # TransformedDistribution(d, transform) in Pyro with transform.cache_size == 0
            msg["intermediates"] = None


def get_importance_trace(model, guide, args, kwargs, params):
    """
    (EXPERIMENTAL) Returns traces from the guide and the model that is run against it.
    The returned traces also store the log probability at each site.

    .. note:: Gradients are blocked at latent sites which do not have reparametrized samplers.
    """
    guide = substitute(guide, data=params)
    with _without_rsample_stop_gradient():
        guide_trace = trace(guide).get_trace(*args, **kwargs)
    model = substitute(replay(model, guide_trace), data=params)
    model_trace = trace(model).get_trace(*args, **kwargs)
    for tr in (guide_trace, model_trace):
        for site in tr.values():
            if site["type"] == "sample":
                if "log_prob" not in site:
                    value = site["value"]
                    intermediates = site["intermediates"]
                    scale = site["scale"]
                    if intermediates:
                        log_prob = site["fn"].log_prob(value, intermediates)
                    else:
                        log_prob = site["fn"].log_prob(value)

                    if (scale is not None) and (not is_identically_one(scale)):
                        log_prob = scale * log_prob
                    site["log_prob"] = log_prob
    return model_trace, guide_trace


def transform_fn(transforms, params, invert=False):
    """
    (EXPERIMENTAL INTERFACE) Callable that applies a transformation from the `transforms`
    dict to values in the `params` dict and returns the transformed values keyed on
    the same names.

    :param transforms: Dictionary of transforms keyed by names. Names in
        `transforms` and `params` should align.
    :param params: Dictionary of arrays keyed by names.
    :param invert: Whether to apply the inverse of the transforms.
    :return: `dict` of transformed params.
    """
    if invert:
        transforms = {k: v.inv for k, v in transforms.items()}
    return {k: transforms[k](v) if k in transforms else v for k, v in params.items()}


def constrain_fn(
    model,
    model_args,
    model_kwargs,
    params,
    return_deterministic=False,
    batch_ndims=0,
):
    """
    (EXPERIMENTAL INTERFACE) Gets value at each latent site in `model` given
    unconstrained parameters `params`. Each unconstrained value is pushed through
    the inverse bijection of the corresponding prior's support to recover the
    constrained value. If a prior is a transformed distribution, the corresponding
    base value lies in the support of the base distribution. Otherwise, the base
    value lies in the support of the distribution.

    ``batch_ndims`` declares how many leading sample dimensions each leaf of
    ``params`` carries, so the transforms are ``jax.vmap``-ed the correct number
    of times. The common layouts are: ``batch_ndims=0`` (a single unconstrained
    position, the default), ``batch_ndims=1`` (a single chain of samples), and
    ``batch_ndims=2`` (``num_chains x num_samples``, matching
    :meth:`MCMC.get_samples(group_by_chain=True)
    <numpyro.infer.MCMC.get_samples>`). This is useful to map a batch of
    unconstrained samples produced by an external sampler back to the
    constrained space.

    :param model: a callable containing NumPyro primitives.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param dict params: dictionary of unconstrained values keyed by site
        names. Leading dimensions are batch dimensions (see ``batch_ndims``).
    :param bool return_deterministic: whether to return the value of `deterministic`
        sites from the model. Defaults to `False`.
    :param int batch_ndims: number of leading batch dimensions on each leaf of
        ``params``. Defaults to ``0`` (a single position).
    :return: `dict` of transformed params.
    """
    if batch_ndims < 0:
        raise ValueError(
            f"batch_ndims must be a non-negative integer, got {batch_ndims}."
        )

    def single(position):
        def substitute_fn(site):
            if site["name"] in position:
                if site["type"] == "sample":
                    with helpful_support_errors(site):
                        return biject_to(site["fn"].support)(position[site["name"]])
                elif site["type"] == "param":
                    constraint = site["kwargs"].pop("constraint", constraints.real)
                    with helpful_support_errors(site):
                        return biject_to(constraint)(position[site["name"]])
                else:
                    return position[site["name"]]

        substituted_model = substitute(model, substitute_fn=substitute_fn)
        model_trace = trace(substituted_model).get_trace(*model_args, **model_kwargs)
        return {
            k: v["value"]
            for k, v in model_trace.items()
            if (k in position)
            or (return_deterministic and (v["type"] == "deterministic"))
        }

    fn = single
    for _ in range(batch_ndims):
        fn = jax.vmap(fn)
    return fn(params)


def get_transforms(model, model_args, model_kwargs, params):
    """
    (EXPERIMENTAL INTERFACE) Retrieve (inverse) transforms via biject_to()
    given a NumPyro model. This function supports 'param' sites.
    NB: Parameter values are only used to retrieve the model trace.

    :param model: a callable containing NumPyro primitives.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param dict params: dictionary of values keyed by site names.
    :return: `dict` of transformation keyed by site names.
    """
    substituted_model = substitute(model, data=params)
    transforms, _, _, _ = _get_model_transforms(
        substituted_model, model_args, model_kwargs
    )
    return transforms


def unconstrain_fn(model, model_args, model_kwargs, params):
    """
    (EXPERIMENTAL INTERFACE) Given a NumPyro model and a dict of parameters,
    this function applies the right transformation to convert parameter values
    from constrained space to unconstrained space.

    If an enclosing handler changes the value of a latent site, the changed value is
    transformed. For a site inside `scan`, a single value is repeated for every step,
    and steps missing from a shorter series are sampled from the prior. Sites in a
    scoped `scan` or `cond`, or in an enumerated `scan`, are transformed as given.

    :param model: a callable containing NumPyro primitives.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param dict params: dictionary of constrained values keyed by site
        names.
    :return: `dict` of unconstrained values keyed by site names.
    """

    def substitute_fn(site):
        value = params.get(site["name"])
        # an enumerated `scan` records only part of a series under the site name
        if value is not None and "_scan_id" not in site.get("infer", {}):
            site["_params_name"] = site["name"]
        return value

    transforms, _, _, model_trace = _get_model_transforms(
        substitute(model, substitute_fn=substitute_fn), model_args, model_kwargs
    )
    # a site `params` did not reach (e.g. in a scoped `scan`) holds a prior draw
    values = {
        k: model_trace[k]["value"]
        if k in transforms and model_trace[k].get("_params_name") == k
        else v
        for k, v in params.items()
    }
    return transform_fn(transforms, values, invert=True)


def _unconstrain_reparam(params, site):
    name = site["name"]
    if name in params:
        if site["type"] != "sample":
            return params[name]
        p = params[name]
        support = site["fn"].support
        with helpful_support_errors(site):
            t = biject_to(support)
        # in scan, we might only want to substitute an item at index i, rather than the whole sequence
        i = site["infer"].get("_scan_current_index", None)
        if i is not None:
            event_dim_shift = t.codomain.event_dim - t.domain.event_dim
            expected_unconstrained_dim = len(site["fn"].shape()) - event_dim_shift
            # check if p has additional time dimension
            if jnp.ndim(p) > expected_unconstrained_dim:
                p = p[i]

        if support is constraints.real or (
            isinstance(support, constraints.independent)
            and support.base_constraint is constraints.real
        ):
            return p
        value = t(p)

        log_det = t.log_abs_det_jacobian(p, value)
        log_det = sum_rightmost(
            log_det, jnp.ndim(log_det) - jnp.ndim(value) + len(site["fn"].event_shape)
        )
        numpyro.factor("_{}_log_det".format(name), log_det)
        return value


class _unconstrain_params(substitute):
    """
    The handler :func:`potential_energy` uses to substitute unconstrained `params` through
    :func:`_unconstrain_reparam`. Exposes `.params` so that model wrappers that need the
    current unconstrained values (for example
    :class:`~numpyro.infer.hmc_gibbs.estimate_likelihood`) can find it on the handler stack
    with `isinstance` instead of inspecting `substitute_fn`.
    """

    def __init__(self, fn: ModelT, params: SiteValues) -> None:
        super().__init__(fn, substitute_fn=partial(_unconstrain_reparam, params))
        self.params = params


def potential_energy(model, model_args, model_kwargs, params, enum=False):
    """
    (EXPERIMENTAL INTERFACE) Computes potential energy of a model given unconstrained params.
    Under the hood, we will transform these unconstrained parameters to the values
    belong to the supports of the corresponding priors in `model`.

    :param model: a callable containing NumPyro primitives.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param dict params: unconstrained parameters of `model`.
    :param bool enum: whether to enumerate over discrete latent sites.
    :return: potential energy given unconstrained parameters.
    """
    if enum:
        from numpyro.contrib.funsor import log_density as log_density_
    else:
        log_density_ = log_density

    substituted_model = _unconstrain_params(model, params)
    # no param is needed for log_density computation because we already substitute
    log_joint, model_trace = log_density_(
        substituted_model, model_args, model_kwargs, {}
    )
    return -log_joint


def _init_to_unconstrained_value(site=None, values={}):
    if site is None:
        return partial(_init_to_unconstrained_value, values=values)


def _check_init_shape(init_strategy):
    # check each value before the model uses it
    def substitute_fn(site):
        value = init_strategy(site)
        if value is not None and site["type"] == "sample" and not site["is_observed"]:
            shape = _value_shape(site)
            # more dims on the left are valid, e.g. a series for a `scan` site
            if jnp.shape(value)[max(jnp.ndim(value) - len(shape), 0) :] != shape:
                raise ValueError(
                    f"Init value for site '{site['name']}' has shape "
                    f"{jnp.shape(value)}, but the site has shape {shape}."
                )
        return value

    return substitute_fn


def _normalize_init_strategy(init_strategy):
    """Return a partial of a per-site initialization function.

    Factories following the ``init_to_*(site=None, **kwargs)`` convention are
    called so fast paths can read their keywords; callables requiring a
    positional ``site`` are wrapped as-is. A factory must return a per-site
    function, otherwise ``TypeError`` is raised.
    """
    if isinstance(init_strategy, partial):
        return init_strategy
    try:
        if sys.version_info >= (3, 14):
            signature = inspect.signature(
                init_strategy, annotation_format=Format.FORWARDREF
            )
        else:
            signature = inspect.signature(init_strategy)
    except (TypeError, ValueError):
        return _call_init_strategy_factory(init_strategy)

    def binds(*args):
        try:
            signature.bind(*args)
        except TypeError:
            return False
        return True

    if not binds() and binds(None):
        return partial(init_strategy)
    return _call_init_strategy_factory(init_strategy)


def _call_init_strategy_factory(factory):
    strategy = factory()
    if isinstance(strategy, partial):
        return strategy
    if callable(strategy):
        return partial(strategy)
    raise TypeError(
        "Initialization strategy factory must return a per-site function f(site); "
        f"got {type(strategy).__name__} "
        "(callables that accept no arguments are treated as factories)."
    )


def find_valid_initial_params(
    rng_key,
    model,
    *,
    init_strategy=init_to_uniform,
    enum=False,
    model_args=(),
    model_kwargs=None,
    prototype_params=None,
    forward_mode_differentiation=False,
    validate_grad=True,
):
    """
    (EXPERIMENTAL INTERFACE) Given a model with Pyro primitives, returns an initial
    valid unconstrained value for all the parameters. This function also returns
    the corresponding potential energy, the gradients, and an
    `is_valid` flag to say whether the initial parameters are valid. Parameter values
    are considered valid if the values and the gradients for the log density have
    finite values.

    :param jax.random.key rng_key: random number generator seed to
        sample from the prior. The returned `init_params` will have the
        batch shape ``rng_key.shape[:-1]``.
    :param model: Python callable containing Pyro primitives.
    :param callable init_strategy: an initialization strategy. See :ref:`init_strategy`
        for the callable contract and available functions.
    :param bool enum: whether to enumerate over discrete latent sites.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param dict prototype_params: an optional prototype parameters, which is used
        to define the shape for initial parameters.
    :param bool forward_mode_differentiation: whether to use forward-mode differentiation
        or reverse-mode differentiation. Defaults to False.
    :param bool validate_grad: whether to validate gradient of the initial params.
        Defaults to True.
    :return: tuple of `init_params_info` and `is_valid`, where `init_params_info` is the tuple
        containing the initial params, their potential energy, and their gradients.
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    init_strategy = _normalize_init_strategy(init_strategy)
    # handle those init strategies differently to save computation
    if init_strategy.func is init_to_uniform:
        radius = init_strategy.keywords.get("radius")
        init_values = {}
    elif init_strategy.func is _init_to_unconstrained_value:
        radius = 2
        init_values = init_strategy.keywords.get("values")
    else:
        radius = None

    def cond_fn(state):
        i, _, _, is_valid = state
        return (i < 100) & (~is_valid)

    def body_fn(state):
        i, key, _, _ = state
        key, subkey = random.split(key)

        if radius is None or prototype_params is None:
            # Note: we don't want to apply enum to draw latent samples
            model_ = model
            if enum:
                from numpyro.contrib.funsor import enum as enum_handler

                if isinstance(model, substitute) and isinstance(model.fn, enum_handler):
                    model_ = substitute(model.fn.fn, data=model.data)
                elif isinstance(model, enum_handler):
                    model_ = model.fn

            # Wrap model in a `substitute` handler to initialize from `init_loc_fn`.
            seeded_model = substitute(
                seed(model_, subkey), substitute_fn=_check_init_shape(init_strategy)
            )
            model_trace = trace(seeded_model).get_trace(*model_args, **model_kwargs)
            constrained_values, inv_transforms = {}, {}
            for k, v in model_trace.items():
                if (
                    v["type"] == "sample"
                    and not v["is_observed"]
                    and not v["fn"].support.is_discrete
                ):
                    constrained_values[k] = v["value"]
                    with helpful_support_errors(v):
                        inv_transforms[k] = biject_to(v["fn"].support)
            params = transform_fn(
                inv_transforms,
                {k: v for k, v in constrained_values.items()},
                invert=True,
            )
        else:  # this branch doesn't require tracing the model
            params = {}
            for k, v in prototype_params.items():
                if k in init_values:
                    params[k] = init_values[k]
                else:
                    params[k] = random.uniform(
                        subkey, jnp.shape(v), minval=-radius, maxval=radius
                    )
                    key, subkey = random.split(key)

        potential_fn = partial(
            potential_energy, model, model_args, model_kwargs, enum=enum
        )
        if validate_grad:
            if forward_mode_differentiation:
                pe = potential_fn(params)
                z_grad = jacfwd(potential_fn)(params)
            else:
                pe, z_grad = value_and_grad(potential_fn)(params)
            z_grad_flat = ravel_pytree(z_grad)[0]
            is_valid = jnp.isfinite(pe) & jnp.all(jnp.isfinite(z_grad_flat))
        else:
            pe = potential_fn(params)
            is_valid = jnp.isfinite(pe)
            z_grad = None

        return i + 1, key, (params, pe, z_grad), is_valid

    def _find_valid_params(rng_key, exit_early=False):
        prototype_grads = prototype_params if validate_grad else None
        init_state = (0, rng_key, (prototype_params, 0.0, prototype_grads), False)
        if exit_early and not_jax_tracer(rng_key):
            # Early return if valid params found. This is only helpful for single chain,
            # where we can avoid compiling body_fn in while_loop.
            _, _, (init_params, pe, z_grad), is_valid = init_state = body_fn(init_state)
            if not_jax_tracer(is_valid):
                if device_get(is_valid):
                    return (init_params, pe, z_grad), is_valid

        # Note: this requires compiling the model, so for multi-chain, we trace the model 2-times
        # even if the init_state is a valid result
        _, _, (init_params, pe, z_grad), is_valid = while_loop(
            cond_fn, body_fn, init_state
        )
        return (init_params, pe, z_grad), is_valid

    # Handle possible vectorization
    if is_prng_key(rng_key):
        (init_params, pe, z_grad), is_valid = _find_valid_params(
            rng_key, exit_early=True
        )
    else:
        (init_params, pe, z_grad), is_valid = lax.map(_find_valid_params, rng_key)
    return (init_params, pe, z_grad), is_valid


class _ModelTransforms(NamedTuple):
    inv_transforms: dict
    has_deterministic: bool
    dynamic_support: bool
    has_enumerate_support: bool


def _transforms_from_trace(
    model_trace: TraceT, *, raise_warnings: bool = True
) -> _ModelTransforms:
    """
    Inspect a model trace and collect the inverse transforms of its latent sample and param
    sites together with the flags that decide how samples must be post-processed:
    `has_deterministic` (the trace has `deterministic` sites, so constraining requires a
    model replay to recover them), `dynamic_support` (a support depends on other values, so
    constraining requires a model replay) and `has_enumerate_support` (the model has discrete
    latent sites to enumerate). Does not mutate the trace.

    :param model_trace: a trace of the model.
    :param bool raise_warnings: whether to emit the support and enumeration warnings.
    """
    inv_transforms = {}
    has_deterministic = False
    dynamic_support = False
    has_enumerate_support = False
    for k, v in model_trace.items():
        if v["type"] == "sample" and not v["is_observed"]:
            if v["fn"].support.is_discrete:
                enum_type = v["infer"].get("enumerate")
                if enum_type is not None and (enum_type != "parallel"):
                    raise RuntimeError(
                        "This algorithm might only work for discrete sites with"
                        f" enumerate marked 'parallel'. But the site {k} is marked"
                        f" as '{enum_type}'."
                    )
                has_enumerate_support = True
                if not v["fn"].has_enumerate_support:
                    dist_name = type(v["fn"]).__name__
                    raise RuntimeError(
                        "This algorithm might only work for discrete sites with"
                        f" enumerate support. But the {dist_name} distribution at"
                        f" site {k} does not have enumerate support."
                    )
                if enum_type is None and raise_warnings:
                    warnings.warn(
                        "Some algorithms will automatically enumerate the discrete"
                        f" latent site {k} of your model. In the future,"
                        " enumerated sites need to be marked with"
                        " `infer={'enumerate': 'parallel'}`.",
                        FutureWarning,
                        stacklevel=find_stack_level(),
                    )
            else:
                support = v["fn"].support
                with helpful_support_errors(v, raise_warnings=raise_warnings):
                    inv_transforms[k] = biject_to(support)
                # Note: the following code filters out most situations with dynamic supports
                args = ()
                if isinstance(support, constraints._GreaterThan):
                    args = ("lower_bound",)
                elif isinstance(support, constraints._Interval):
                    args = ("lower_bound", "upper_bound")
                for arg in args:
                    if not isinstance(getattr(support, arg), (int, float)):
                        dynamic_support = True
        elif v["type"] == "param":
            constraint = v["kwargs"].get("constraint", constraints.real)
            with helpful_support_errors(v, raise_warnings=raise_warnings):
                inv_transforms[k] = biject_to(constraint)
        elif v["type"] == "deterministic":
            has_deterministic = True
    return _ModelTransforms(
        inv_transforms, has_deterministic, dynamic_support, has_enumerate_support
    )


def _get_model_transforms(model, model_args=(), model_kwargs=None):
    model_kwargs = {} if model_kwargs is None else model_kwargs
    model_trace = trace(model).get_trace(*model_args, **model_kwargs)
    info = _transforms_from_trace(model_trace)
    # model code may need to be replayed in the presence of deterministic sites
    replay_model = info.has_deterministic or info.dynamic_support
    return info.inv_transforms, replay_model, info.has_enumerate_support, model_trace


def _prepare_model_for_potential(
    model: ModelT, model_trace: TraceT, *, enum: bool
) -> ModelT:
    """
    The model preparation :func:`initialize_model` performs before building a potential:
    substitute `param`/`mutable` values from the trace, add a default PRNG key, wrap with
    `enum(config_enumerate(...))` when `enum` is set, and validate plates. Shared with
    :class:`~numpyro.infer.gibbs.DiscreteGibbs` so that it builds its potential from the same
    prepared model as HMC. The wrapper order is relied upon by
    :func:`find_valid_initial_params`.

    :param model: the model.
    :param model_trace: a trace of `model`.
    :param bool enum: whether to marginalize discrete latent sites by enumeration.
    """
    # substitute param sites from model_trace to model so
    # we don't need to generate again parameters of `numpyro.module`
    model = substitute(
        model,
        data={
            k: site["value"]
            for k, site in model_trace.items()
            if site["type"] in ["param", "mutable"]
        },
    )

    model = _substitute_default_key(model)

    if enum:
        from numpyro.contrib.funsor import config_enumerate, enum as enum_handler

        if not isinstance(model, enum_handler):
            max_plate_nesting = _guess_max_plate_nesting(model_trace)
            _validate_model(model_trace, plate_warning="error")
            model = enum_handler(config_enumerate(model), -max_plate_nesting - 1)
    else:
        _validate_model(model_trace, plate_warning="loose")
    return model


def _partial_args_kwargs(fn, *args, **kwargs):
    """Returns a partial function of `fn` and args, kwargs."""
    return partial(fn, args, kwargs)


def _drop_args_kwargs(fn, *args, **kwargs):
    """Returns the input function `fn`, ignoring args and kwargs."""
    return fn


def get_potential_fn(
    model,
    inv_transforms,
    *,
    enum=False,
    replay_model=False,
    dynamic_args=False,
    model_args=(),
    model_kwargs=None,
):
    """
    (EXPERIMENTAL INTERFACE) Given a model with Pyro primitives, returns a
    function which, given unconstrained parameters, evaluates the potential
    energy (negative log joint density). In addition, this returns a
    function to transform unconstrained values at sample sites to constrained
    values within their respective support.

    :param model: Python callable containing Pyro primitives.
    :param dict inv_transforms: dictionary of transforms keyed by names.
    :param bool enum: whether to enumerate over discrete latent sites.
    :param bool replay_model: whether we need to replay model in
        `postprocess_fn` to obtain `deterministic` sites.
    :param bool dynamic_args: if `True`, the `potential_fn` and
        `constraints_fn` are themselves dependent on model arguments.
        When provided a `*model_args, **model_kwargs`, they return
        `potential_fn` and `constraints_fn` callables, respectively.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :return: tuple of (`potential_fn`, `postprocess_fn`). The latter is used
        to constrain unconstrained samples (e.g. those returned by HMC)
        to values that lie within the site's support, and return values at
        `deterministic` sites in the model.
    """
    if dynamic_args:
        potential_fn = partial(
            _partial_args_kwargs, partial(potential_energy, model, enum=enum)
        )
        if replay_model:
            # Note: we seed to sample discrete sites (but not collect them)
            model_ = seed(model.fn, 0) if enum else model
            postprocess_fn = partial(
                _partial_args_kwargs,
                partial(constrain_fn, model, return_deterministic=True),
            )
        else:
            postprocess_fn = partial(
                _drop_args_kwargs, partial(transform_fn, inv_transforms)
            )
    else:
        model_kwargs = {} if model_kwargs is None else model_kwargs
        potential_fn = partial(
            potential_energy, model, model_args, model_kwargs, enum=enum
        )
        if replay_model:
            model_ = seed(model.fn, 0) if enum else model
            postprocess_fn = partial(
                constrain_fn,
                model_,
                model_args,
                model_kwargs,
                return_deterministic=True,
            )
        else:
            postprocess_fn = partial(transform_fn, inv_transforms)

    return potential_fn, postprocess_fn


def _guess_max_plate_nesting(model_trace):
    """
    Guesses max_plate_nesting by using model trace.
    This optimistically assumes static model
    structure.
    """
    sites = [site for site in model_trace.values() if site["type"] == "sample"]

    dims = [
        frame.dim
        for site in sites
        for frame in site["cond_indep_stack"]
        if frame.dim is not None
    ]
    max_plate_nesting = -min(dims) if dims else 0
    return max_plate_nesting


def initialize_model(
    rng_key,
    model,
    *,
    init_strategy=init_to_uniform,
    dynamic_args=False,
    model_args=(),
    model_kwargs=None,
    forward_mode_differentiation=False,
    validate_grad=True,
):
    """
    (EXPERIMENTAL INTERFACE) Helper function that calls :func:`~numpyro.infer.util.get_potential_fn`
    and :func:`~numpyro.infer.util.find_valid_initial_params` under the hood
    to return a tuple of (`init_params_info`, `potential_fn`, `postprocess_fn`, `model_trace`).

    :param jax.random.key rng_key: random number generator seed to
        sample from the prior. The returned `init_params` will have the
        batch shape ``rng_key.shape[:-1]``.
    :param model: Python callable containing Pyro primitives.
    :param callable init_strategy: an initialization strategy. See :ref:`init_strategy`
        for the callable contract and available functions.
    :param bool dynamic_args: if `True`, the `potential_fn` and
        `constraints_fn` are themselves dependent on model arguments.
        When provided a `*model_args, **model_kwargs`, they return
        `potential_fn` and `constraints_fn` callables, respectively.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param bool forward_mode_differentiation: whether to use forward-mode differentiation
        or reverse-mode differentiation. By default, we use reverse mode but the forward
        mode can be useful in some cases to improve the performance. In addition, some
        control flow utility on JAX such as `jax.lax.while_loop` or `jax.lax.fori_loop`
        only supports forward-mode differentiation. See
        `JAX's The Autodiff Cookbook <https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html>`_
        for more information.
    :param bool validate_grad: whether to validate gradient of the initial params.
        Defaults to True.
    :return: a namedtupe `ModelInfo` which contains the fields
        (`param_info`, `potential_fn`, `postprocess_fn`, `model_trace`), where
        `param_info` is a namedtuple `ParamInfo` containing *unconstrained* values from
        the prior used to initiate MCMC, their corresponding potential energy, and their
        gradients; `postprocess_fn` is a callable that uses inverse transforms to
        convert unconstrained HMC samples to constrained values that lie within the
        site's support, in addition to returning values at `deterministic` sites in the
        model.
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    init_strategy = _normalize_init_strategy(init_strategy)
    substituted_model = substitute(
        seed(model, rng_key if is_prng_key(rng_key) else rng_key[0]),
        substitute_fn=_check_init_shape(init_strategy),
    )
    (
        inv_transforms,
        replay_model,
        has_enumerate_support,
        model_trace,
    ) = _get_model_transforms(substituted_model, model_args, model_kwargs)

    for name, site in model_trace.items():
        if (
            site["type"] == "sample"
            and isinstance(site["fn"], dist.Delta)
            and not site["is_observed"]
        ):
            raise ValueError(
                f"Sample site '{name}' has a delta distribution; use "
                "`numpyro.deterministic` to add this value to the trace instead."
            )

    model = _prepare_model_for_potential(model, model_trace, enum=has_enumerate_support)

    constrained_values = {
        k: v["value"]
        for k, v in model_trace.items()
        if v["type"] == "sample"
        and not v["is_observed"]
        and not v["fn"].support.is_discrete
    }

    potential_fn, postprocess_fn = get_potential_fn(
        model,
        inv_transforms,
        replay_model=replay_model,
        enum=has_enumerate_support,
        dynamic_args=dynamic_args,
        model_args=model_args,
        model_kwargs=model_kwargs,
    )

    prototype_params = transform_fn(inv_transforms, constrained_values, invert=True)
    if (init_strategy.func is init_to_value) and not replay_model:
        values = init_strategy.keywords.get("values", {})
        init_values = {k: v for k, v in prototype_params.items() if k in values}
        # `scan` samples the steps after a short series, so each chain needs its own
        # draw. A scalar is broadcast, never a short series.
        if all(
            np.ndim(values[k]) == 0
            or np.size(values[k]) == np.size(constrained_values[k])
            for k in init_values
        ):
            init_strategy = _init_to_unconstrained_value(values=init_values)
    (init_params, pe, grad), is_valid = find_valid_initial_params(
        rng_key,
        substitute(
            model,
            data={
                k: site["value"]
                for k, site in model_trace.items()
                if site["type"] in ["plate"]
            },
        ),
        init_strategy=init_strategy,
        enum=has_enumerate_support,
        model_args=model_args,
        model_kwargs=model_kwargs,
        prototype_params=prototype_params,
        forward_mode_differentiation=forward_mode_differentiation,
        validate_grad=validate_grad,
    )

    if not_jax_tracer(is_valid):
        if device_get(~jnp.all(is_valid)):
            with numpyro.validation_enabled(), trace() as tr:
                # validate parameters
                substituted_model(*model_args, **model_kwargs)
                # validate values
                for site in tr.values():
                    if site["type"] == "sample":
                        with warnings.catch_warnings(record=True) as ws:
                            site["fn"]._validate_sample(site["value"])
                        if len(ws) > 0:
                            for w in ws:
                                # `catch_warnings(record=True)` stores `Warning`
                                # instances; narrow the `Warning | str` type so
                                # `.args` access type-checks.
                                assert isinstance(w.message, Warning)
                                # at site information to the warning message
                                w.message.args = (
                                    "Site {}: {}".format(
                                        site["name"], w.message.args[0]
                                    ),
                                ) + w.message.args[1:]
                                warnings.showwarning(
                                    w.message,
                                    w.category,
                                    w.filename,
                                    w.lineno,
                                    file=w.file,
                                    line=w.line,
                                )
            raise RuntimeError(
                "Cannot find valid initial parameters. Please check your model again."
            )
    return ModelInfo(
        ParamInfo(init_params, pe, grad), potential_fn, postprocess_fn, model_trace
    )


def init_params_from_values(
    rng_key,
    model,
    values,
    *,
    num_chains=1,
    model_args=(),
    model_kwargs=None,
    forward_mode_differentiation=False,
    validate_grad=True,
):
    """
    (EXPERIMENTAL INTERFACE) Convert initial values in the constrained space, which can
    differ between chains, to the unconstrained `init_params` that
    :meth:`MCMC.run() <numpyro.infer.mcmc.MCMC.run>` expects. Continuous latent sites that
    do not appear in `values` are initialized with
    :func:`~numpyro.infer.initialization.init_to_uniform`, independently for each chain.

    To start all chains from the same values, it is simpler to use the
    :func:`~numpyro.infer.initialization.init_to_value` strategy.

    **Example:**

    .. doctest::

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> from numpyro.infer import MCMC, NUTS
        >>> from numpyro.infer.util import init_params_from_values
        >>> def model(y):
        ...     loc = numpyro.sample("loc", dist.Normal(0.0, 10.0))
        ...     scale = numpyro.sample("scale", dist.HalfNormal(5.0))
        ...     numpyro.sample("obs", dist.Normal(loc, scale), obs=y)
        >>> y = jnp.array([1.0, 2.0, 3.0])
        >>> init_params = init_params_from_values(
        ...     jax.random.key(0),
        ...     model,
        ...     {"scale": jnp.array([0.5, 1.0, 2.0])},  # one value for each chain
        ...     num_chains=3,
        ...     model_args=(y,),
        ... )
        >>> mcmc = MCMC(
        ...     NUTS(model),
        ...     num_warmup=10,
        ...     num_samples=10,
        ...     num_chains=3,
        ...     chain_method="vectorized",
        ...     progress_bar=False,
        ... )
        >>> mcmc.run(jax.random.key(1), y, init_params=init_params)

    .. note:: Kernels also run their own search for valid initial values, even if
        `init_params` is given. If that search fails with "Cannot find valid initial
        parameters", pass one valid point to the kernel as well, with
        ``init_strategy=init_to_value(values=...)``. The chains still start from
        `init_params`.

    .. note:: The returned values are unconstrained for every site, but sites that are
        updated by a custom Gibbs function (`gibbs_sites` of
        :class:`~numpyro.infer.hmc_gibbs.HMCGibbs`, or a
        :class:`~numpyro.infer.gibbs.CustomGibbs` block) need constrained values.
        Replace the entries of those sites in the result with the constrained values.

    :param jax.random.key rng_key: random number generator seed, used for the sites that
        do not appear in `values`.
    :param model: Python callable containing Pyro primitives. If the kernel is given a
        reparameterized model, pass the same model here.
    :param dict values: dictionary of constrained initial values keyed by site name. If
        `num_chains` is larger than 1, each value must have a leading dimension of size
        `num_chains`; the rest is broadcast to the shape of its site if possible.
    :param int num_chains: number of chains. As for the `init_params` argument of
        :meth:`MCMC.run() <numpyro.infer.mcmc.MCMC.run>`, there is no chain dimension if
        this is 1. Defaults to 1.
    :param tuple model_args: args provided to the model.
    :param dict model_kwargs: kwargs provided to the model.
    :param bool forward_mode_differentiation: whether to use forward-mode differentiation
        or reverse-mode differentiation. Defaults to False.
    :param bool validate_grad: whether to validate gradient of the initial params.
        Defaults to True.
    :return: dictionary of unconstrained initial values for all continuous latent sites.
    """
    values = {name: jnp.asarray(value) for name, value in values.items()}
    if num_chains > 1:
        for name, value in values.items():
            if jnp.shape(value)[:1] != (num_chains,):
                raise ValueError(
                    f"Initial value for site '{name}' has shape {jnp.shape(value)}, but"
                    f" its leading dimension must be `num_chains` = {num_chains}."
                )

    def init_chain(chain):
        chain_key, chain_values = chain
        info = initialize_model(
            chain_key,
            model,
            init_strategy=init_to_value(values=chain_values),
            model_args=model_args,
            model_kwargs=model_kwargs,
            forward_mode_differentiation=forward_mode_differentiation,
            validate_grad=validate_grad,
        )
        # Extra dimensions on the left pass the check in `initialize_model`, which
        # allows them for `scan` sites. For other sites they would change the model.
        for name in sorted(chain_values.keys() & info.param_info.z.keys()):
            site = info.model_trace[name]
            if jnp.shape(site["value"]) != _value_shape(site):
                raise ValueError(
                    f"Initial value for site '{name}' has shape"
                    f" {jnp.shape(chain_values[name])} per chain, but the site has"
                    f" shape {_value_shape(site)}."
                )
        return info.param_info

    if num_chains == 1:
        params = init_chain((rng_key, values)).z
    else:
        chains = (random.split(rng_key, num_chains), values)
        param_info = lax.map(init_chain, chains)
        params = param_info.z
        # `initialize_model` cannot raise for an invalid chain inside `lax.map`.
        is_valid = jnp.isfinite(param_info.potential_energy)
        for leaf in jax.tree.leaves(param_info.z_grad):
            is_valid &= jnp.isfinite(leaf).reshape((num_chains, -1)).all(axis=-1)
        if not_jax_tracer(is_valid) and not device_get(is_valid.all()):
            index = int(jnp.argmin(is_valid))
            message = f"Cannot find valid initial parameters for chain {index}."
            try:
                # Repeat the failed chain outside of `lax.map` to show the cause.
                init_chain(jax.tree.map(lambda x: x[index], chains))
            except (RuntimeError, ValueError) as e:
                raise RuntimeError(f"{message} {e}") from e
            raise RuntimeError(message)

    unknown = sorted(set(values) - set(params))
    if unknown:
        raise ValueError(
            f"`values` has names {unknown}, which are not continuous latent sites of the"
            f" model. The continuous latent sites are {sorted(params)}."
        )
    return params


def _predictive(
    rng_key,
    model,
    posterior_samples,
    batch_shape,
    return_sites=None,
    infer_discrete=False,
    parallel=True,
    exclude_deterministic: bool = True,
    model_args=(),
    model_kwargs={},
):
    # When enumerating discrete sites, we need true log probabilities.
    masked_model = numpyro.handlers.mask(model, mask=infer_discrete)
    if infer_discrete:
        # inspect the model to get some structure
        rng_key, subkey = random.split(rng_key)
        batch_ndim = len(batch_shape)
        prototype_sample = jax.tree.map(
            lambda x: jnp.reshape(x, (-1,) + jnp.shape(x)[batch_ndim:])[0],
            posterior_samples,
        )
        prototype_trace = trace(
            seed(condition(masked_model, prototype_sample), subkey)
        ).get_trace(*model_args, **model_kwargs)
        first_available_dim = -_guess_max_plate_nesting(prototype_trace) - 1

    def single_prediction(val):
        rng_key, samples = val

        def _samples_wo_deterministic(msg):
            return samples.get(msg["name"]) if msg["type"] != "deterministic" else None

        substituted_model = (
            substitute(masked_model, substitute_fn=_samples_wo_deterministic)
            if exclude_deterministic
            else substitute(masked_model, samples)
        )

        if infer_discrete:
            from numpyro.contrib.funsor import config_enumerate
            from numpyro.contrib.funsor.discrete import _sample_posterior

            model_trace = prototype_trace
            temperature = 1
            pred_samples = _sample_posterior(
                config_enumerate(substituted_model),
                first_available_dim,
                temperature,
                rng_key,
                *model_args,
                **model_kwargs,
            )
        else:
            model_trace = trace(seed(substituted_model, rng_key)).get_trace(
                *model_args, **model_kwargs
            )
            pred_samples = {name: site["value"] for name, site in model_trace.items()}

        if return_sites is not None:
            if return_sites == "":
                sites = {
                    k for k, site in model_trace.items() if site["type"] != "plate"
                }
            else:
                sites = return_sites
        else:
            sites = {
                k
                for k, site in model_trace.items()
                if (site["type"] == "sample" and k not in samples)
                or (site["type"] == "deterministic")
            }
        return {name: value for name, value in pred_samples.items() if name in sites}

    num_samples = int(np.prod(batch_shape))
    key_shape = rng_key.shape
    if num_samples != 1:
        rng_key = random.split(rng_key, num_samples)
    rng_key = rng_key.reshape(batch_shape + key_shape)
    chunk_size = num_samples if parallel else 1
    return soft_vmap(
        single_prediction,
        (rng_key, posterior_samples),
        len(batch_shape),
        chunk_size,
    )


class Predictive(object):
    """
    This class is used to construct predictive distribution. The predictive distribution is obtained
    by running model conditioned on latent samples from `posterior_samples`.

    .. warning::
        The interface for the `Predictive` class is experimental, and
        might change in the future.

    Note that for the predictive distribution to be returned as intended, observed
    variables in the model (constraining the likelihood term) must be set to `None` (see Example).

    :param model: Python callable containing Pyro primitives.
    :param dict posterior_samples: dictionary of samples from the posterior.
    :param callable guide: optional guide to get posterior samples of sites not present
        in `posterior_samples`.
    :param dict params: dictionary of values for param sites of model/guide.
    :param int num_samples: number of samples
    :param list return_sites: sites to return; by default only sample sites not present
        in `posterior_samples` are returned.
    :param bool infer_discrete: whether or not to sample discrete sites from the
        posterior, conditioned on observations and other latent values in
        ``posterior_samples``. Under the hood, those sites will be marked with
        ``site["infer"]["enumerate"] = "parallel"``. See how `infer_discrete` works at
        the `Pyro enumeration tutorial <https://pyro.ai/examples/enumeration.html>`_.
        Note that this requires ``funsor`` installation.
    :param bool parallel: whether to predict in parallel using JAX vectorized map :func:`jax.vmap`.
        Defaults to False.
    :param batch_ndims: the number of batch dimensions in posterior samples or parameters. If `None` defaults
        to 0 if guide is set (i.e. not `None`) and 1 otherwise. Usages for batched posterior samples:

        + set `batch_ndims=0` to get prediction for 1 single sample

        + set `batch_ndims=1` to get prediction for `posterior_samples`
          with shapes `(num_samples x ...)` (same as`batch_ndims=None` with `guide=None`)

        + set `batch_ndims=2` to get prediction for `posterior_samples`
          with shapes `(num_chains x N x ...)`. Note that if `num_samples`
          argument is not None, its value should be equal to `num_chains x N`.

        Usages for batched parameters:

        + set `batch_ndims=0` to get 1 sample from the guide and parameters (same as `batch_ndims=None` with guide)

        + set `batch_ndims=1` to get predictions from a one dimensional batch of the guide and parameters
          with shapes `(num_samples x batch_size x ...)`.
          Each entry in `params` has a leading dimension of size `batch_size`;
          model and guide parameters with the same batch index are used together.
    :param condition_deterministic: if True, deterministic sites present in
        `posterior_samples` are conditioned on (substituted into the model)
        when predicting; if False (default), they are ignored and instead
        re-computed from their parent sites. Note that this argument controls
        how deterministic sites are *handled during substitution*, not whether
        they appear in the returned dictionary — use `return_sites` to control
        which sites are returned. Conditioning on deterministic sites can
        produce wrong shapes or stale values when predicting on new data,
        which is why it is disabled by default.
    :param exclude_deterministic: deprecated alias, use
        ``condition_deterministic`` instead (``exclude_deterministic=True``
        corresponds to ``condition_deterministic=False``).

    :return: dict of samples from the predictive distribution.

    **Example:**

    Given a model::

        def model(X, y=None):
            ...
            return numpyro.sample("obs", likelihood, obs=y)

    you can sample from the prior predictive::

        predictive = Predictive(model, num_samples=1000)
        y_pred = predictive(rng_key, X)["obs"]

    Note how above, no value for `y` is passed to `predictive`, resulting in `y`
    being set to `None`. Setting the observed variable(s) to `None` when using
    `Predictive` is required for the method to function as expected.

    If you also have posterior samples, you can sample from the posterior predictive::

        predictive = Predictive(model, posterior_samples=posterior_samples)
        y_pred = predictive(rng_key, X)["obs"]

    See docstrings for :class:`~numpyro.infer.svi.SVI` and :class:`~numpyro.infer.mcmc.MCMCKernel`
    to see example code of this in context.
    """

    def __init__(
        self,
        model: Callable,
        posterior_samples: Optional[dict] = None,
        *,
        guide: Optional[Callable] = None,
        params: Optional[dict] = None,
        num_samples: Optional[int] = None,
        return_sites: Optional[Sequence[str]] = None,
        infer_discrete: bool = False,
        parallel: bool = False,
        batch_ndims: Optional[int] = None,
        condition_deterministic: Optional[bool] = None,
        exclude_deterministic: Optional[bool] = None,
    ):
        if exclude_deterministic is not None:
            if condition_deterministic is not None:
                raise ValueError(
                    "Only one of `condition_deterministic` or the deprecated "
                    "`exclude_deterministic` can be provided, not both."
                )
            warnings.warn(
                "`exclude_deterministic` is deprecated, use "
                "`condition_deterministic` instead "
                "(`exclude_deterministic=True` corresponds to "
                "`condition_deterministic=False`).",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
            condition_deterministic = not exclude_deterministic
        elif condition_deterministic is None:
            condition_deterministic = False

        if posterior_samples is None and num_samples is None:
            raise ValueError(
                "Either posterior_samples or num_samples must be specified."
            )
        if posterior_samples is not None and guide is not None:
            raise ValueError(
                "Only one of guide or posterior_samples can be provided, not both."
            )

        batch_ndims = (
            batch_ndims if batch_ndims is not None else 1 if guide is None else 0
        )

        posterior_samples = {} if posterior_samples is None else posterior_samples

        prototype_site = batch_shape = batch_size = None
        for name, sample in posterior_samples.items():
            if batch_shape is not None and sample.shape[:batch_ndims] != batch_shape:
                raise ValueError(
                    f"Batch shapes at site {name} and {prototype_site} "
                    f"should be the same, but got "
                    f"{sample.shape[:batch_ndims]} and {batch_shape}"
                )
            else:
                prototype_site = name
                batch_shape = sample.shape[:batch_ndims]
                batch_size = int(np.prod(batch_shape))
                if (num_samples is not None) and (num_samples != batch_size):
                    warnings.warn(
                        "Sample's batch dimension size {} is different from the "
                        "provided {} num_samples argument. Defaulting to {}.".format(
                            batch_size, num_samples, batch_size
                        ),
                        UserWarning,
                        stacklevel=find_stack_level(),
                    )
                num_samples = batch_size

        if num_samples is None:
            raise ValueError(
                "No sample sites in posterior samples to infer `num_samples`."
            )

        if batch_shape is None:
            batch_shape = (1,) * (batch_ndims - 1) + (num_samples,)

        if return_sites is not None:
            assert isinstance(return_sites, (list, tuple, set))

        self.model = model
        self.posterior_samples = {} if posterior_samples is None else posterior_samples
        self.num_samples = num_samples
        self.guide = guide
        self.params = {} if params is None else params
        self.infer_discrete = infer_discrete
        self.return_sites = return_sites
        self.parallel = parallel
        self.batch_ndims = batch_ndims
        self._batch_shape = batch_shape
        self.condition_deterministic = condition_deterministic

    @property
    def exclude_deterministic(self) -> bool:
        """Deprecated alias for ``not condition_deterministic``."""
        warnings.warn(
            "`exclude_deterministic` is deprecated, use "
            "`condition_deterministic` instead.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )
        return not self.condition_deterministic

    @exclude_deterministic.setter
    def exclude_deterministic(self, value: bool) -> None:
        warnings.warn(
            "`exclude_deterministic` is deprecated, use "
            "`condition_deterministic` instead.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )
        self.condition_deterministic = not value

    def _call_with_params(self, rng_key, params, args, kwargs):
        posterior_samples = self.posterior_samples
        if self.guide is not None:
            rng_key, guide_rng_key = random.split(rng_key)
            # use return_sites='' as a special signal to return all sites
            guide = substitute(self.guide, params)
            posterior_samples = _predictive(
                guide_rng_key,
                guide,
                posterior_samples,
                self._batch_shape,
                return_sites="",
                parallel=self.parallel,
                model_args=args,
                model_kwargs=kwargs,
                exclude_deterministic=not self.condition_deterministic,
            )
        model = substitute(self.model, params)
        return _predictive(
            rng_key,
            model,
            posterior_samples,
            self._batch_shape,
            return_sites=self.return_sites,
            infer_discrete=self.infer_discrete,
            parallel=self.parallel,
            model_args=args,
            model_kwargs=kwargs,
            exclude_deterministic=not self.condition_deterministic,
        )

    def __call__(self, rng_key, *args, **kwargs):
        """
        Returns dict of samples from the predictive distribution. By default, only sample sites not
        contained in `posterior_samples` are returned. This can be modified by changing the
        `return_sites` keyword argument of this :class:`Predictive` instance.

        :param jax.random.key rng_key: random key to draw samples.
        :param args: model arguments.
        :param kwargs: model kwargs.
        """
        if self.batch_ndims == 0 or self.params == {} or self.guide is None:
            return self._call_with_params(rng_key, self.params, args, kwargs)
        elif self.batch_ndims == 1:  # batch over parameters
            batch_size = jnp.shape(jax.tree.flatten(self.params)[0][0])[0]
            rng_keys = random.split(rng_key, batch_size)
            return jax.vmap(
                partial(self._call_with_params, args=args, kwargs=kwargs),
                in_axes=0,
                out_axes=1,
            )(rng_keys, self.params)
        else:
            raise NotImplementedError


def log_likelihood(
    model, posterior_samples, *args, parallel=False, batch_ndims=1, **kwargs
):
    """
    (EXPERIMENTAL INTERFACE) Returns log likelihood at observation nodes of model,
    given samples of all latent variables.

    :param model: Python callable containing Pyro primitives.
    :param dict posterior_samples: dictionary of samples from the posterior.
    :param args: model arguments.
    :param batch_ndims: the number of batch dimensions in posterior samples. Some usages:

        + set `batch_ndims=0` to get log likelihoods for 1 single sample

        + set `batch_ndims=1` to get log likelihoods for `posterior_samples`
          with shapes `(num_samples x ...)`

        + set `batch_ndims=2` to get log likelihoods for `posterior_samples`
          with shapes `(num_chains x num_samples x ...)`

    :param kwargs: model kwargs.
    :return: dict of log likelihoods at observation sites.
    """

    def single_loglik(samples):
        substituted_model = (
            substitute(model, samples) if isinstance(samples, dict) else model
        )
        model_trace = trace(substituted_model).get_trace(*args, **kwargs)
        return {
            name: site["fn"].log_prob(site["value"])
            for name, site in model_trace.items()
            if site["type"] == "sample" and site["is_observed"]
        }

    prototype_site = batch_shape = None
    for name, sample in posterior_samples.items():
        if batch_shape is not None and jnp.shape(sample)[:batch_ndims] != batch_shape:
            raise ValueError(
                f"Batch shapes at site {name} and {prototype_site} "
                f"should be the same, but got "
                f"{sample.shape[:batch_ndims]} and {batch_shape}"
            )
        else:
            prototype_site = name
            batch_shape = jnp.shape(sample)[:batch_ndims]

    if batch_shape is None:  # posterior_samples is an empty dict
        batch_shape = (1,) * batch_ndims
        posterior_samples = np.zeros(batch_shape)

    batch_size = int(np.prod(batch_shape))
    chunk_size = batch_size if parallel else 1
    return soft_vmap(single_loglik, posterior_samples, len(batch_shape), chunk_size)


@contextmanager
def helpful_support_errors(site, raise_warnings=False):
    name = site["name"]
    support = getattr(site["fn"], "support", None)
    if isinstance(support, constraints.independent):
        support = support.base_constraint

    # Warnings
    if raise_warnings:
        if support is constraints.circular:
            msg = (
                f"Continuous inference poorly handles circular sample site '{name}'. "
                + "Consider using VonMises distribution together with "
                + "a reparameterizer, e.g. "
                + f"numpyro.handlers.reparam(config={{'{name}': CircularReparam()}})."
            )
            warnings.warn(msg, UserWarning, stacklevel=find_stack_level())

    # Exceptions
    try:
        yield
    except NotImplementedError as e:
        support_name = repr(support).lower()
        if "integer" in support_name or "boolean" in support_name:
            # TODO: mention enumeration when it is supported in SVI
            raise ValueError(
                f"Continuous inference cannot handle discrete sample site '{name}'."
            )
        if "sphere" in support_name:
            raise ValueError(
                f"Continuous inference cannot handle spherical sample site '{name}'. "
                "Consider using ProjectedNormal distribution together with "
                "a reparameterizer, e.g. "
                f"numpyro.handlers.reparam(config={{'{name}': ProjectedNormalReparam()}})."
            )
        raise e from None
