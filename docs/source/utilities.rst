Runtime Utilities
=================

enable_validation
-----------------
.. autofunction:: numpyro.distributions.distribution.enable_validation

validation_enabled
------------------
.. autofunction:: numpyro.distributions.distribution.validation_enabled

.. automodule:: numpyro.util

enable_x64
----------
.. autofunction:: numpyro.util.enable_x64

set_platform
------------
.. autofunction:: numpyro.util.set_platform

set_host_device_count
---------------------
.. autofunction:: numpyro.util.set_host_device_count

Inference Utilities
===================

.. automodule:: numpyro.infer.util

Predictive
----------
.. autoclass:: numpyro.infer.util.Predictive
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource

log_density
-----------
.. autofunction:: numpyro.infer.util.log_density

compute_log_probs
-----------------
.. autofunction:: numpyro.infer.util.compute_log_probs

get_transforms
--------------
.. autofunction:: numpyro.infer.util.get_transforms

transform_fn
------------
.. autofunction:: numpyro.infer.util.transform_fn

constrain_fn
------------
.. autofunction:: numpyro.infer.util.constrain_fn

init_params_from_values
-----------------------
.. autofunction:: numpyro.infer.util.init_params_from_values

unconstrain_fn
--------------
.. autofunction:: numpyro.infer.util.unconstrain_fn

potential_energy
----------------
.. autofunction:: numpyro.infer.util.potential_energy

get_potential_fn
----------------
.. autofunction:: numpyro.infer.util.get_potential_fn

log_likelihood
--------------
.. autofunction:: numpyro.infer.util.log_likelihood

psis_diagnostic
---------------
.. autofunction:: numpyro.infer.importance.psis_diagnostic

psis_weights
------------
.. autofunction:: numpyro.infer.importance.psis_weights

PSISResult
----------
.. autodata:: numpyro.infer.importance.PSISResult

find_valid_initial_params
-------------------------
.. autofunction:: numpyro.infer.util.find_valid_initial_params

.. _init_strategy:

Initialization Strategies
-------------------------

Initialization strategies can be supplied as callables:

- A per-site function ``f(site)`` receives ``site`` positionally. It may be called
  for any site handled by :class:`~numpyro.handlers.substitute`: ``sample``
  (including observed samples), ``plate``, ``param``, ``deterministic`` and
  ``mutable`` sites. Any return value other than ``None`` replaces that site's
  value and must have the site's full shape
  (``site["kwargs"]["sample_shape"] + site["fn"].shape()``, which includes plate
  dimensions); it is not broadcast. For an unobserved sample site, a value that
  does not fit raises a ``ValueError``. Return ``None`` to leave a site unchanged.
  Built-in strategies initialize unobserved continuous sample sites and return
  ``None`` for other sites. For example, customize an unobserved sample and
  delegate all other sites to a built-in:

  .. code-block:: python

      import jax.numpy as jnp

      from numpyro.infer import init_to_uniform

      def my_init(site):
          if (
              site["type"] == "sample"
              and not site["is_observed"]
              and site["name"] == "x"
          ):
              return jnp.full(site["fn"].shape(), 3.0)
          return init_to_uniform(site, radius=0.5)

- A callable accepting no arguments (for example, ``init_to_uniform`` or
  ``f(site=None, ...)``) is treated as a factory and must return a per-site
  function. This also applies to callables accepting ``*args``.
- :class:`functools.partial` objects are always used as per-site functions,
  even if they can be called without arguments.

init_to_feasible
^^^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_feasible

init_to_mean
^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_mean

init_to_median
^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_median

init_to_sample
^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_sample

init_to_uniform
^^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_uniform

init_to_value
^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.initialization.init_to_value

Tensor Indexing
---------------

.. automodule:: numpyro.ops.indexing
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource

Gaussian factors
----------------

.. automodule:: numpyro.ops.gaussian
    :members:
    :undoc-members:
    :show-inheritance:

Gamma-Gaussian factors
----------------------

.. automodule:: numpyro.ops.gamma_gaussian
    :members:
    :undoc-members:
    :show-inheritance:

Model Inspection
----------------

get_dependencies
^^^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.inspect.get_dependencies

get_model_relations
^^^^^^^^^^^^^^^^^^^
.. autofunction:: numpyro.infer.inspect.get_model_relations

Visualization Utilities
=======================

render_model
------------
.. autofunction:: numpyro.infer.inspect.render_model

Trace Inspection
----------------
.. autofunction:: numpyro.util.format_shapes
