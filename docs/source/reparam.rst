Reparameterizers
================

.. automodule:: numpyro.infer.reparam

The :mod:`numpyro.infer.reparam` module contains reparameterization strategies for
the :class:`numpyro.handlers.reparam` effect. These are useful for altering
geometry of a poorly-conditioned parameter space to make the posterior better
shaped. These can be used with a variety of inference algorithms, e.g.
``Auto*Normal`` guides and MCMC.

.. autoclass:: numpyro.infer.reparam.Reparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call___

Loc-Scale Decentering
---------------------
.. autoclass:: numpyro.infer.reparam.LocScaleReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Neural Transport
----------------
.. autoclass:: numpyro.infer.reparam.NeuTraReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Transformed Distributions
-------------------------
.. autoclass:: numpyro.infer.reparam.TransformReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Projected Normal Distributions
------------------------------
.. autoclass:: numpyro.infer.reparam.ProjectedNormalReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Circular Distributions
----------------------
.. autoclass:: numpyro.infer.reparam.CircularReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Explicit Reparameterization
---------------------------
.. autoclass:: numpyro.infer.reparam.ExplicitReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Unit Jacobian Transforms
------------------------
.. autoclass:: numpyro.infer.reparam.UnitJacobianReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Haar Transform
--------------
.. autoclass:: numpyro.infer.reparam.HaarReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Discrete Cosine Transform
-------------------------
.. autoclass:: numpyro.infer.reparam.DiscreteCosineReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Student-t Scale Mixture
-----------------------
.. autoclass:: numpyro.infer.reparam.StudentTReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Linear Hidden Markov Models
---------------------------
.. autoclass:: numpyro.infer.reparam.LinearHMMReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Splitting
---------
.. autoclass:: numpyro.infer.reparam.SplitReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Structured Preconditioning
--------------------------
.. autoclass:: numpyro.infer.reparam.StructuredReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
    :special-members: __call__

Automatic Strategy
------------------
.. autoclass:: numpyro.infer.reparam.AutoReparam
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
