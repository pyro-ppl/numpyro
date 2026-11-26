# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import copy
from typing import Optional

from jax import Array, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from numpyro._typing import NumLike, PyTree
from numpyro.distributions.constraints import real_vector
from numpyro.distributions.transforms import Transform
from numpyro.distributions.util import _shape, array_equiv, promote_shapes
from numpyro.util import fori_loop


def _clamp_preserve_gradients(x: ArrayLike, min: ArrayLike, max: ArrayLike) -> Array:
    x = jnp.asarray(x)
    return x + lax.stop_gradient(jnp.clip(x, min, max) - x)


# adapted from https://github.com/pyro-ppl/pyro/blob/dev/pyro/distributions/transforms/iaf.py
class InverseAutoregressiveTransform(Transform[NumLike]):
    """
    An implementation of Inverse Autoregressive Flow, using Eq (10) from Kingma et al., 2016,

        :math:`\\mathbf{y} = \\mu_t + \\sigma_t\\odot\\mathbf{x}`

    where :math:`\\mathbf{x}` are the inputs, :math:`\\mathbf{y}` are the outputs, :math:`\\mu_t,\\sigma_t`
    are calculated from an autoregressive network on :math:`\\mathbf{x}`, and :math:`\\sigma_t>0`.

    **References**

    1. *Improving Variational Inference with Inverse Autoregressive Flow* [arXiv:1606.04934],
       Diederik P. Kingma, Tim Salimans, Rafal Jozefowicz, Xi Chen, Ilya Sutskever, Max Welling
    """

    domain = real_vector
    codomain = real_vector

    def __init__(
        self,
        autoregressive_nn,
        log_scale_min_clip: ArrayLike = -5.0,
        log_scale_max_clip: ArrayLike = 3.0,
    ):
        """
        :param autoregressive_nn: an autoregressive neural network whose forward call returns a real-valued
            mean and log scale as a tuple
        """
        self.arn = autoregressive_nn
        self.log_scale_min_clip = log_scale_min_clip
        self.log_scale_max_clip = log_scale_max_clip

    def _with_shape(self, shape: tuple[int, ...]) -> Transform:
        result = copy.copy(self)
        result._inv = None
        result.log_scale_min_clip, result.log_scale_max_clip = promote_shapes(
            self.log_scale_min_clip, self.log_scale_max_clip, shape=shape
        )
        return result

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return lax.broadcast_shapes(
            shape,
            _shape(self.log_scale_min_clip),
            _shape(self.log_scale_max_clip),
        )

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.forward_shape(shape)

    def __call__(self, x: NumLike) -> NumLike:
        """
        :param numpy.ndarray x: the input into the transform
        """
        return self.call_with_intermediates(x)[0]

    def call_with_intermediates(self, x: NumLike) -> tuple[NumLike, Optional[PyTree]]:
        mean, log_scale = self.arn(x)
        log_scale = _clamp_preserve_gradients(
            log_scale, self.log_scale_min_clip, self.log_scale_max_clip
        )
        scale = jnp.exp(log_scale)
        y = scale * x + mean
        return y, jnp.broadcast_to(log_scale, jnp.shape(y))

    def _inverse(self, y: NumLike) -> NumLike:
        """
        :param numpy.ndarray y: the output of the transform to be inverted
        """

        # NOTE: Inversion is an expensive operation that scales in the dimension of the input
        def _update_x(i, x):
            mean, log_scale = self.arn(x)
            inverse_scale = jnp.exp(
                -_clamp_preserve_gradients(
                    log_scale, min=self.log_scale_min_clip, max=self.log_scale_max_clip
                )
            )
            x = (y - mean) * inverse_scale
            return x

        x = fori_loop(
            0,
            jnp.shape(y)[-1],
            _update_x,
            jnp.zeros(self.inverse_shape(jnp.shape(y))),
        )
        return x

    def log_abs_det_jacobian(
        self, x: NumLike, y: NumLike, intermediates: Optional[PyTree] = None
    ) -> NumLike:
        """
        Calculates the elementwise determinant of the log jacobian.

        :param numpy.ndarray x: the input to the transform
        :param numpy.ndarray y: the output of the transform
        """
        if intermediates is None:
            log_scale = self.arn(x)[1]
            log_scale = _clamp_preserve_gradients(
                log_scale, self.log_scale_min_clip, self.log_scale_max_clip
            )
            return log_scale.sum(-1)
        else:
            log_scale = intermediates
            return log_scale.sum(-1)

    def tree_flatten(self):
        return (self.log_scale_min_clip, self.log_scale_max_clip), (
            ("log_scale_min_clip", "log_scale_max_clip"),
            {"arn": self.arn},
        )

    def eq(self, other: object, static: bool = False) -> ArrayLike:
        if not isinstance(other, InverseAutoregressiveTransform):
            return False
        return (
            (self.arn is other.arn)
            & array_equiv(
                self.log_scale_min_clip, other.log_scale_min_clip, static=static
            )
            & array_equiv(
                self.log_scale_max_clip, other.log_scale_max_clip, static=static
            )
        )


class BlockNeuralAutoregressiveTransform(Transform[NumLike]):
    """
    An implementation of Block Neural Autoregressive flow.

    **References**

    1. *Block Neural Autoregressive Flow*,
       Nicola De Cao, Ivan Titov, Wilker Aziz
    """

    domain = real_vector
    codomain = real_vector

    def __init__(self, bn_arn):
        self.bn_arn = bn_arn

    def __call__(self, x: NumLike) -> NumLike:
        """
        :param numpy.ndarray x: the input into the transform
        """
        return self.call_with_intermediates(x)[0]

    def call_with_intermediates(self, x: NumLike) -> tuple[NumLike, Optional[PyTree]]:
        y, logdet = self.bn_arn(x)
        return y, logdet

    def _inverse(self, y: NumLike) -> NumLike:
        raise NotImplementedError(
            "Block neural autoregressive transform does not have an analytic"
            " inverse implemented."
        )

    def log_abs_det_jacobian(
        self, x: NumLike, y: NumLike, intermediates: Optional[PyTree] = None
    ) -> NumLike:
        """
        Calculates the elementwise determinant of the log jacobian.

        :param numpy.ndarray x: the input to the transform
        :param numpy.ndarray y: the output of the transform
        """
        if intermediates is None:
            logdet = self.bn_arn(x)[1]
            return logdet.sum(-1)
        else:
            logdet = intermediates
            return logdet.sum(-1)

    def tree_flatten(self):
        return (), ((), {"bn_arn": self.bn_arn})

    def eq(self, other: object, static: bool = False) -> ArrayLike:
        return (
            isinstance(other, BlockNeuralAutoregressiveTransform)
            and self.bn_arn is other.bn_arn
        )
