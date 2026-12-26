from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .array import ArrayValue
from .expr import Array


def adam(
    params: Array, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8
) -> Callable[[ArrayLike], jax.Array]:
    """Create a function that turns gradients into better directions with Adam.

    Plain gradient descent uses the gradient itself as the direction, and needs small
    steps if the loss reacts much more strongly to some numbers than to others. Adam
    averages the gradients of the previous steps, and scales every number separately.
    For the gradient g of step n:

        m = beta1*m + (1 - beta1)*g
        v = beta2*v + (1 - beta2)*g**2
        direction = m/(1 - beta1**n) / (sqrt(v/(1 - beta2**n)) + epsilon)

    Args:
        params: What is fitted, usually `arrays(model)`. Only its shape is used, and
            it isn't changed.
        beta1: How much of the average gradient to keep in every step.
        beta2: How much of the average squared gradient to keep in every step.
        epsilon: Small number that avoids a division by zero.

    Returns:
        A function that takes the gradient, with the shape of params, and returns the
        direction, with the same shape. It remembers the averages, so call it once per
        step, and create a new one for every training. It can be used in functions
        compiled with `jit`.

    Example:
        params = arrays(model)
        grad = jit(derivative(loss, wrt=params))
        direction = adam(params)
        for _ in range(1000):
            params.value -= 0.01 * direction(grad(inputs, targets))
    """
    mean = ArrayValue(jnp.zeros_like(params.value))
    mean_square = ArrayValue(jnp.zeros_like(params.value))
    step = ArrayValue(jnp.zeros(()))

    def direction(gradient: ArrayLike) -> jax.Array:
        g = jnp.asarray(gradient)
        if g.shape != mean.value.shape:
            raise ValueError(
                f"gradient has shape {g.shape}, expected {mean.value.shape}"
            )
        step.value += 1
        mean.value = beta1 * mean.value + (1 - beta1) * g
        mean_square.value = beta2 * mean_square.value + (1 - beta2) * g**2
        m = mean.value / (1 - beta1**step.value)
        v = mean_square.value / (1 - beta2**step.value)
        return m / (jnp.sqrt(v) + epsilon)

    return direction


__all__ = ["adam"]
