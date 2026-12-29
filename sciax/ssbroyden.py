from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from .array import ArrayValue, ArrayVector
from .derivative import derivative
from .expr import Array, Expr, Function
from .jit import jit


def ssbroyden(loss: Function | Array, params: Array) -> Callable[..., jax.Array]:
    """Create a function that computes steps with the self-scaled Broyden method.

    This quasi-Newton method estimates the curvature of the loss from the gradients of
    previous steps, and chooses the direction from it. The length of a step is found by
    evaluating the loss at several points, so there is no learning rate.

    It suits small networks and formulas that need an accurate solution, such as
    networks that solve a differential equation. It works best after some steps with
    `adam`, and with the same data in many successive steps. For large networks or a
    different batch of data in every step, use `adam`: the estimate is a matrix with
    one row and one column for each number in params.

    Args:
        loss: What to minimize, a function of the data whose value is a single number.
            It can also be an array, if it doesn't depend on data.
        params: What is fitted, an array created with `array` or `arrays`. It isn't
            changed.

    Returns:
        A function that takes the data, like loss, and returns what to subtract from
        params.value, with the same shape. It remembers the estimate of the curvature,
        so create a new one for every training. If no step makes the loss smaller, which
        happens at the limit of the numerical precision, it returns zeros and starts
        with a new estimate. It is compiled, and can be used in functions compiled with
        `jit`.

    Raises:
        TypeError: If loss is not an expression, or params is not such an array or
            contains integers.
        ValueError: If loss doesn't contain params. The returned function raises it if
            the value of loss is not a single number.

    Example:
        params = arrays(model)
        step = ssbroyden(loss, params)
        for _ in range(500):
            params.value -= step(inputs, targets)

    The method and its formulas are described in https://arxiv.org/abs/2501.16371.
    """
    gradient = derivative(loss, wrt=params)
    if isinstance(params, ArrayVector):
        items = params.args
    elif isinstance(params, ArrayValue):
        items = (params,)
    else:
        raise TypeError("params must be created with array or arrays")
    size = params.value.size
    identity = jnp.eye(size, dtype=params.value.dtype)
    # Estimate of the inverse of the matrix of second derivatives.
    inverse = ArrayValue(identity)
    is_new = ArrayValue(jnp.array(True))

    @jit
    def compute(*data: jax.Array) -> jax.Array:
        # Calling the loss also checks the data.
        value = loss(*data) if isinstance(loss, Function) else loss.value
        if jnp.shape(value) != ():
            raise ValueError(
                "the loss must be a single number, got an array of shape "
                f"{jnp.shape(value)}; combine its numbers with mean or sum"
            )
        inputs: dict[Expr, Any] = {
            v: v.points(data[v.position]) for v in loss._variables
        }
        x = params.value.ravel()

        def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Return the loss and its gradient for other values of params."""
            known = dict(inputs)
            start = 0
            for item in items:
                stop = start + item.value.size
                known[item] = x[start:stop].reshape(item.value.shape)
                start = stop
            return loss._evaluate(dict(known)), gradient._evaluate(known).ravel()

        f, g = evaluate(x)
        epsilon = jnp.finfo(x.dtype).eps

        # Start again if rounding errors have made the estimate unusable.
        direction = -inverse.value @ g
        restart = is_new.value | ~(direction @ g < 0)
        H = jnp.where(restart, identity, inverse.value)
        direction = jnp.where(
            restart, -g / jnp.maximum(1, jnp.linalg.norm(g)), direction
        )
        slope = direction @ g

        def try_length(state: tuple[Any, ...]) -> tuple[Any, ...]:
            """Test one step length against the Wolfe conditions, and choose the next."""
            count, _, length, shortest, longest, _, _ = state
            f_new, g_new = evaluate(x + length * direction)
            # A loss that is equal up to rounding is accepted too.
            limit = f + 1e-4 * length * slope + 4 * epsilon * abs(f)
            too_long = ~(f_new <= limit)
            too_short = ~too_long & (g_new @ direction < 0.9 * slope)
            longest = jnp.where(too_long, length, longest)
            shortest = jnp.where(too_short, length, shortest)
            found = ~too_long & ~too_short
            following = jnp.where(
                jnp.isinf(longest), 2 * length, (shortest + longest) / 2
            )
            length = jnp.where(found, length, following)
            return count + 1, found, length, shortest, longest, f_new, g_new

        one = jnp.ones((), x.dtype)
        _, found, length, _, _, _, g_new = jax.lax.while_loop(
            lambda state: ~state[1] & (state[0] < 30),
            try_length,
            (0, jnp.array(False), one, 0 * one, jnp.inf * one, f, g),
        )

        # Update the estimate, with the names used in the paper.
        s, y = length * direction, g_new - g
        ys = y @ s
        Hy = H @ y
        yHy = y @ Hy
        b = -length * (s @ g) / ys
        h = yHy / ys
        a = jnp.maximum(b * h - 1, epsilon)
        rho = jnp.minimum(1, h * (1 - jnp.sqrt(a / (1 + a))))
        theta = jnp.maximum((rho - 1) / a, jnp.minimum(1 / rho, (1 - b) / b))
        sigma = 1 + theta * a
        power = sigma ** (1 / (1 - size)) if size > 1 else 1.0
        scale = jnp.minimum(1, 1 / b)
        tau = jnp.where(
            theta <= 0,
            jnp.minimum(scale * power, sigma),
            scale * jnp.minimum(power, 1 / jnp.where(theta > 0, theta, 1)),
        )
        phi = (1 - theta) / (1 + a * theta)
        v = s / ys - Hy / yHy
        updated = (
            H - jnp.outer(Hy, Hy) / yHy + phi * yHy * jnp.outer(v, v)
        ) / tau + jnp.outer(s, s) / ys

        usable = found & (ys > 0) & jnp.isfinite(updated).all()
        inverse.value = jnp.where(usable, updated, identity)
        is_new.value = ~usable
        return (-s * found).reshape(params.value.shape)

    def step(*data: Any) -> jax.Array:
        return compute(
            *(d.value if isinstance(d, Array) else jnp.asarray(d) for d in data)
        )

    return step


__all__ = ["ssbroyden"]
