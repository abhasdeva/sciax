from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike

from .expr import Array, Expr, walk

# The arrays used by each function that `jit` is tracing, innermost last, with
# the value each one had before.
traces: list[dict["ArrayValue", Any]] = []


class ArrayValue(Array):
    """An array with a value of its own, rather than one computed from others.

    Create it with `array`. Layers such as `linear` create their own for their
    weights.

    Attributes:
        initializer: Function that draws a random starting value from a JAX key
            and a shape, or None if `init` should keep the current value.
    """

    def __init__(
        self,
        value: jax.Array,
        initializer: Callable[[jax.Array, tuple[int, ...]], jax.Array] | None = None,
    ) -> None:
        """Create an array that holds value."""
        # A new op per instance makes an array equal only to itself.
        super().__init__(lambda: self.value)
        self._value = value
        self.initializer = initializer
        # An array created by a traced function is not an input to that function.
        self._origin = traces[-1] if traces else None

    @property
    def value(self) -> jax.Array:
        """The current value.

        Setting it updates every expression that contains this array. The new
        value must have the same shape, and is converted to the same data type.
        It can't be an expression, whose value may change with this update.
        """
        if traces and traces[-1] is not self._origin:
            traces[-1].setdefault(self, self._value)
        return self._value

    @value.setter
    def value(self, value: ArrayLike) -> None:
        if isinstance(value, Expr):
            raise TypeError(
                "can't set an array to an expression; use its .value, and compute "
                "all new values before setting any array they depend on"
            )
        old = self.value
        new = jnp.asarray(value)
        if new.shape != old.shape:
            raise ValueError(f"value has shape {new.shape}, expected {old.shape}")
        if not jnp.can_cast(new.dtype, old.dtype, casting="same_kind"):
            raise TypeError(f"can't store {new.dtype} in an array of type {old.dtype}")
        if isinstance(new, jax.core.Tracer) and not traces:
            raise RuntimeError(
                "can't set an array inside a JAX transformation; "
                "use sciax.jit instead of jax.jit"
            )
        self._value = new.astype(old.dtype)

    # Like NumPy arrays, these change the array itself instead of making a new one.
    def __iadd__(self, other: ArrayLike) -> "ArrayValue":
        self.value = self.value + other
        return self

    def __isub__(self, other: ArrayLike) -> "ArrayValue":
        self.value = self.value - other
        return self

    def __imul__(self, other: ArrayLike) -> "ArrayValue":
        self.value = self.value * other
        return self

    def __itruediv__(self, other: ArrayLike) -> "ArrayValue":
        self.value = self.value / other
        return self


def array(
    value: ArrayLike | Sequence[Any] = 0.0,
    shape: int | tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
) -> ArrayValue:
    """Create an array for data, constants, or values to fit.

    An array keeps its symbol in expressions: unlike in NumPy, `k**2` is not
    computed right away and still depends on `k`. Operators such as `k -= 0.1`
    update k in place, and so every expression that contains it, while
    `k = k - 0.1` makes a new expression. Set `k.value` to replace the value. `*`
    is always elementwise; use `@` for matrix products.

    Args:
        value: A number, nested sequence, or NumPy or JAX array.
        shape: Shape of the array. A single number fills it, and any other value
            must already have it. By default, the shape of value.
        dtype: Data type. By default, whole numbers become floating-point numbers
            and floating-point arrays keep their type. JAX can't differentiate
            integers, so an array with an integer type can't be fitted.

    Returns:
        An expression that holds the value.

    Raises:
        TypeError: If value or dtype is complex, which is not supported.
        ValueError: If value is not a single number and its shape is not shape.

    Example:
        x = coordinates()
        k = array()
        model = exp(-k*x)
        loss = lambda X, Y: mean((model(X) - Y) ** 2)
        params = [k]
        grad = derivative(loss, wrt=params)

        @jit
        def step(X, Y):
            for p, g in zip(params, grad(X, Y)):
                p -= 0.1 * g
    """
    data = jnp.asarray(value, dtype=dtype)
    if jnp.iscomplexobj(data):
        raise TypeError("complex arrays are not supported")
    if dtype is None:
        data = data.astype(jnp.result_type(data, float))
    if shape is not None:
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if data.ndim == 0:
            data = jnp.full(shape, data)
        elif data.shape != shape:
            raise ValueError(f"value has shape {data.shape}, expected {shape}")
    return ArrayValue(data)


def init(expr: Expr, seed: int) -> None:
    """Give the weights in an expression random starting values, in place.

    Args:
        expr: Expression whose weights to set, usually a network. Arrays created with
            `array` keep their value.
        seed: Whole number that determines the random values. The same seed
            always gives the same values.
    """
    arrays = array_values(expr)
    for a, k in zip(arrays, jax.random.split(jax.random.key(seed), len(arrays))):
        if a.initializer is not None:
            a.value = a.initializer(k, a.value.shape)


def array_values(expr: Expr) -> list[ArrayValue]:
    """Return the distinct arrays in expr that hold a value, in a fixed order."""
    return [node for node in walk(expr) if isinstance(node, ArrayValue)]


__all__ = ["ArrayValue", "array", "array_values", "init", "traces"]
