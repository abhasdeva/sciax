import itertools
from collections.abc import Callable, Sequence
from typing import Any, NoReturn

import jax
import jax.numpy as jnp
from jax.core import Tracer
from jax.typing import ArrayLike, DTypeLike

from .expr import Array, Expr, walk

# The arrays used by each function that `jit` is tracing, innermost last, with
# the value each one had before.
traces: list[dict["ArrayValue", Any]] = []


def _reject_in_place(array: Array, other: Any) -> NoReturn:
    """Explain how to change an array, for operators such as `a -= 0.5`.

    Without this, Python would run `a = a - 0.5`, which leaves the array as it is.
    """
    raise TypeError(
        "an array is changed through its value: use a.value -= ... instead of "
        "a -= ..., or a = a - ... to make a new expression"
    )


def _join(*values: jax.Array) -> jax.Array:
    """Join the numbers of several arrays into one vector."""
    return jnp.concatenate([jnp.ravel(v) for v in values])


class ArrayValue(Array):
    """An array with a value of its own, rather than one computed from others.

    Create it with `array`. Layers such as `nn.linear` create their own for their
    weights.

    Attributes:
        initializer: Function that draws a random starting value from a JAX key
            and a shape, or None if `nn.init` should keep the current value.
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
    def value(self, value: ArrayLike | Sequence[Any]) -> None:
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
        if isinstance(new, Tracer) and not traces:
            raise RuntimeError(
                "can't set an array inside a JAX transformation; "
                "use sciax.jit instead of jax.jit"
            )
        self._value = new.astype(old.dtype)

    __iadd__ = __isub__ = __imul__ = __itruediv__ = _reject_in_place
    __ipow__ = __imatmul__ = _reject_in_place


class ArrayVector(Array):
    """The numbers of several arrays joined into one vector.

    Create it with `arrays`. It has no numbers of its own: its value is joined from
    the arrays, and setting it changes the arrays.

    Attributes:
        args: The arrays, in the order in which their numbers are joined.
    """

    def __init__(self, items: tuple[ArrayValue, ...]) -> None:
        """Join arrays that have values of their own."""
        super().__init__(_join, items)

    @property
    def value(self) -> jax.Array:
        """The current numbers of all the arrays, as one vector.

        Setting it needs a vector of the same length, and gives every array its part.
        """
        return super().value

    @value.setter
    def value(self, value: ArrayLike | Sequence[Any]) -> None:
        if isinstance(value, Expr):
            raise TypeError("can't set arrays to an expression; use its .value")
        new = jnp.asarray(value)
        sizes = [a.value.size for a in self.args]
        if new.shape != (sum(sizes),):
            raise ValueError(f"value has shape {new.shape}, expected {(sum(sizes),)}")
        parts = jnp.split(new, list(itertools.accumulate(sizes[:-1])))
        for a, part in zip(self.args, parts):
            a.value = part.reshape(a.value.shape)

    __iadd__ = __isub__ = __imul__ = __itruediv__ = _reject_in_place
    __ipow__ = __imatmul__ = _reject_in_place


def array(
    value: ArrayLike | Sequence[Any] = 0.0,
    shape: int | tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
) -> ArrayValue:
    """Create an array for data, constants, or values to fit.

    An array is a variable, and `k.value` is the value it has right now. Expressions
    such as `k**2` are not computed right away, and always use the current value.
    Change it with `k.value = 3.0` or `k.value -= 0.1`, which every expression that
    contains k follows. `k = k - 0.1` only makes a new expression. `*` is always
    elementwise; use `@` for matrix products.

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
        x = argument(shape=())
        k = array()
        model = exp(-k*x)

        X, Y = argument(0), argument(1)
        loss = mean((model(X) - Y)**2)
        grad = jit(derivative(loss, wrt=k))
        k.value -= 0.1 * grad(inputs, targets)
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


def arrays(*exprs: Expr) -> ArrayVector:
    """Join all the arrays in expressions into one vector, for fitting them together.

    The result is an array like any other, except that setting its value changes the
    arrays it consists of. `derivative` accepts it in wrt and then gives a vector of
    the same length.

    Args:
        *exprs: Expressions to search, such as a network, or the arrays themselves.

    Returns:
        A vector of the numbers of every array that was created with `array` or by a
        layer, each of them once. That includes constants created with `array`, so
        use plain numbers for constants that shouldn't be fitted.

    Raises:
        ValueError: If the expressions contain no such array.

    Example:
        params = arrays(model)
        grad = jit(derivative(loss, wrt=params))
        params.value -= 0.1 * grad(inputs, targets)

        params = arrays(a, b)            # only these two
    """
    nodes = [node for expr in exprs for node in walk(expr)]
    found = tuple(dict.fromkeys(n for n in nodes if isinstance(n, ArrayValue)))
    if not found:
        raise ValueError("there are no arrays in the expression")
    return ArrayVector(found)


__all__ = ["ArrayValue", "ArrayVector", "array", "arrays", "traces"]
