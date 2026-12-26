from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp

from .expr import Function


class Argument(Function):
    """One argument of a function, whose value is whatever is passed for it.

    Create it with `argument`. If its shape is (n,), unpacking or indexing it gives
    coordinate functions, each of which picks one number out of the point.

    Attributes:
        position: Position among the arguments of a function, starting at 0.
        shape: Array shape of one point, or None if the argument is a whole array
            of any shape.
    """

    def __init__(self, position: int, shape: tuple[int, ...] | None) -> None:
        """Create the argument at a position."""
        # op belongs to this instance, so arguments are equal only to themselves.
        super().__init__(self._point)
        self.position = position
        self.shape = shape
        self._variables = (self,)
        size = shape[0] if shape is not None and len(shape) == 1 else 0
        self._components = tuple(Component(self, i) for i in range(size))

    def __iter__(self) -> Iterator["Component"]:
        if not self._components:
            raise TypeError(f"can't unpack an argument of shape {self.shape}")
        return iter(self._components)

    def __getitem__(self, idx: Any) -> Function:
        if self.shape == ():
            raise TypeError("can't index an argument that is a single number")
        if not self._components:
            return super().__getitem__(idx)
        if isinstance(idx, int):
            return self._components[idx]
        return Component(self, idx)

    def points(self, value: Any) -> jax.Array:
        """Turn the value passed for this argument into an array of points.

        Args:
            value: One point, or a batch of points with extra leading axes. If
                `shape` is None, an array of any shape.

        Returns:
            An array of shape `(*batch, *shape)`. Integers are converted to
            floating-point numbers so that the result can be differentiated. If
            `shape` is None, the array is returned unchanged.

        Raises:
            TypeError: If the value doesn't match `shape`.
        """
        points = jnp.asarray(value)
        if self.shape is None:
            return points
        batch_ndim = points.ndim - len(self.shape)
        if batch_ndim < 0 or points.shape[batch_ndim:] != self.shape:
            raise TypeError(
                f"argument {self.position} must be points of shape {self.shape}, "
                f"got an array of shape {points.shape}"
            )
        return points.astype(jnp.result_type(points, float))

    def _point(self, value: Any) -> jax.Array:
        """Check a value that was substituted for this argument."""
        point = self.points(value)
        if point.shape != self.shape:
            raise TypeError(
                f"expected one point of shape {self.shape} after substitution, "
                f"got shape {point.shape}"
            )
        return point


class Component(Function):
    """One coordinate function of a point in R^n, or several of them.

    Attributes:
        argument: The point this is taken from.
        index: Position, or positions, within the point.
    """

    def __init__(self, argument: Argument, index: Any) -> None:
        """Create the function that picks `index` out of `argument`."""
        super().__init__(lambda value: value[index], (argument,))
        self.argument = argument
        self.index = index


def argument(
    position: int = 0, shape: int | tuple[int, ...] | None = None
) -> Argument:
    """Create the argument at a position of a function.

    Expressions built from arguments are functions, which are called with one value
    for each position. Every call creates a new argument, and an expression can't
    contain two arguments with the same position. To combine functions that were
    defined separately, call them with the same argument first: `f(x) + g(x)`.

    Args:
        position: Position among the arguments, starting at 0, which is the default
            for functions of one argument. A function that contains only the
            argument at position 1 still takes two arguments.
        shape: Shape of one point, where a whole number n means a point in R^n and
            `()` means a single number. Extra leading axes of the value passed are
            then a batch, and the function and its derivatives are computed for
            each point separately. By default, the argument is a whole array of any
            shape, such as a dataset, and has no batch.

    Returns:
        The argument, which is itself a function. If its shape is (n,), unpack it to
        get one coordinate function per number.

    Raises:
        ValueError: If position is negative or a size in shape is less than 1.

    Example:
        p = argument(shape=2)            # the only argument, a point in R^2
        f = p[0] * p[1]
        f([3.0, 5.0])

        x = argument(0, shape=())
        t = argument(1, shape=())
        u = x*t + sin(x)
        u(3.0, 5.0)
        u(xs, 5.0)                       # xs has shape (100,)
        u(x, 0.0)                        # function of x, with t replaced by 0
        derivative(u, wrt=x)(xs, 5.0)    # partial derivative at each point

        X = argument(0)
        Y = argument(1)
        loss = mean((model(X) - Y)**2)
        loss(inputs, targets)
    """
    if position < 0:
        raise ValueError(f"position must be at least 0, got {position}")
    if shape is not None:
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if any(size < 1 for size in shape):
            raise ValueError(f"sizes must be at least 1, got shape {shape}")
    return Argument(position, shape)


__all__ = ["Argument", "Component", "argument"]
