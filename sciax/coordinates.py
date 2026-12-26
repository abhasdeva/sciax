from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp

from .expr import Expr, Function


class Coordinates(Function):
    """An input: the identity function, whose value is the point it is given.

    Create it with `coordinates`. Unpacking or indexing the coordinates of R^n
    gives coordinate functions, each of which picks one number out of the point.

    Attributes:
        shape: Array shape of the point.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Create an input whose points are arrays of the given shape."""
        # op belongs to this instance, so coordinates are equal only to themselves.
        super().__init__(self._point)
        self.shape = shape
        self._variables = (self,)
        self._components = tuple(
            Component(self, i) for i in range(shape[0] if len(shape) == 1 else 0)
        )

    def __iter__(self) -> Iterator["Component"]:
        if len(self.shape) != 1:
            raise TypeError(f"can't unpack a point of shape {self.shape}")
        return iter(self._components)

    def __getitem__(self, idx: Any) -> "Component":
        if len(self.shape) != 1:
            raise TypeError(f"can't index a point of shape {self.shape}")
        if isinstance(idx, int):
            return self._components[idx]
        return Component(self, idx)

    def points(self, *args: Any) -> jax.Array:
        """Turn call arguments into one array of points.

        Args:
            *args: An array of points, or the separate numbers of points in R^n,
                which are broadcast against each other.

        Returns:
            A floating-point array of shape `(*batch, *shape)`. Integers are
            converted so that the result can be differentiated.

        Raises:
            TypeError: If the arguments don't match `shape`.
        """
        values = [jnp.asarray(arg) for arg in args]
        shapes = [v.shape for v in values]
        batch_ndim = values[0].ndim - len(self.shape) if len(values) == 1 else -1
        if batch_ndim >= 0 and values[0].shape[batch_ndim:] == self.shape:
            points = values[0]
        elif self.shape == (len(values),):
            points = jnp.stack(jnp.broadcast_arrays(*values), axis=-1)
        else:
            raise TypeError(
                f"expected points of shape {self.shape} or their separate numbers, "
                f"got arguments of shape {shapes}"
            )
        return points.astype(jnp.result_type(points, float))

    def substitute(self, *args: Any) -> Expr:
        """Turn call arguments into an expression for one point.

        Args:
            *args: One expression for the whole point, or its separate numbers,
                at least one of which is an expression.

        Returns:
            An expression to use in place of these coordinates.

        Raises:
            TypeError: If the number of arguments doesn't match `shape`.
        """
        if self.shape == (len(args),):
            return Expr(self.op, args)
        if len(args) != 1:
            raise TypeError(
                f"expected one point of shape {self.shape} or its separate numbers, "
                f"got {len(args)} arguments"
            )
        return args[0]

    def _point(self, *args: Any) -> jax.Array:
        """Turn the values of substituted arguments into exactly one point."""
        point = self.points(*args)
        if point.shape != self.shape:
            raise TypeError(
                f"expected one point of shape {self.shape} after substitution, "
                f"got shape {point.shape}"
            )
        return point


class Component(Function):
    """One coordinate function of a point in R^n, or several of them.

    Attributes:
        coordinates: The point this is taken from.
        index: Position, or positions, within the point.
    """

    def __init__(self, coordinates: Coordinates, index: Any) -> None:
        """Create the function that picks `index` out of `coordinates`."""
        super().__init__(lambda value: value[index], (coordinates,))
        self.coordinates = coordinates
        self.index = index


def coordinates(size: int | None = None) -> Coordinates:
    """Create the coordinates of a point in R^size, or of a single number.

    Expressions built from the result are functions of the whole point, even if
    they use only some of its components. Calling them accepts one point or a
    batch, and derivatives are always taken for each point separately.

    Args:
        size: Number of coordinates. If omitted, the point is a single number,
            unlike `coordinates(1)`, which is an array of length 1.

    Returns:
        The identity function on the point. Unpack it to get one coordinate
        function per number.

    Raises:
        ValueError: If size is less than 1.

    Example:
        p = coordinates(2)
        x, t = p                         # x is p[0] and t is p[1]
        f = x*t + sin(x)
        f(3.0, 5.0)                      # same as f(jnp.array([3.0, 5.0]))
        f(points)                        # points has shape (100, 2)
        f(x, 0.0)                        # expression with t replaced by 0
        derivative(f, x)                 # partial derivative
        derivative(f, p)                 # gradient
    """
    if size is not None and size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    return Coordinates(() if size is None else (size,))


__all__ = ["Component", "Coordinates", "coordinates"]
