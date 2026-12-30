from collections.abc import Callable
from typing import Any, Protocol, overload

import jax.numpy as jnp
from jax.typing import ArrayLike

from .expr import Array, Expr, ExprT, Function


class _Unary(Protocol):
    """Type of a function of one expression or constant value."""

    @overload
    def __call__(self, expr: ExprT, /) -> ExprT: ...
    @overload
    def __call__(self, expr: ArrayLike, /) -> Array: ...


class _Binary(Protocol):
    """Type of a function of two expressions or constant values."""

    @overload
    def __call__(self, expr1: Function, expr2: Any, /) -> Function: ...
    @overload
    def __call__(self, expr1: Any, expr2: Function, /) -> Function: ...
    @overload
    def __call__(
        self, expr1: Array | ArrayLike, expr2: Array | ArrayLike, /
    ) -> Array: ...
    @overload
    def __call__(self, expr1: Any, expr2: Any, /) -> Expr: ...


def _wrap_unary(op: Callable[..., Any]) -> _Unary:
    def apply(expr: Any) -> Any:
        return Expr(op, (expr,))

    return apply


def _wrap_binary(op: Callable[..., Any]) -> _Binary:
    def apply(expr1: Any, expr2: Any) -> Any:
        return Expr(op, (expr1, expr2))

    return apply


def _reduce(op: Callable[..., Any], expr: Any, axis: int | None) -> Any:
    """Apply `jnp.sum` or `jnp.mean` within each point, or over the points."""
    # A sum over the points has no points left, and is treated like an array.
    if isinstance(expr, Function) and expr._uses_single_points:
        ndim = len(expr._point_shape())
        if axis is None:
            over_points = ndim == 0
        elif -ndim - 1 <= axis <= ndim:
            # Axis 0 goes over the points, so the axes of one point start at 1.
            axis = axis % (ndim + 1) - 1
            over_points = axis == -1
        else:
            raise ValueError(
                f"axis {axis} is out of range; axis 0 goes over the points, and the "
                f"value for one point has {ndim} axes"
            )
        if over_points:
            # The number of batch axes is only known when the points are passed.
            return Expr(
                lambda values: op(values, tuple(range(values.ndim - ndim))),
                (expr._at_all_points(),),
            )
    return Expr(op, (expr, axis))


# Trigonometric functions
sin = _wrap_unary(jnp.sin)
cos = _wrap_unary(jnp.cos)
tan = _wrap_unary(jnp.tan)

# Inverse trigonometric functions
asin = _wrap_unary(jnp.arcsin)
acos = _wrap_unary(jnp.arccos)
atan = _wrap_unary(jnp.arctan)

# Hyperbolic functions
sinh = _wrap_unary(jnp.sinh)
cosh = _wrap_unary(jnp.cosh)
tanh = _wrap_unary(jnp.tanh)

# Inverse hyperbolic functions
asinh = _wrap_unary(jnp.arcsinh)
acosh = _wrap_unary(jnp.arccosh)
atanh = _wrap_unary(jnp.arctanh)

# Exponential and logarithmic functions
exp = _wrap_unary(jnp.exp)
exp2 = _wrap_unary(jnp.exp2)
expm1 = _wrap_unary(jnp.expm1)
log = _wrap_unary(jnp.log)
log2 = _wrap_unary(jnp.log2)
log10 = _wrap_unary(jnp.log10)
log1p = _wrap_unary(jnp.log1p)
sqrt = _wrap_unary(jnp.sqrt)

# Absolute value, sign, and rounding functions
abs = _wrap_unary(jnp.abs)
sign = _wrap_unary(jnp.sign)
ceil = _wrap_unary(jnp.ceil)
floor = _wrap_unary(jnp.floor)
round = _wrap_unary(jnp.round)

# Binary functions
atan2 = _wrap_binary(jnp.arctan2)
maximum = _wrap_binary(jnp.maximum)
minimum = _wrap_binary(jnp.minimum)
power = _wrap_binary(jnp.power)


# Reduction functions
@overload
def sum(expr: ExprT, axis: int | None = None) -> ExprT: ...
@overload
def sum(expr: ArrayLike, axis: int | None = None) -> Array: ...
def sum(expr: Any, axis: int | None = None) -> Any:
    """Add up the numbers of each point, or a single number over all points.

    If the value of a function for one point has several numbers, these are added up,
    which gives one number for each point. If it is a single number, it is added up over
    all the points passed, which gives one number in total. `sum(sum(p**2))` therefore
    adds up everything.

    Args:
        expr: A function, or an array, whose numbers are all added up.
        axis: Axis to add up instead. For a function, axis 0 goes over the points, and
            the next axes are those of the value for one point. This is the order of the
            axes in the result of a call with several points.

    Returns:
        A function or an array, like expr. A sum over the points can be used together
        with single points, as in `x / sum(x)`.

    Raises:
        ValueError: If axis is out of range for a function.

    Example:
        p = argument(shape=2)
        points = [[1, 2], [3, 4]]
        sum(p**2)(points)                # [5, 25], one number for each point
        sum(p[0])(points)                # 4, over all points
        sum(p, axis=0)(points)           # [4, 6], over all points
    """
    return _reduce(jnp.sum, expr, axis)


@overload
def mean(expr: ExprT, axis: int | None = None) -> ExprT: ...
@overload
def mean(expr: ArrayLike, axis: int | None = None) -> Array: ...
def mean(expr: Any, axis: int | None = None) -> Any:
    """Average the numbers of each point, or a single number over all points.

    It combines the same numbers as `sum`: those of the value for one point if there are
    several, and otherwise the numbers of all the points passed.

    Args:
        expr: A function, or an array, whose numbers are all averaged.
        axis: Axis to average instead. For a function, axis 0 goes over the points, and
            the next axes are those of the value for one point.

    Returns:
        A function or an array, like expr. A mean over the points can be used together
        with single points, as in `x - mean(x)`.

    Raises:
        ValueError: If axis is out of range for a function.

    Example:
        loss = mean((model - y)**2)              # the model gives a single number
        loss = mean(sum((model - y)**2))         # the model gives several numbers
        normalized = h - mean(h, axis=0)         # a separate mean for each number in h
    """
    return _reduce(jnp.mean, expr, axis)


__all__ = [
    "abs",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "ceil",
    "cos",
    "cosh",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "log",
    "log1p",
    "log2",
    "log10",
    "maximum",
    "mean",
    "minimum",
    "power",
    "round",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "sum",
    "tan",
    "tanh",
]
