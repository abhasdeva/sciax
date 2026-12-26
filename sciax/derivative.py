import functools
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp

from .coordinates import Component, Coordinates
from .expr import Array, Expr, ExprT, Function, walk
from .array import ArrayValue


@overload
def derivative(
    f: Expr, wrt: Function, mode: Literal["fwd", "rev"] = "rev"
) -> Function: ...
@overload
def derivative(f: ExprT, wrt: Expr, mode: Literal["fwd", "rev"] = "rev") -> ExprT: ...
@overload
def derivative(
    f: Expr, wrt: Sequence[Function], mode: Literal["fwd", "rev"] = "rev"
) -> list[Function]: ...
@overload
def derivative(
    f: ExprT, wrt: Sequence[Expr], mode: Literal["fwd", "rev"] = "rev"
) -> list[ExprT]: ...
@overload
def derivative(
    f: Callable[..., Any],
    wrt: ArrayValue | Sequence[ArrayValue],
    mode: Literal["fwd", "rev"] = "rev",
) -> Callable[..., Any]: ...
def derivative(
    f: Expr | Callable[..., Any],
    wrt: Expr | Sequence[Expr],
    mode: Literal["fwd", "rev"] = "rev",
) -> Any:
    """Differentiate an expression, or a Python function such as a loss.

    Everything other than wrt is held fixed.

    Args:
        f: Expression to differentiate, or a Python function that returns an
            array, such as `lambda X, Y: mean((model(X) - Y)**2)`. The function
            doesn't need wrt as an argument.
        wrt: What to differentiate with respect to, or a sequence of these.
            For an expression, coordinates give the gradient, one of their
            components gives that partial derivative, and any other subexpression
            is treated as an independent variable. For a Python function, only
            arrays created with `array` or by a layer, such as `layer.w`, are
            allowed, and they must hold floating-point values.
        mode: Forward- or reverse-mode differentiation. Both give the same
            result, but reverse is usually faster if f has fewer outputs than wrt
            has numbers.

    Returns:
        For an expression, the derivative as an expression, which depends on the
        same arrays. For a Python function, a Python function with the same
        arguments that returns the value of the derivative. If wrt is a sequence,
        there is a list of derivatives in the same order. The shape of each is the
        shape of f followed by the shape of wrt.

    Raises:
        TypeError: If f is a Python function and wrt contains anything other than
            floating-point arrays.
        ValueError: If f is an expression that doesn't contain an array or
            subexpression in wrt, or if f is a Python function and wrt contains
            the same array more than once.

    Example:
        x = coordinates()
        k = array(1.0)
        u = exp(-k*x)
        derivative(u, x)(2.0)

        loss = lambda X, Y: mean((u(X) - Y) ** 2)
        k.value -= 0.1 * derivative(loss, k)(X, Y)
    """
    if not isinstance(f, Expr):
        return _function_derivative(f, wrt, mode)
    if isinstance(wrt, Expr):
        return _expression_derivative(f, wrt, mode)
    return [_expression_derivative(f, w, mode) for w in wrt]


def _expression_derivative(expr: Expr, wrt: Expr, mode: Literal["fwd", "rev"]) -> Expr:
    """Return the derivative of an expression as an expression."""
    target = wrt.coordinates if isinstance(wrt, Component) else wrt
    nodes = walk(expr)
    if not isinstance(target, Coordinates) and target not in nodes:
        raise ValueError("wrt doesn't appear in the expression")
    leaves = [n for n in nodes if isinstance(n, (Coordinates, ArrayValue))]
    args = (target, *(n for n in leaves if n is not target))

    def evaluate(*values: Any) -> Any:
        return expr._evaluate(dict(zip(args, values, strict=True)))

    jacobian = (jax.jacfwd if mode == "fwd" else jax.jacrev)(evaluate)
    if isinstance(wrt, Component):
        return Expr(lambda *values: jacobian(*values)[..., wrt.index], args)
    return Expr(jacobian, args)


def _function_derivative(
    fn: Callable[..., Any], wrt: Expr | Sequence[Expr], mode: Literal["fwd", "rev"]
) -> Callable[..., Any]:
    """Return a function that computes the derivative of fn at its arguments."""
    arrays: list[ArrayValue] = []
    for a in [wrt] if isinstance(wrt, Expr) else wrt:
        if not isinstance(a, ArrayValue):
            raise TypeError(
                "a Python function can only be differentiated with respect to "
                f"arrays that have their own value, got {type(a).__name__}"
            )
        if not jnp.issubdtype(a.value.dtype, jnp.floating):
            raise TypeError(f"can't differentiate with respect to {a.value.dtype}")
        arrays.append(a)
    if len(set(arrays)) < len(arrays):
        raise ValueError("wrt contains the same array more than once")

    @functools.wraps(fn)
    def evaluate_derivative(*args: Any, **kwargs: Any) -> Any:
        values = [a.value for a in arrays]

        def evaluate(new_values: list[Any]) -> Any:
            for a, v in zip(arrays, new_values):
                a._value = v
            result = fn(*args, **kwargs)
            return result.value if isinstance(result, Array) else result

        try:
            jacobian = (jax.jacfwd if mode == "fwd" else jax.jacrev)(evaluate)
            derivatives = jacobian(values)
        finally:
            for a, v in zip(arrays, values):
                a._value = v
        return derivatives[0] if isinstance(wrt, Expr) else derivatives

    return evaluate_derivative


__all__ = ["derivative"]
