from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, overload

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .coordinates import Coordinates

# The kind of an expression, for operations whose result is of the same kind.
ExprT = TypeVar("ExprT", "Function", "Array", "Expr")
_SubclassT = TypeVar("_SubclassT", bound="Function | Array")


class Expr:
    """An operation applied to other expressions and constant values.

    Create inputs with `coordinates` and arrays with `array`, and combine them with
    operators and the functions in `sciax`. Anything that contains coordinates is
    a `Function`, and anything else is an `Array`. Construct an `Expr` directly
    only to use an operation that sciax doesn't provide. The result is a
    `Function` or an `Array` by the same rule.

    The structure of an expression never changes, but its arrays can be given new
    values. It always uses their current ones.

    Attributes:
        op: Function that computes the value from the values of args.
        args: Expressions and constant values that op is applied to. NumPy
            and JAX arrays are stored as an `Array` whose value can't be set.

    Example:
        x = coordinates()
        g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    """

    # Make NumPy arrays on the left of an operator defer to Expr.
    __array_ufunc__ = None

    @overload
    def __new__(cls: type[_SubclassT], *args: Any, **kwargs: Any) -> _SubclassT: ...
    @overload
    def __new__(cls, op: Callable[..., Any], args: tuple[Any, ...] = ()) -> Any: ...
    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        """Choose between Function and Array when Expr is constructed directly.

        Which one depends on the values in args, so the type of the result is Any.
        """
        if cls is not Expr:
            return super().__new__(cls)
        op_args = kwargs.get("args", args[1] if len(args) > 1 else ())
        is_function = any(isinstance(a, Function) for a in op_args)
        return object.__new__(Function if is_function else Array)

    def __init__(self, op: Callable[..., Any], args: tuple[Any, ...] = ()) -> None:
        """Create an expression that applies op to args."""
        if not callable(op):
            raise TypeError("op must be callable; use coordinates() for an input")
        self.op = op
        # NumPy and JAX arrays can't be hashed, so they need a node of their own.
        self.args = tuple(
            Expr(lambda value=a: value) if isinstance(a, (jax.Array, np.ndarray)) else a
            for a in args
        )
        # Stored because computing it on demand revisits shared nodes repeatedly.
        self._hash = hash((id(op), self.args))
        # Distinct coordinates this depends on, in order of appearance.
        self._variables: tuple[Coordinates, ...] = tuple(
            dict.fromkeys(v for a in args if isinstance(a, Expr) for v in a._variables)
        )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Expr):
            return NotImplemented
        return self.op is other.op and self.args == other.args

    def __hash__(self) -> int:
        return self._hash

    def _replace(self, nodes: dict[Expr, Expr]) -> Expr:
        """Rebuild with nodes replaced, given and storing the new nodes."""
        if self not in nodes:
            args = tuple(
                a._replace(nodes) if isinstance(a, Expr) else a for a in self.args
            )
            changed = any(new is not old for new, old in zip(args, self.args))
            nodes[self] = Expr(self.op, args) if changed else self
        return nodes[self]

    def _evaluate(self, values: dict[Expr, Any]) -> Any:
        """Compute the value, given and storing the values of other nodes."""
        if self not in values:
            values[self] = self.op(
                *(a._evaluate(values) if isinstance(a, Expr) else a for a in self.args)
            )
        return values[self]

    # An operation on a Function gives a Function, whatever the other operand is.
    def __getitem__(self: ExprT, idx: Any) -> ExprT:
        return Expr(lambda val: val[idx], (self,))

    def __neg__(self: ExprT) -> ExprT:
        return Expr(jnp.negative, (self,))

    @overload
    def __add__(self, other: Function) -> Function: ...
    @overload
    def __add__(self: ExprT, other: Any) -> ExprT: ...
    def __add__(self, other: Any) -> Expr:
        return Expr(jnp.add, (self, other))

    def __radd__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.add, (other, self))

    @overload
    def __mul__(self, other: Function) -> Function: ...
    @overload
    def __mul__(self: ExprT, other: Any) -> ExprT: ...
    def __mul__(self, other: Any) -> Expr:
        return Expr(jnp.multiply, (self, other))

    def __rmul__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.multiply, (other, self))

    @overload
    def __sub__(self, other: Function) -> Function: ...
    @overload
    def __sub__(self: ExprT, other: Any) -> ExprT: ...
    def __sub__(self, other: Any) -> Expr:
        return Expr(jnp.subtract, (self, other))

    def __rsub__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.subtract, (other, self))

    @overload
    def __truediv__(self, other: Function) -> Function: ...
    @overload
    def __truediv__(self: ExprT, other: Any) -> ExprT: ...
    def __truediv__(self, other: Any) -> Expr:
        return Expr(jnp.divide, (self, other))

    def __rtruediv__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.divide, (other, self))

    @overload
    def __pow__(self, other: Function) -> Function: ...
    @overload
    def __pow__(self: ExprT, other: Any) -> ExprT: ...
    def __pow__(self, other: Any) -> Expr:
        return Expr(jnp.power, (self, other))

    def __rpow__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.power, (other, self))

    @overload
    def __matmul__(self, other: Function) -> Function: ...
    @overload
    def __matmul__(self: ExprT, other: Any) -> ExprT: ...
    def __matmul__(self, other: Any) -> Expr:
        return Expr(jnp.matmul, (self, other))

    def __rmatmul__(self: ExprT, other: Any) -> ExprT:
        return Expr(jnp.matmul, (other, self))


class Function(Expr):
    """An expression that contains coordinates, which can be called."""

    def __call__(self, *args: Any) -> Any:
        """Evaluate the function, or substitute other expressions into it.

        Args:
            *args: One point, or its n separate numbers for `coordinates(n)`. Extra
                leading axes are a batch: an array of shape (100, n), or n arrays
                of shape (100,), are 100 points. The arguments can also be
                expressions. A `Function` is substituted for the coordinates and
                stands for one point.

        Returns:
            The value of the function, with any batch axes first. If any argument
            is an expression, the result is an expression too.

        Raises:
            TypeError: If the arguments don't match the shape of the coordinates.
            ValueError: If the function depends on more than one set of
                coordinates, because the arguments would be ambiguous.
        """
        variable, *others = self._variables
        if others:
            raise ValueError(
                "can't call a function that depends on more than one set of "
                "coordinates; create all inputs with one coordinates(n)"
            )
        if any(isinstance(arg, Function) for arg in args):
            return self._replace({variable: variable.substitute(*args)})

        # The result depends on these too, so they must be part of its graph.
        leaves = [n for n in walk(self) if not n.args and n is not variable]

        def evaluate(*values: Any) -> Any:
            points = variable.points(*values[: len(args)])
            known = dict(zip(leaves, values[len(args) :]))

            def at_point(point: jax.Array) -> Any:
                return self._evaluate({**known, variable: point})

            for _ in range(points.ndim - len(variable.shape)):
                at_point = jax.vmap(at_point)
            return at_point(points)

        if any(isinstance(arg, Expr) for arg in args):
            return Expr(evaluate, (*args, *leaves))
        return evaluate(*args)


class Array(Expr):
    """An expression without coordinates, which has a value but can't be called.

    It can be a single number or have any shape. Create one with `array`.
    """

    @property
    def value(self) -> jax.Array:
        """The value, computed from the current values of the arrays it uses."""
        return self._evaluate({})

    def __repr__(self) -> str:
        return f"array({self.value})"

    def __float__(self) -> float:
        return float(self.value)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.array(self.value, dtype=dtype, copy=copy)


def walk(expr: Expr) -> list[Expr]:
    """Return all unique nodes in topological order, leaves first.

    Args:
        expr: Expression to traverse.

    Returns:
        The nodes of expr, ending with expr itself.
    """
    visited = set()
    order = []
    stack = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in visited:
            continue
        if expanded:
            visited.add(id(node))
            order.append(node)
            continue
        stack.append((node, True))
        for a in reversed(node.args):
            if isinstance(a, Expr) and id(a) not in visited:
                stack.append((a, False))
    return order


__all__ = ["Array", "Expr", "ExprT", "Function", "walk"]
