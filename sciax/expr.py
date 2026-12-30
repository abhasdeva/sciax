from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, TypeVar, overload

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .argument import AllPoints, Argument

# The kind of an expression, for operations whose result is of the same kind.
ExprT = TypeVar("ExprT", "Function", "Array", "Expr")
_SubclassT = TypeVar("_SubclassT", bound="Function | Array")


class Expr:
    """An operation applied to other expressions and constant values.

    Create the arguments of a function with `argument` and arrays with `array`,
    and combine them with operators and the functions in `sciax`. Anything that
    contains arguments is a `Function`, and anything else is an `Array`. Construct
    an `Expr` directly only to use an operation that Sciax doesn't provide. The
    result is a `Function` or an `Array` by the same rule.

    The structure of an expression never changes, but its arrays can be given new
    values. It always uses their current ones.

    Attributes:
        op: Function that computes the value from the values of args.
        args: Expressions and constant values that op is applied to. NumPy
            and JAX arrays are stored as an `Array` whose value can't be set.

    Example:
        x = argument()
        g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    """

    # Make NumPy arrays on the left of an operator defer to Expr.
    __array_ufunc__ = None
    # Otherwise Python would loop over expr[0], expr[1], ... without ever stopping.
    __iter__ = None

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
        """Create an expression that applies op to args.

        Raises:
            TypeError: If op is not callable.
            ValueError: If args contain different arguments with the same position.
        """
        if not callable(op):
            raise TypeError("op must be callable; use argument(0) for an input")
        self.op = op
        # NumPy and JAX arrays can't be hashed, so they need a node of their own.
        self.args = tuple(
            Expr(lambda value=a: value) if isinstance(a, (jax.Array, np.ndarray)) else a
            for a in args
        )
        # Stored because computing it on demand revisits shared nodes repeatedly.
        self._hash = hash((id(op), self.args))
        # Distinct arguments this depends on, in order of appearance.
        self._variables: tuple[Argument | AllPoints, ...] = tuple(
            dict.fromkeys(v for a in args if isinstance(a, Expr) for v in a._variables)
        )
        # One point and all points of the same argument can be used together.
        arguments = dict.fromkeys(
            v if v.shape is not None else v.argument for v in self._variables
        )
        positions = [a.position for a in arguments]
        if len(set(positions)) < len(positions):
            raise ValueError(
                "an expression can't contain different arguments with the same "
                f"position, got positions {positions}; create each argument once, and "
                "combine separate functions with f(x) + g(x)"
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
    """An expression that contains arguments, which can be called."""

    def __call__(self, *args: Any) -> Any:
        """Compute the value of the function, or substitute functions into it.

        Args:
            *args: One value for each position up to the last one the function
                contains. Extra leading axes are a batch of points, and the batches of
                all arguments are broadcast against each other. If any value is a
                `Function`, the values are substituted for the arguments instead. The
                value of that function can have extra leading axes too.

        Returns:
            The value of the function as numbers, with any batch axes first. A sum or
            mean over the points has one value for the whole batch. If any value is a
            `Function`, a new function that contains it.

        Raises:
            TypeError: If the number of values is wrong, or a value doesn't match
                the shape of its argument.
            ValueError: If the batches of different arguments don't fit together.
        """
        count = max(v.position for v in self._variables) + 1
        if len(args) != count:
            raise TypeError(f"expected {count} values, got {len(args)}")
        inputs: dict[Argument | AllPoints, Any] = {}
        has_batch = False
        for v in self._variables:
            a = args[v.position]
            if isinstance(a, Function):
                if v.shape is None:
                    a = a._at_all_points()
                elif v.batch(a._point_shape()):
                    # A single value of a contains several points for this argument.
                    has_batch = True
            inputs[v] = a
        is_function = any(isinstance(a, Function) for a in inputs.values())
        if is_function and not has_batch:
            return self._replace(
                {
                    v: a if isinstance(a, Expr) else Expr(v.op, (a,))
                    for v, a in inputs.items()
                }
            )

        # These are computed for one point at a time, and AllPoints for the whole batch.
        single = [v for v in inputs if v.shape is not None]
        # The result depends on these too, so they must be part of its graph.
        leaves = [n for n in walk(self) if not n.args and n not in inputs]

        def evaluate(*values: Any) -> Any:
            known: dict[Expr, Any] = dict(zip((*inputs, *leaves), values))
            known.update({v: v.points(known[v]) for v in inputs})
            batch = jnp.broadcast_shapes(*(v.batch(known[v].shape) for v in single))

            def at_point(*values: jax.Array) -> Any:
                return self._evaluate({**known, **dict(zip(single, values))})

            # Go through one batch axis at a time. A value that stays the same along it is
            # held fixed instead of copied, so that everything that depends only on such
            # values is computed once, as in a table of all x and all t.
            points = [
                known[v][(None,) * (len(batch) + len(v.shape) - known[v].ndim)]
                for v in single
            ]
            for axis in reversed(range(len(batch))):
                fixed = [p.shape[axis] != batch[axis] for p in points]
                points = [p.squeeze(axis) if f else p for p, f in zip(points, fixed)]
                at_point = jax.vmap(at_point, [None if f else 0 for f in fixed])
            return at_point(*points)

        if is_function:
            return Expr(evaluate, (*inputs.values(), *leaves))
        return evaluate(
            *(a.value if isinstance(a, Array) else a for a in inputs.values())
        )

    @property
    def _uses_single_points(self) -> bool:
        """Whether there is a value for each point, and not only one for all of them."""
        return any(v.shape is not None for v in self._variables)

    def _point_shape(self) -> tuple[int, ...]:
        """Return the shape of the value for one point, without computing the value."""
        dtype = jnp.result_type(float)
        # The shape doesn't depend on how many points a sum or mean goes over.
        points = [
            jax.ShapeDtypeStruct(
                v.shape if v.shape is not None else (1, *v.argument.shape), dtype
            )
            for v in self._variables
        ]

        def evaluate(*points: jax.Array) -> jax.Array:
            return self._evaluate(dict(zip(self._variables, points)))

        return jax.eval_shape(evaluate, *points).shape

    def _at_all_points(self) -> Function:
        """Return the values at all the points passed, with the batch axes first."""
        if not self._uses_single_points:
            return self
        points: list[Any] = [None] * (max(v.position for v in self._variables) + 1)
        for v in self._variables:
            points[v.position] = v if v.shape is None else v._all_points
        return self(*points)


class Array(Expr):
    """An expression without arguments, which has a value but can't be called.

    It can be a single number or have any shape. Create one with `array`.
    """

    @property
    def value(self) -> jax.Array:
        """The value, computed from the current values of the arrays it uses."""
        return self._evaluate({})

    def __iter__(self) -> Iterator[Array]:
        """Loop over the first axis, giving the same expressions as indexing."""
        return iter([self[i] for i in range(len(self.value))])

    def __repr__(self) -> str:
        return f"array({self.value})"

    def __str__(self) -> str:
        return str(self.value)

    def __format__(self, spec: str) -> str:
        return format(self.value, spec)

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
        stack.extend((a, False) for a in reversed(node.args) if isinstance(a, Expr))
    return order


__all__ = ["Array", "Expr", "ExprT", "Function", "walk"]
