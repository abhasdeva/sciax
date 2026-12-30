import itertools
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from .argument import AllPoints, Argument, Component
from .array import ArrayValue, ArrayVector
from .expr import Expr, ExprT, Function, walk


@overload
def derivative(
    f: Expr, wrt: Function | Sequence[Function], mode: Literal["fwd", "rev"] = "rev"
) -> Function: ...
@overload
def derivative(
    f: ExprT, wrt: Expr | Sequence[Expr], mode: Literal["fwd", "rev"] = "rev"
) -> ExprT: ...
def derivative(
    f: Expr,
    wrt: Expr | Sequence[Expr],
    mode: Literal["fwd", "rev"] = "rev",
) -> Any:
    """Differentiate an expression.

    Everything other than wrt is held fixed.

    Args:
        f: Expression to differentiate, such as a function or a loss.
        wrt: What to differentiate with respect to, or a sequence of these. An
            argument of the function gives the gradient, and one of its components
            gives that partial derivative. For a sum or mean over the points, such as
            a loss, this is the derivative with respect to every point passed. An
            array gives the derivative with respect to its value, which must be
            floating-point, and `arrays` gives one for all the numbers it joins. Any
            other subexpression is treated as an independent variable, unless it is
            inside a sum or mean over the points.
        mode: Forward- or reverse-mode differentiation. Both give the same
            result, but reverse is usually faster if f has fewer outputs than wrt
            has numbers.

    Returns:
        The derivative, which is a function with the same arguments as f, or an
        array if f and wrt contain no arguments. It uses the current values of the
        arrays in f. Its value has the shape of f followed by the shape of wrt. If
        wrt is a sequence, its value is a list of these in the same order, computed
        together.

    Raises:
        TypeError: If f is not an expression, or wrt contains an array of integers.
        ValueError: If f doesn't contain an array or subexpression in wrt, or wrt
            contains a different argument with the same position as one in f. Also if f
            uses an argument in wrt both for single points and in a sum or mean over the
            points, as `x - mean(x)` does.

    Example:
        x = argument(0)
        y = argument(1)
        k = array(1.0)
        u = exp(-k*x)
        derivative(u, wrt=x)(2.0)

        loss = mean((u - y)**2)
        k.value -= 0.1 * derivative(loss, wrt=k)(inputs, targets)
    """
    if not isinstance(f, Expr):
        raise TypeError(
            f"derivative needs an expression, got {type(f).__name__}; "
            "use argument(0), argument(1), ... for the inputs of a function"
        )
    selected = [wrt] if isinstance(wrt, Expr) else list(wrt)
    # Whether f has one value for all points, such as a loss.
    is_total = isinstance(f, Function) and not f._uses_single_points
    # What to differentiate with respect to first, to get the result for each wrt.
    sources: list[tuple[Expr, ...]] = []
    for w in selected:
        if isinstance(w, ArrayVector):
            sources.append(w.args)
            continue
        source = w.argument if isinstance(w, Component) else w
        if isinstance(source, Argument):
            in_total = source._all_points in f._variables
            if in_total and source in f._variables:
                raise ValueError(
                    "the derivative with respect to a point is ambiguous, because the "
                    "function also contains a sum or mean over all points"
                )
            if in_total or is_total:
                source = source._all_points
        sources.append((source,))
    targets = list(dict.fromkeys(itertools.chain(*sources)))
    nodes = walk(f)
    for target in targets:
        if not isinstance(target, (Argument, AllPoints)) and target not in nodes:
            message = "wrt doesn't appear in the expression"
            if isinstance(target, Function):
                message += ", at least not outside of a sum or mean over the points"
            raise ValueError(message)
        if isinstance(target, ArrayValue) and not jnp.issubdtype(
            target.value.dtype, jnp.floating
        ):
            raise TypeError(f"can't differentiate with respect to {target.value.dtype}")

    leaves = dict.fromkeys(
        n
        for n in (*targets, *nodes)
        if isinstance(n, (Argument, AllPoints, ArrayValue))
    )
    # Leaves don't depend on each other, so they share one computation. Other
    # subexpressions may contain another target and need one each.
    others = [t for t in targets if t not in leaves]
    groups = [[t for t in targets if t in leaves], *([t] for t in others)]
    args = (*leaves, *others)

    def evaluate_derivative(*values: Any) -> Any:
        known = dict(zip(args, values, strict=True))
        fixed = {n: known[n] for n in leaves}

        def differentiate(group: list[Expr]) -> list[Any]:
            def evaluate(new: list[Any]) -> Any:
                return f._evaluate({**fixed, **dict(zip(group, new))})

            # Whole numbers can't be differentiated.
            point = jax.tree.map(
                lambda v: jnp.asarray(v, jnp.result_type(v, float)),
                [known[t] for t in group],
            )
            if mode == "fwd":
                result, value = jax.jacfwd(
                    lambda new: (evaluate(new),) * 2, has_aux=True
                )(point)
            else:
                result, value = _reverse_jacobian(evaluate, point)
            # The value of f can be a list too, if it is a derivative itself.
            return jax.tree.transpose(
                jax.tree.structure(value), jax.tree.structure([0] * len(group)), result
            )

        derivatives: dict[Expr, Any] = {}
        for group in filter(None, groups):
            derivatives.update(zip(group, differentiate(group)))

        def select(w: Expr, source: tuple[Expr, ...]) -> Any:
            parts = [derivatives[s] for s in source]
            if isinstance(w, Component):
                return jax.tree.map(lambda d: d[..., w.index], parts[0])
            if isinstance(w, ArrayVector):
                ndims = [jnp.ndim(known[s]) for s in source]
                return jax.tree.map(
                    lambda *ds: jnp.concatenate(
                        [
                            d.reshape(*d.shape[: d.ndim - n], -1)
                            for d, n in zip(ds, ndims)
                        ],
                        axis=-1,
                    ),
                    *parts,
                )
            return parts[0]

        results = [select(w, source) for w, source in zip(selected, sources)]
        return results[0] if isinstance(wrt, Expr) else results

    return Expr(evaluate_derivative, args)


def _reverse_jacobian(fn: Callable[[Any], Any], point: list[Any]) -> tuple[Any, Any]:
    """Return the Jacobian of fn in the same form as `jax.jacrev`, and its value.

    Unlike `jax.jacrev`, this is as fast as `jax.grad` if the value is one number.
    """
    value, pullback = jax.vjp(fn, point)
    if isinstance(value, jax.Array) and value.shape == ():
        return pullback(jnp.ones_like(value))[0], value

    # One backward pass for each number in the value.
    flat, unravel = ravel_pytree(value)
    basis = jax.vmap(unravel)(jnp.eye(flat.size, dtype=flat.dtype))
    (rows,) = jax.vmap(pullback)(basis)
    outputs, structure = jax.tree.flatten(value)
    stops = itertools.accumulate(jnp.size(o) for o in outputs)
    blocks = [
        jax.tree.map(
            lambda r, o=o, stop=stop: r[stop - jnp.size(o) : stop].reshape(
                jnp.shape(o) + r.shape[1:]
            ),
            rows,
        )
        for o, stop in zip(outputs, stops)
    ]
    return jax.tree.unflatten(structure, blocks), value


__all__ = ["derivative"]
