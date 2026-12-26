import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax

from .array import ArrayValue, traces
from .expr import Array


class _Passed(NamedTuple):
    """The value of an `Array` on its way into compiled code."""

    value: Any


class _ReadOnlyArray(ArrayValue):
    """An array passed to a compiled function, where it can only be read."""

    @property
    def value(self) -> jax.Array:
        """The value passed by the caller."""
        return super().value

    @value.setter
    def value(self, value: Any) -> None:
        raise TypeError(
            "can't update an array passed as an argument to a compiled function; "
            "use the array directly in the function instead"
        )


class _NewArrays(Exception):
    """Raised to trace a function again after finding more arrays in it."""


def jit(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function that reads or updates arrays.

    Use this instead of `jax.jit`, which keeps using the values that arrays had
    when it compiled fn. As with `jax.jit`, Python code in fn, such as `print`,
    runs only while fn is being compiled, and can run more than once then.

    Args:
        fn: Function of arrays, which returns arrays or None. It can use any
            expression and update any array that is not one of its arguments.

    Returns:
        A compiled function with the same arguments as fn. If fn returns
        expressions such as a loss, it returns their values.

    Example:
        grad = jit(derivative(loss, wrt=params))
        for p, g in zip(params, grad(inputs, targets)):
            p.value -= 0.1 * g
    """
    # Every array that fn was found to use, extended while tracing.
    arrays: list[ArrayValue] = []

    @jax.jit
    def compiled(values: list[Any], args: Any, kwargs: Any) -> tuple[Any, list[Any]]:
        originals = {a: a._value for a in arrays}
        for a, v in zip(arrays, values):
            a._value = v
        traces.append(originals)
        try:
            args, kwargs = jax.tree.map(
                lambda a: _ReadOnlyArray(a.value) if isinstance(a, _Passed) else a,
                (args, kwargs),
                is_leaf=lambda a: isinstance(a, _Passed),
            )
            result = jax.tree.map(
                lambda r: r.value if isinstance(r, Array) else r, fn(*args, **kwargs)
            )
            # None marks arrays that fn only reads, which don't need updating.
            new_values = [
                None if a._value is v else a._value for a, v in zip(arrays, values)
            ]
        finally:
            traces.pop()
            for a, v in originals.items():
                a._value = v
        if len(originals) > len(arrays):
            arrays[:] = originals
            raise _NewArrays
        return result, new_values

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        args, kwargs = jax.tree.map(
            lambda a: _Passed(a.value) if isinstance(a, Array) else a, (args, kwargs)
        )
        while True:
            try:
                result, values = compiled([a.value for a in arrays], args, kwargs)
                break
            except _NewArrays:
                continue
        for a, v in zip(arrays, values):
            if v is not None:
                a.value = v
        return result

    return call


__all__ = ["jit"]
