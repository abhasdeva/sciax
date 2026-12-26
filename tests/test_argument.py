"""Creating arguments, and calling and combining functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import Expr, argument, array, cos, derivative, exp, mean, sin


def test_call_with_numbers():
    """A function gives the value of its formula, also for whole numbers."""
    x, t = argument(0, shape=()), argument(1, shape=())
    u = x * t + sin(x)
    assert_allclose(u(3.0, 5.0), 15 + np.sin(3), rtol=1e-6)
    assert_allclose(u(3, 5), 15 + np.sin(3), rtol=1e-6)


@pytest.mark.parametrize("convert", [list, np.array, jnp.array, array])
def test_batch(convert):
    """Lists and arrays are several points, and the function is computed at each one.

    The result is always plain numbers, whatever type the data has. A single number is
    combined with every point.
    """
    x, t = argument(0, shape=()), argument(1, shape=())
    u = x * t + sin(x)
    xs, ts = np.array([1.0, 3.0]), np.array([2.0, 5.0])
    result = u(convert(xs), convert(ts))
    assert isinstance(result, jax.Array)
    assert_allclose(result, xs * ts + np.sin(xs), rtol=1e-6)
    assert_allclose(u(convert(xs), 2.0), xs * 2 + np.sin(xs), rtol=1e-6)


def test_batches_are_broadcast():
    """Batches of shapes (4, 1) and (3,) combine to a 4x3 table, as in NumPy."""
    x, t = argument(0, shape=()), argument(1, shape=())
    result = (x * t)(np.ones((4, 1)), np.arange(3.0))
    assert_allclose(result, np.tile(np.arange(3.0), (4, 1)))


def test_point():
    """With `shape=2`, the input is a point that can be unpacked or indexed."""
    p = argument(shape=2)
    x, t = p
    assert_allclose((x * t)([3.0, 5.0]), 15)
    assert_allclose((p[0] * p[1])([[3.0, 5.0], [1.0, 2.0]]), [15, 2])


def test_whole_array_has_no_batch():
    """Without a shape, the input is one array.

    `mean` then averages all of its numbers, and `X[0]` is the first row, not the first
    number of every point.
    """
    X = argument()
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert_allclose(mean(X**2)(data), 7.5)
    assert_allclose(X[0](data), [1, 2])


def test_whole_array_keeps_whole_numbers():
    """Whole numbers aren't converted, so that they can be used as labels or indices."""
    assert jnp.issubdtype(argument()(jnp.array([1, 2])).dtype, jnp.integer)


def test_skipped_position_still_takes_a_value():
    """A function that only contains the second input still takes two values.

    The first one is ignored, so it can be None.
    """
    t = argument(1, shape=())
    assert_allclose((t**2)(None, 3.0), 9)
    with pytest.raises(TypeError, match="expected 2 values, got 1"):
        (t**2)(3.0)


def test_wrong_calls():
    """The wrong number of values, or a point of the wrong size, gives a clear error."""
    p = argument(shape=2)
    with pytest.raises(TypeError, match="expected 1 values, got 2"):
        p(1.0, 2.0)
    with pytest.raises(TypeError, match="must be points of shape"):
        p([1.0, 2.0, 3.0])


def test_same_position_twice():
    """An expression can't contain two different inputs with the same position.

    Without this check, writing `argument(0)` twice by mistake would give wrong results.
    """
    with pytest.raises(ValueError, match="same position"):
        _ = argument(0) - argument(0)
    with pytest.raises(ValueError, match="same position"):
        _ = argument(0, shape=2)[0] + argument(0)
    with pytest.raises(ValueError, match="same position"):
        derivative(sin(argument()), argument())


def test_invalid_arguments():
    """Positions can't be negative, and sizes can't be zero."""
    with pytest.raises(ValueError, match="position"):
        argument(-1)
    with pytest.raises(ValueError, match="sizes"):
        argument(shape=0)


def test_unpacking_and_indexing_errors():
    """Only points can be unpacked, and a single number can't be indexed."""
    for whole_or_number in (argument(), argument(shape=())):
        with pytest.raises(TypeError, match="can't unpack"):
            iter(whole_or_number)
    with pytest.raises(TypeError, match="can't index"):
        argument(shape=())[0]


def test_functions_are_not_iterable():
    """Looping over a function gives an error.

    Python would otherwise ask for f[0], f[1], ... and never stop.
    """
    with pytest.raises(TypeError, match="not iterable"):
        iter(sin(argument()))


def test_replace_an_input():
    """Passing a function in a call replaces an input and gives a new function.

    This covers replacing the second input, replacing the first one, and swapping both.
    """
    x, t = argument(0, shape=()), argument(1, shape=())
    u = x * t + sin(x)
    assert_allclose(u(x, 0.0)(3.0), np.sin(3), rtol=1e-6)
    assert_allclose(u(2.0, argument(shape=()))(5.0), 10 + np.sin(2), rtol=1e-6)
    assert_allclose(u(t, x)(3.0, 5.0), 15 + np.sin(5), rtol=1e-6)


def test_combine_separate_functions():
    """Functions with their own inputs can be added if both get the same one."""
    f, g = sin(argument(shape=())), cos(argument(shape=()))
    x = argument(shape=())
    assert_allclose((f(x) + g(x))(1.0), np.sin(1) + np.cos(1), rtol=1e-6)


def test_function_of_a_point_applied_to_a_dataset():
    """`product(X)` applies a function of one point to every point of a dataset.

    This is how models are used in losses. The products are 2 and 12, the targets 2 and
    10, so the mean squared error is (0 + 4) / 2.
    """
    p = argument(shape=2)
    product = p[0] * p[1]
    X, Y = argument(0), argument(1)
    loss = mean((product(X) - Y) ** 2)
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert_allclose(loss(data, np.array([2.0, 10.0])), 2)


def test_replaced_value_must_be_one_point():
    """A batch can't take the place of an input that stands for one number."""
    x, t = argument(0, shape=()), argument(1, shape=())
    with pytest.raises(TypeError, match="expected one point"):
        (x * t)(x, np.array([1.0, 2.0]))(1.0)


def test_own_operation():
    """`Expr` turns any JAX function into an operation, and rejects anything else."""
    x = argument(shape=())
    g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    assert_allclose((g[0] + exp(g[1]))(2.0), 2 + np.exp(4), rtol=1e-6)
    with pytest.raises(TypeError, match="callable"):
        Expr(5)  # pyright: ignore[reportArgumentType]


def test_equality():
    """Equal formulas of the same input are equal, but every input is different."""
    x = argument(shape=())
    assert sin(x) == sin(x)
    assert sin(x) != cos(x)
    assert argument() != argument()


def test_shared_parts_are_computed_once():
    """A part that is used several times is computed only once.

    Here every step uses the previous result twice. Computing both separately would take
    2**60 steps, and the test would never finish.
    """
    x = argument(shape=())
    total = x
    for _ in range(60):
        total = total + total
    assert_allclose(total(1.0), 2.0**60)
