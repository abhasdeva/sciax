"""Building expressions, and calling, combining, and printing them."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import Expr, argument, array, cos, derivative, exp, mean, sin


def make_function():
    """Return u(x, t) = x*t + sin(x) and its two inputs, each a single number."""
    x, t = argument(0), argument(1)
    return x * t + sin(x), x, t


# Calling


def test_call_with_numbers():
    """A function gives the value of its formula."""
    u, _, _ = make_function()
    assert_allclose(u(3.0, 5.0), 15 + np.sin(3), rtol=1e-6)


def test_call_with_whole_numbers():
    """Whole numbers give the same result as floating-point numbers."""
    u, _, _ = make_function()
    assert_allclose(u(3, 5), 15 + np.sin(3), rtol=1e-6)


@pytest.mark.parametrize("convert", [list, np.array, jnp.array, array])
def test_call_with_a_batch(convert):
    """Lists and arrays are several points, and the function is computed at each one.

    The result is always plain numbers, whatever type the data has.
    """
    u, _, _ = make_function()
    xs, ts = np.array([1.0, 3.0]), np.array([2.0, 5.0])
    result = u(convert(xs), convert(ts))
    assert isinstance(result, jax.Array)
    assert_allclose(result, xs * ts + np.sin(xs), rtol=1e-6)


def test_batch_with_a_single_number():
    """A single number is combined with every point of a batch."""
    u, _, _ = make_function()
    xs = np.array([1.0, 3.0])
    assert_allclose(u(xs, 2.0), xs * 2 + np.sin(xs), rtol=1e-6)


def test_batches_are_broadcast():
    """Batches of shapes (4, 1) and (3,) combine to a 4x3 table, as in NumPy."""
    x, t = argument(0), argument(1)
    result = (x * t)(np.ones((4, 1)), np.arange(3.0))
    assert_allclose(result, np.tile(np.arange(3.0), (4, 1)))


@pytest.mark.parametrize(
    "shapes",
    [
        [(3,), (3,), (3,)],  # matching values
        [(4, 1), (3,), ()],  # a table, and one number for all of it
        [(2, 1, 1), (4, 1), (3,)],  # a table with three axes
        [(2, 1, 3), (1, 4, 1), (2, 4, 3)],  # partly the same along every axis
        [(1,), (1, 1), (1,)],  # only one value along every axis
        [(0, 1), (3,), (1, 3)],  # no values at all
    ],
)
def test_batches_of_different_shapes(shapes):
    """Batches are combined by the same rules as in NumPy, also for derivatives.

    The values differ, so that mixing up two axes would change the result.
    """
    x, y, z = (argument(i) for i in range(3))
    values = [np.random.default_rng(i).normal(size=s) for i, s in enumerate(shapes)]
    a, b, c = values
    f = sin(x) * y + z
    # Adding all inputs gives the results of NumPy their full shape.
    zero = 0 * (a + b + c)
    assert_allclose(f(*values), np.sin(a) * b + c, atol=1e-6)
    assert_allclose(derivative(f, x)(*values), np.cos(a) * b + zero, atol=1e-6)
    assert_allclose(derivative(f, y)(*values), np.sin(a) + zero, atol=1e-6)


def test_table_of_points():
    """Points with several numbers can be combined with other inputs in a table."""
    x, p = argument(0), argument(1, shape=2)
    a, b = np.array([[1.0], [2.0], [3.0]]), np.array([[1.0, 5.0], [2.0, 7.0]])
    expected = a * (b[:, 0] - b[:, 1])
    assert_allclose((x * (p[0] - p[1]))(a, b), expected)


def test_nothing_is_repeated_in_a_table():
    """In a table of all x and all t, what depends only on x is computed once for each x.

    A custom operation records the values it is applied to. With a network in its place,
    computing it again for every t would make functions of several inputs slow.
    """
    seen = []

    def record(value):
        jax.debug.callback(lambda v: seen.append(float(v)), value)
        return value

    x, t = argument(0), argument(1)
    result = (Expr(record, (x,)) * t)(np.array([[1.0], [2.0]]), np.arange(5.0))
    jax.effects_barrier()
    assert_allclose(result, np.outer([1, 2], np.arange(5)))
    assert sorted(seen) == [1, 2]


def test_wrong_number_of_values():
    """Passing more values than the function has inputs gives an error."""
    with pytest.raises(TypeError, match="expected 1 values, got 2"):
        argument(shape=2)(1.0, 2.0)


def test_skipped_position_still_takes_a_value():
    """A function that only contains the second input still takes two values.

    The first one is ignored, so it can be None.
    """
    t = argument(1)
    assert_allclose((t**2)(None, 3.0), 9)
    with pytest.raises(TypeError, match="expected 2 values, got 1"):
        (t**2)(3.0)


# Replacing inputs with functions


def test_replace_the_second_input():
    """`u(x, 0.0)` is a new function of the first input only."""
    u, x, _ = make_function()
    assert_allclose(u(x, 0.0)(3.0), np.sin(3), rtol=1e-6)


def test_replace_the_first_input():
    """A new input with position 0 turns the second input into the only one."""
    u, _, _ = make_function()
    assert_allclose(u(2.0, argument())(5.0), 10 + np.sin(2), rtol=1e-6)


def test_swap_inputs():
    """Both inputs are replaced at the same time, so they can be swapped."""
    u, x, t = make_function()
    assert_allclose(u(t, x)(3.0, 5.0), 15 + np.sin(5), rtol=1e-6)


def test_combine_separate_functions():
    """Functions with their own inputs can be added if both get the same one."""
    f, g = sin(argument()), cos(argument())
    x = argument()
    assert_allclose((f(x) + g(x))(1.0), np.sin(1) + np.cos(1), rtol=1e-6)


def make_loss():
    """Return the mean of (x**2 - y)**2, a function of two inputs."""
    x, y = argument(0), argument(1)
    return mean((x**2 - y) ** 2)


def test_replace_the_inputs_of_a_loss():
    """A loss still goes over all points if its inputs are replaced.

    With the numbers of a point as inputs, the errors are 1 - 2 and 9 - 5.
    """
    p = argument(shape=2)
    loss = make_loss()(p[0], p[1])
    assert_allclose(loss([[1.0, 2.0], [3.0, 5.0]]), (1 + 16) / 2)


def test_combine_separate_losses():
    """Losses with their own inputs can be added if both get the same ones."""
    x, y = argument(0), argument(1)
    total = make_loss()(x, y) + make_loss()(y, x)
    assert_allclose(total([1.0, 3.0], [2.0, 5.0]), (1 + 16) / 2 + (9 + 22**2) / 2)


def test_replace_only_the_targets_of_a_loss():
    """With fixed targets, the loss is a function of the inputs only."""
    loss = make_loss()(argument(), np.array([2.0, 5.0]))
    assert_allclose(loss([1.0, 3.0]), (1 + 16) / 2)


def test_apply_a_function_to_every_point_of_an_input():
    """An input can hold several points, and a function is applied to each of them.

    The three points are one input here, so a formula can combine them in any way. A
    batch of such inputs works as for any other shape.
    """
    p = argument(shape=2)
    products = (p[0] * p[1])(argument(shape=(3, 2)))
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert_allclose(products(data), [2, 12, 30])
    assert_allclose((products[2] - products[0])([data, 2 * data]), [28, 112])


def test_replace_an_input_with_a_function_of_the_wrong_shape():
    """A single number can't take the place of a point, which gives an error right away."""
    p = argument(shape=2)
    with pytest.raises(TypeError, match=r"must be points of shape \(2,\)"):
        (p[0] * p[1])(argument())


def test_replaced_value_must_be_one_point():
    """A batch can't take the place of an input that stands for one number."""
    u, x, _ = make_function()
    with pytest.raises(TypeError, match="expected one point"):
        u(x, np.array([1.0, 2.0]))(1.0)


# Building


@pytest.mark.parametrize(
    "make", [argument, lambda: argument(shape=2)[0], lambda: mean(argument())]
)
def test_same_position_twice(make):
    """An expression can't contain two different inputs with the same position.

    Without this check, writing `argument(0)` twice by mistake would give wrong results.
    """
    with pytest.raises(ValueError, match="same position"):
        _ = make() + argument()


def test_operators():
    """Every operator gives the same result as in NumPy.

    The order matters for operators such as `-` and `/`, so this includes numbers and
    NumPy arrays on the left side.
    """
    a, b = np.array([1.0, 2.0]), np.array([4.0, 5.0])
    s, t = array(a), array(b)
    for result, expected in [
        (s + t, a + b), (s - t, a - b), (s * t, a * b), (s / t, a / b),
        (s**t, a**b), (s @ t, a @ b), (-s, -a),
        (1 + s, 1 + a), (1 - s, 1 - a), (2 * s, 2 * a), (1 / s, 1 / a), (2**s, 2**a),
        (a + t, a + b), (a @ t, a @ b),
    ]:  # fmt: skip
        assert_allclose(result.value, expected, rtol=1e-6)


def test_own_operation():
    """`Expr` turns any JAX function into an operation."""
    x = argument()
    g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    assert_allclose((g[0] + exp(g[1]))(2.0), 2 + np.exp(4), rtol=1e-6)


def test_own_operation_must_be_a_function():
    """`Expr` rejects an operation that can't be called."""
    with pytest.raises(TypeError, match="callable"):
        Expr(5)  # pyright: ignore[reportArgumentType]


def test_shared_parts_are_computed_once():
    """A part that is used several times is computed only once.

    Here every step uses the previous result twice. Computing both separately would take
    2**60 steps, and the test would never finish.
    """
    x = argument()
    total = x
    for _ in range(60):
        total = total + total
    assert_allclose(total(1.0), 2.0**60)


# Comparing


def test_equal_formulas():
    """Equal formulas of the same input are equal."""
    x = argument()
    assert sin(x) == sin(x)
    assert sin(x) != cos(x)


def test_every_input_is_different():
    """Two inputs are never equal, even with the same position and shape."""
    assert argument() != argument()


def test_compare_with_something_else():
    """An expression is not equal to a number, even if it has the same value."""
    assert array(1.0) != 1.0


# Looping


def test_functions_are_not_iterable():
    """Looping over a function gives an error.

    Python would otherwise ask for f[0], f[1], ... and never stop.
    """
    with pytest.raises(TypeError, match="not iterable"):
        iter(sin(argument()))


def test_unpacked_items_follow_the_array():
    """Unpacking an array gives expressions that use its current value."""
    k = array([10.0, 20.0, 30.0])
    a, _, c = k
    f = a * argument() + c
    k.value = [1.0, 2.0, 3.0]
    assert_allclose(f(5.0), 8)


def test_loop_over_a_matrix():
    """Looping over a matrix gives its rows."""
    rows = list(array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose([row.value for row in rows], [[1, 2], [3, 4]])


def test_loop_over_a_single_number():
    """A single number has no items, so looping over it gives an error."""
    with pytest.raises(TypeError):
        iter(array(1.0))


# Showing and converting values


def test_print():
    """`print` shows only the value, and `repr` also names the type."""
    k = array([10.0, 20.0])
    assert str(k) == "[10. 20.]"
    assert repr(k) == "array([10. 20.])"


def test_format():
    """A single number can be formatted like a Python number."""
    assert f"{array(2.5):.2f}" == "2.50"


def test_convert_to_other_types():
    """`float` and NumPy accept arrays directly."""
    assert float(array(2.5)) == 2.5
    assert_allclose(np.asarray(array([1.0, 2.0]) * 2), [2, 4])


def test_add_to_an_expression():
    """`loss += 1` is allowed for a computed expression, and makes a new one.

    For arrays, the same line is an error, because it looks as if it changed the array.
    """
    loss = array(3.0) ** 2
    loss += 1.0
    assert_allclose(loss.value, 10)
