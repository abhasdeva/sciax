"""Arrays, changing them, and joining them into one vector."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, arrays, sin, sum


def test_create():
    """An array is zero by default, and a single number fills the given shape.

    Whole numbers become floating-point numbers unless a type is given, because only
    those can be fitted.
    """
    assert_allclose(array().value, 0)
    assert_allclose(array(2.0, shape=3).value, [2, 2, 2])
    assert_allclose(array(shape=(2, 3)).value, np.zeros((2, 3)))
    assert jnp.issubdtype(array([1, 2]).value.dtype, jnp.floating)
    assert jnp.issubdtype(array([1, 2], dtype=int).value.dtype, jnp.integer)


def test_create_errors():
    """A value that doesn't fit the shape, or is complex, gives an error."""
    with pytest.raises(ValueError, match="shape"):
        array([1.0, 2.0], shape=3)
    with pytest.raises(TypeError, match="complex"):
        array(1j)


def test_expressions_follow_the_value():
    """After changing `a.value`, everything containing `a` uses the new value."""
    a = array(1.0)
    f = a * argument(shape=())
    double = a * 2
    a.value = 3.0
    assert_allclose(f(2.0), 6)
    assert_allclose(double.value, 6)
    a.value -= 0.5
    assert_allclose(f(2.0), 5)


def test_new_expression_leaves_the_array_alone():
    """`a - 0.5` is a new expression and changes nothing that exists already."""
    a = array(1.0)
    f = a * argument(shape=())
    b = a - 0.5
    assert_allclose(b.value, 0.5)
    assert_allclose(f(1.0), 1)


@pytest.mark.parametrize("make", [lambda: array(4.0), lambda: arrays(array(4.0))])
@pytest.mark.parametrize("name", ["iadd", "isub", "imul", "itruediv", "ipow", "imatmul"])
def test_in_place_operators_explain_value(make, name):
    """`a -= 2` gives an error that points to `a.value`, for all six operators.

    Without it, Python would run `a = a - 2`, which looks right but changes nothing.
    """
    with pytest.raises(TypeError, match=r"a\.value"):
        getattr(make(), f"__{name}__")(2.0)


def test_in_place_operators_on_expressions():
    """`loss += 1` is allowed for a computed expression, and makes a new one."""
    loss = array(3.0) ** 2
    loss += 1.0
    assert_allclose(loss.value, 10)


def test_invalid_values():
    """A value must have the right shape and type, and can't be an expression.

    The array keeps its old value after such an error.
    """
    a = array([1.0, 2.0])
    with pytest.raises(ValueError, match="shape"):
        a.value = [1.0, 2.0, 3.0]
    with pytest.raises(TypeError, match="expression"):
        a.value = a * 2  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError, match="can't store"):
        array(3, dtype=int).value = 2.5
    assert_allclose(a.value, [1, 2])


def test_loop_and_unpack():
    """Looping gives the items of the first axis, which still follow the array.

    A single number has no items, so looping over it gives an error.
    """
    a, b, c = k = array([10.0, 20.0, 30.0])
    f = a * argument(shape=()) + b
    k.value = [1.0, 2.0, 3.0]
    assert_allclose(f(5.0), 7)
    assert_allclose(c.value, 3)
    assert [row.value.shape for row in array(np.ones((2, 3)))] == [(3,), (3,)]
    with pytest.raises(TypeError):
        iter(array(1.0))


def test_print_and_format():
    """Printing and formatting show the value, and `repr` also names the type."""
    k = array([10.0, 20.0])
    assert str(k) == "[10. 20.]"
    assert repr(k) == "array([10. 20.])"
    assert f"{array(2.5):.2f}" == "2.50"
    assert float(array(2.5)) == 2.5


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


def test_arrays_joins_and_splits():
    """`arrays` joins arrays into one vector, and setting it changes each of them.

    It works in both directions: the vector also follows changes to a single array.
    """
    a, b = array(2.0), array([[1.0, 2.0], [3.0, 4.0]])
    params = arrays(a, b)
    assert_allclose(params.value, [2, 1, 2, 3, 4])
    params.value = np.arange(5.0)
    assert_allclose(a.value, 0)
    assert_allclose(b.value, [[1, 2], [3, 4]])
    a.value = 9.0
    assert_allclose(params.value, [9, 1, 2, 3, 4])
    params.value -= 1.0
    assert_allclose(a.value, 8)


def test_arrays_finds_each_array_once():
    """An array that appears several times is included once, and plain numbers never."""
    a, b = array(1.0), array(2.0)
    x = argument(shape=())
    assert_allclose(arrays(a * x + a**2 * b, b).value, [1, 2])
    assert_allclose(arrays(3.0 * x + a).value, [1])


def test_arrays_is_an_expression():
    """The joined vector can be used in formulas, such as a penalty in a loss."""
    params = arrays(array(1.0), array([2.0, 3.0]))
    assert_allclose(sum(params**2).value, 14)


def test_arrays_errors():
    """A wrong length, an expression as value, or nothing to join gives an error."""
    params = arrays(array(1.0), array(2.0))
    with pytest.raises(ValueError, match="shape"):
        params.value = 1.0
    with pytest.raises(TypeError, match="expression"):
        params.value = params * 2  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ValueError, match="no arrays"):
        arrays(sin(argument()))
