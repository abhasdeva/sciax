"""Creating arrays, changing their values, and joining them into one vector."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, arrays, sin, sum

# Creating


def test_zero_by_default():
    """An array without a value is zero, for any shape."""
    assert_allclose(array().value, 0)
    assert_allclose(array(shape=(2, 3)).value, np.zeros((2, 3)))


def test_number_fills_the_shape():
    """A single number is repeated to fill the shape."""
    assert_allclose(array(2.0, shape=3).value, [2, 2, 2])


def test_whole_numbers_are_converted():
    """Whole numbers become floating-point numbers, because only those can be fitted."""
    assert jnp.issubdtype(array([1, 2]).value.dtype, jnp.floating)


def test_type_can_be_chosen():
    """With a type, whole numbers stay whole numbers."""
    assert jnp.issubdtype(array([1, 2], dtype=int).value.dtype, jnp.integer)


def test_value_that_does_not_fit_the_shape():
    """A list must already have the given shape."""
    with pytest.raises(ValueError, match="shape"):
        array([1.0, 2.0], shape=3)


def test_complex_numbers():
    """Complex numbers aren't supported, and are rejected right away."""
    with pytest.raises(TypeError, match="complex"):
        array(1j)


# Changing


def test_set_value():
    """After setting `a.value`, everything containing `a` uses the new value."""
    a = array(1.0)
    f, double = a * argument(shape=()), a * 2
    a.value = 3.0
    assert_allclose(f(2.0), 6)
    assert_allclose(double.value, 6)


def test_subtract_from_value():
    """`a.value -= 0.5` changes the array, as in every training loop."""
    a = array(1.0)
    f = a * argument(shape=())
    a.value -= 0.5
    assert_allclose(f(2.0), 1)


def test_new_expression_leaves_the_array_alone():
    """`a - 0.5` is a new expression and changes nothing that exists already."""
    a = array(1.0)
    f = a * argument(shape=())
    b = a - 0.5
    assert_allclose(b.value, 0.5)
    assert_allclose(f(1.0), 1)


@pytest.mark.parametrize("make", [lambda: array(4.0), lambda: arrays(array(4.0))])
@pytest.mark.parametrize(
    "operator", ["iadd", "isub", "imul", "itruediv", "ipow", "imatmul"]
)
def test_in_place_operators_explain_value(make, operator):
    """`a -= 2` gives an error that points to `a.value`, for all six operators.

    Without it, Python would run `a = a - 2`, which looks right but changes nothing.
    """
    with pytest.raises(TypeError, match=r"a\.value"):
        getattr(make(), f"__{operator}__")(2.0)


def test_set_value_of_the_wrong_shape():
    """The shape can't change, and the array keeps its old value after the error."""
    a = array([1.0, 2.0])
    with pytest.raises(ValueError, match="shape"):
        a.value = [1.0, 2.0, 3.0]
    assert_allclose(a.value, [1, 2])


def test_set_value_to_an_expression():
    """A value must be numbers.

    An expression could change while several arrays are updated one after the other,
    which would give slightly wrong results without an error.
    """
    a = array(1.0)
    with pytest.raises(TypeError, match="expression"):
        a.value = a * 2  # pyright: ignore[reportAttributeAccessIssue]


def test_set_value_of_the_wrong_type():
    """An array of whole numbers can't store 2.5, instead of silently rounding it."""
    n = array(3, dtype=int)
    with pytest.raises(TypeError, match="can't store"):
        n.value = 2.5


# Joining several arrays


def test_arrays_joins_values():
    """`arrays` joins the numbers of all arrays into one vector."""
    params = arrays(array(2.0), array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(params.value, [2, 1, 2, 3, 4])


def test_setting_arrays_changes_each_array():
    """Setting the vector gives every array its own part, in its own shape."""
    a, b = array(0.0), array(shape=(2, 2))
    arrays(a, b).value = np.arange(5.0)
    assert_allclose(a.value, 0)
    assert_allclose(b.value, [[1, 2], [3, 4]])


def test_arrays_follows_each_array():
    """The vector holds no numbers of its own, so it follows changes to an array."""
    a, b = array(1.0), array(2.0)
    params = arrays(a, b)
    a.value = 9.0
    assert_allclose(params.value, [9, 2])


def test_arrays_finds_each_array_once():
    """An array that appears several times in expressions is included once."""
    a, b = array(1.0), array(2.0)
    x = argument(shape=())
    assert_allclose(arrays(a * x + a**2 * b, b).value, [1, 2])


def test_arrays_leaves_out_plain_numbers():
    """Plain numbers are constants, and are never fitted."""
    assert_allclose(arrays(3.0 * argument() + array(1.0)).value, [1])


def test_arrays_in_a_formula():
    """The vector can be used in formulas, such as a penalty in a loss."""
    params = arrays(array(1.0), array([2.0, 3.0]))
    assert_allclose(sum(params**2).value, 14)


def test_set_arrays_to_the_wrong_length():
    """A single number is rejected too, and not repeated for every array."""
    params = arrays(array(1.0), array(2.0))
    with pytest.raises(ValueError, match="shape"):
        params.value = 1.0


def test_set_arrays_to_an_expression():
    """As for a single array, the new value must be numbers."""
    params = arrays(array(1.0), array(2.0))
    with pytest.raises(TypeError, match="expression"):
        params.value = params * 2  # pyright: ignore[reportAttributeAccessIssue]


def test_arrays_without_any_array():
    """There is nothing to fit in an expression without arrays."""
    with pytest.raises(ValueError, match="no arrays"):
        arrays(sin(argument()))
