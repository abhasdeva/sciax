"""Derivatives, compared with formulas worked out by hand."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import Expr, argument, array, arrays, cos, derivative, exp, mean, sin, sum

MODES = pytest.mark.parametrize("mode", ["fwd", "rev"])


@MODES
def test_partial_derivatives(mode):
    """The derivatives of x*t + sin(x) are t + cos(x) and x, at every point."""
    x, t = argument(0), argument(1)
    u = x * t + sin(x)
    xs, ts = np.array([1.0, 3.0]), np.array([2.0, 5.0])
    assert_allclose(derivative(u, x, mode)(xs, ts), ts + np.cos(xs), rtol=1e-6)
    assert_allclose(derivative(u, t, mode)(xs, ts), xs, rtol=1e-6)


@MODES
def test_gradient(mode):
    """The derivative with respect to a point contains one number for each of its own.

    For x*y + sin(x), it is [y + cos(x), x].
    """
    p = argument(shape=2)
    gradient = derivative(p[0] * p[1] + sin(p[0]), p, mode)
    assert_allclose(gradient([3.0, 5.0]), [5 + np.cos(3), 3], rtol=1e-6)


@MODES
def test_one_number_of_a_point(mode):
    """`p[0]` in wrt gives a single partial derivative, even from the point `p`."""
    p = argument(shape=2)
    f = derivative(p[0] * p[1] + sin(p[0]), p[0], mode)
    assert_allclose(f([3.0, 5.0]), 5 + np.cos(3), rtol=1e-6)


@MODES
def test_hessian(mode):
    """Differentiating twice with respect to a point gives all second derivatives."""
    p = argument(shape=2)
    gradient = derivative(p[0] * p[1] + sin(p[0]), p, mode)
    hessian = derivative(gradient, p, mode)
    assert_allclose(hessian([3.0, 5.0]), [[-np.sin(3), 1], [1, 0]], atol=1e-6)


@MODES
def test_third_derivative(mode):
    """Differentiating x**4 three times at 2 gives 4*2**3, 12*2**2, and 24*2."""
    x = argument()
    f = x**4
    for expected in (32, 48, 48):
        f = derivative(f, x, mode)
        assert_allclose(f(2.0), expected, rtol=1e-6)


def test_several_numbers_give_a_matrix():
    """Every number in the value is differentiated with respect to every one of a point.

    sin works on each number separately, so only the diagonal isn't zero.
    """
    p = argument(shape=2)
    expected = np.diag(np.cos([0.0, 1.0]))
    assert_allclose(derivative(sin(p), p)([0.0, 1.0]), expected, rtol=1e-6)


@MODES
def test_subexpression(mode):
    """A part of a formula can be treated as a variable: d(u**3)/du is 3*u**2."""
    u = sin(argument())
    slope = derivative(u**3, u, mode)
    assert_allclose(slope(0.5), 3 * np.sin(0.5) ** 2, rtol=1e-6)


@MODES
def test_subexpression_together_with_its_input(mode):
    """In a list, x is differentiated as if u weren't in the list.

    For f = u*x with u = sin(x), df/du is x. For df/dx, u still depends on x, which
    gives sin(x) + x*cos(x) and not just u.
    """
    x = argument()
    u = sin(x)
    both = derivative(u * x, [u, x], mode)
    assert_allclose(both(0.5), [0.5, np.sin(0.5) + 0.5 * np.cos(0.5)], rtol=1e-6)


def test_chain_rule():
    """Differentiate h(g(x)) with respect to g and to x, where g = [x, x**2]."""
    x = argument()
    g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    h = sin(g[0]) + exp(g[1])
    assert_allclose(derivative(h, g)(2.0), [np.cos(2), np.exp(4)], rtol=1e-5)
    assert_allclose(derivative(h, x)(2.0), np.cos(2) + 4 * np.exp(4), rtol=1e-5)


@MODES
def test_list_of_lists(mode):
    """Differentiating a list of derivatives gives lists in a list."""
    x, t = argument(0), argument(1)
    first = derivative(x * t + sin(x), [x, t], mode)
    second = derivative(first, [x, t], mode)(3.0, 5.0)
    assert_allclose(second, [[-np.sin(3), 1], [1, 0]], atol=1e-6)


def test_array_without_arguments():
    """The derivative of an expression without inputs is an array, not a function.

    It follows the array: 2*(k - 0.5) is 5 for k = 3 and 1 for k = 1.
    """
    k = array(3.0)
    assert_allclose(derivative((k - 0.5) ** 2, k).value, 5)
    k.value = 1.0
    assert_allclose(derivative((k - 0.5) ** 2, k).value, 1)


def make_function_of_arrays():
    """Return f = a*x + b0*b1, its input x, and the vector of a = 2 and b = [3, 4].

    The derivatives of f with respect to the vector are [x, b1, b0].
    """
    a, b, x = array(2.0), array([3.0, 4.0]), argument()
    return a * x + b[0] * b[1], x, arrays(a, b)


@MODES
def test_vector_of_arrays(mode):
    """`arrays(a, b)` in wrt gives one vector with the derivatives for all numbers."""
    f, _, params = make_function_of_arrays()
    assert_allclose(derivative(f, params, mode)(5.0), [5, 4, 3])


@MODES
def test_vector_of_arrays_with_a_batch(mode):
    """With a batch, there is one such vector for every point."""
    f, _, params = make_function_of_arrays()
    result = derivative(f, params, mode)([5.0, 6.0])
    assert_allclose(result, [[5, 4, 3], [6, 4, 3]])


@MODES
def test_vector_of_arrays_in_a_list(mode):
    """The vector can be in a list together with an input."""
    f, x, params = make_function_of_arrays()
    d_x, d_params = derivative(f, [x, params], mode)(5.0)
    assert_allclose(d_x, 2)
    assert_allclose(d_params, [5, 4, 3])


@MODES
def test_second_derivatives_for_a_vector_of_arrays(mode):
    """The second derivatives of the sum of all cubes are 6*a on the diagonal."""
    _, _, params = make_function_of_arrays()
    gradient = derivative(sum(params**3), params, mode)
    hessian = derivative(gradient, params, mode)
    assert_allclose(hessian.value, np.diag([12, 18, 24]), rtol=1e-6)


@MODES
def test_loss_with_respect_to_the_data(mode):
    """A loss can be differentiated with respect to every point of its data.

    The unused third input has the derivative zero. In a list, all results are computed
    together, and each has the shape of its own data.
    """
    x, y, z = argument(0), argument(1), argument(2)
    loss = mean((x**2 - y) ** 2)
    xs, ys = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])
    d_x, d_y, d_z = derivative(loss, [x, y, z], mode)(xs, ys, np.ones(2))
    assert_allclose(d_x, 4 * xs * (xs**2 - ys) / 3, rtol=1e-6)
    assert_allclose(d_y, -2 * (xs**2 - ys) / 3, rtol=1e-6)
    assert_allclose(d_z, [0, 0])


def test_loss_with_respect_to_one_number_of_the_points():
    """The derivative of the mean of x*y by x is y/n, at each of the n points."""
    p = argument(shape=2)
    slopes = derivative(mean(p[0] * p[1]), p[0])
    assert_allclose(slopes([[1.0, 2.0], [3.0, 5.0]]), [1, 2.5])


def test_point_and_mean_over_the_points():
    """The derivative of x - mean(x) by x would be ambiguous, so it gives an error.

    A change of one point changes the mean too, and with it the values at all others.
    """
    x = argument()
    with pytest.raises(ValueError, match="ambiguous"):
        derivative(x - mean(x), x)


def test_part_of_a_formula_inside_a_mean():
    """The error says that a part inside a mean over the points can't be used."""
    f = sin(argument())
    with pytest.raises(ValueError, match="not outside of a sum or mean"):
        derivative(mean(f**2), f)


def test_data_of_whole_numbers():
    """Whole numbers are converted first, because JAX can't differentiate them."""
    x = argument()
    result = derivative(sum(x**2), x)(jnp.array([1, 2, 3]))
    assert_allclose(result, [2, 4, 6])


@pytest.mark.parametrize("number", [3.0, 3])
def test_replace_an_input_of_a_derivative_with_a_number(number):
    """A plain number can replace the input that a function was differentiated by.

    This used to crash, because Python numbers were treated like arrays. The derivative
    of mean((x - y)**2) with respect to a single number y is -2 * mean(x - y).
    """
    x, y = argument(0), argument(1)
    slope = derivative(mean((x - y) ** 2), y)
    assert_allclose(slope(x, number)([1.0, 2.0]), 3)


def test_unused_argument_gives_zero():
    """An input that isn't in the formula has the derivative zero."""
    x, t = argument(0), argument(1)
    assert_allclose(derivative(sin(x), t)(1.0, 2.0), 0)


def test_different_argument_with_the_same_position():
    """A new `argument()` isn't the input of the formula, which is easy to mix up."""
    with pytest.raises(ValueError, match="same position"):
        derivative(sin(argument()), argument())


@pytest.mark.parametrize("make", [lambda x: array(1.0), cos])
def test_something_that_is_not_in_the_formula(make):
    """An array or a part that doesn't appear in the formula gives an error."""
    x = argument()
    with pytest.raises(ValueError, match="doesn't appear"):
        derivative(sin(x), make(x))


def test_array_of_whole_numbers():
    """An array of whole numbers can't be fitted, so it can't be in wrt."""
    n = array(3, dtype=int)
    with pytest.raises(TypeError, match="int"):
        derivative(argument() ** n, n)


def test_python_function():
    """A Python function isn't an expression, and is rejected with a hint."""
    with pytest.raises(TypeError, match="needs an expression"):
        derivative(lambda v: v, array(1.0))  # pyright: ignore[reportCallIssue, reportArgumentType]
