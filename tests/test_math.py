"""The math functions, compared with the same functions in JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import sciax
from sciax import argument, array, derivative, mean, sum

ONE_NUMBER = pytest.mark.parametrize(
    ("name", "function", "points"),
    [
        (name, getattr(jnp, jax_name), [0.2, 0.7])
        for name, jax_name in [
            ("sin", "sin"), ("cos", "cos"), ("tan", "tan"),
            ("asin", "arcsin"), ("acos", "arccos"), ("atan", "arctan"),
            ("sinh", "sinh"), ("cosh", "cosh"), ("tanh", "tanh"),
            ("asinh", "arcsinh"), ("atanh", "arctanh"),
            ("exp", "exp"), ("exp2", "exp2"), ("expm1", "expm1"),
            ("log", "log"), ("log2", "log2"), ("log10", "log10"), ("log1p", "log1p"),
            ("sqrt", "sqrt"), ("abs", "abs"), ("sign", "sign"),
            ("ceil", "ceil"), ("floor", "floor"), ("round", "round"),
        ]
    ]
    + [("acosh", jnp.arccosh, [1.5, 2.0])],  # only defined from 1
)  # fmt: skip

TWO_NUMBERS = pytest.mark.parametrize(
    ("name", "function"),
    [
        ("atan2", jnp.arctan2), ("maximum", jnp.maximum),
        ("minimum", jnp.minimum), ("power", jnp.power),
    ],
)  # fmt: skip

REDUCTIONS = pytest.mark.parametrize(
    ("function", "reference"), [(sum, np.sum), (mean, np.mean)]
)

POINTS = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]])


@ONE_NUMBER
def test_value(name, function, points):
    """Each function of one number has the same values as in JAX."""
    f = getattr(sciax, name)(argument())
    assert_allclose(f(points), function(jnp.array(points)), rtol=1e-6)


@ONE_NUMBER
def test_slope(name, function, points):
    """Each function of one number has the same slopes as in JAX."""
    x = argument()
    slope = derivative(getattr(sciax, name)(x), x)
    expected = jax.vmap(jax.grad(function))(jnp.array(points))
    assert_allclose(slope(points), expected, rtol=1e-5)


@TWO_NUMBERS
def test_value_of_two_numbers(name, function):
    """Each function of two numbers has the same value as in JAX."""
    f = getattr(sciax, name)(argument(0), argument(1))
    assert_allclose(f(0.5, 1.5), function(0.5, 1.5), rtol=1e-6)


@TWO_NUMBERS
def test_derivatives_of_two_numbers(name, function):
    """Each function of two numbers has the same partial derivatives as in JAX."""
    x, y = argument(0), argument(1)
    both = derivative(getattr(sciax, name)(x, y), [x, y])
    expected = jax.grad(function, argnums=(0, 1))(0.5, 1.5)
    assert_allclose(both(0.5, 1.5), expected, rtol=1e-5)


@REDUCTIONS
def test_combine_the_numbers_of_each_point(function, reference):
    """A point with several numbers gives one number, for each point separately."""
    p = argument(shape=2)
    assert_allclose(function(p**2)(POINTS), reference(POINTS**2, axis=1))


@REDUCTIONS
def test_combine_a_single_number_over_the_points(function, reference):
    """With a single number for each point, all points together give one number."""
    p = argument(shape=2)
    products = POINTS[:, 0] * POINTS[:, 1]
    assert_allclose(function(p[0] * p[1])(POINTS), reference(products))


@REDUCTIONS
def test_combine_first_within_and_then_over_the_points(function, reference):
    """Applied twice, everything is combined into one number."""
    p = argument(shape=2)
    assert_allclose(function(function(p))(POINTS), reference(POINTS))


@REDUCTIONS
@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
def test_axis(function, reference, axis):
    """The axes are counted as in the result of a call with several points.

    Axis 0 goes over the 4 points, and the others are the axes of each 2x3 matrix.
    """
    data = np.random.default_rng(0).normal(size=(4, 2, 3))
    m = argument(shape=(2, 3))
    result = function(m, axis=axis)(data)
    assert_allclose(result, reference(data, axis=axis), atol=1e-6)


@REDUCTIONS
@pytest.mark.parametrize("axis", [0, -1])
def test_axis_of_a_single_number(function, reference, axis):
    """With a single number for each point, the only axis is the one over the points."""
    assert_allclose(function(argument(), axis=axis)([1.0, 5.0]), reference([1, 5]))


def test_axis_out_of_range():
    """An axis that doesn't exist gives an error right away, not only when called."""
    with pytest.raises(ValueError, match="axis 2 is out of range"):
        sum(argument(shape=2), axis=2)


@REDUCTIONS
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_combine_an_array(function, reference, axis):
    """Arrays have no points, so all their numbers are combined, as in NumPy."""
    result = function(array(POINTS), axis=axis)
    assert_allclose(result.value, reference(POINTS, axis=axis))


def test_mean_over_the_points_with_single_points():
    """`x - mean(x)` subtracts the mean of all points from each of them."""
    x = argument()
    assert_allclose((x - mean(x))([2.0, 3.0, 7.0]), [-2, -1, 3])


def test_separate_mean_for_each_number():
    """`p - mean(p, axis=0)` subtracts the mean of each column, as in NumPy."""
    p = argument(shape=2)
    expected = POINTS - POINTS.mean(axis=0)
    assert_allclose((p - mean(p, axis=0))(POINTS), expected, atol=1e-6)


def test_mean_over_other_points():
    """The points of a mean can be a separate input, with another number of points."""
    x, y = argument(0), argument(1)
    assert_allclose((x - mean(y))([1.0, 2.0, 3.0], [0.0, 10.0]), [-4, -3, -2])


def test_mean_over_a_table():
    """In a table of all x and all t, the mean goes over every combination."""
    x, t = argument(0), argument(1)
    xs, ts = np.array([1.0, 2.0]), np.array([1.0, 5.0, 9.0])
    assert_allclose(mean(x * t**2)(xs[:, None], ts), np.outer(xs, ts**2).mean())


def test_mean_over_one_point():
    """A mean over the points can be called with a single point too."""
    assert_allclose(mean(argument() ** 2)(3.0), 9)


def test_combine_a_mean_over_the_points():
    """A mean over the points is the same for all of them, so it is like an array.

    Without this, `sum` would look for points and leave the two means as they are.
    """
    means = mean(argument(shape=2), axis=0)
    assert_allclose(sum(means)(POINTS), POINTS.mean(axis=0).sum())
    assert_allclose(sum(means, axis=0)(POINTS), POINTS.mean(axis=0).sum())
