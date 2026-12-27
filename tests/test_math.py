"""The math functions, compared with the same functions in JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import sciax
from sciax import argument, derivative, mean, sum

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


@ONE_NUMBER
def test_value(name, function, points):
    """Each function of one number has the same values as in JAX."""
    f = getattr(sciax, name)(argument(shape=()))
    assert_allclose(f(points), function(jnp.array(points)), rtol=1e-6)


@ONE_NUMBER
def test_slope(name, function, points):
    """Each function of one number has the same slopes as in JAX."""
    x = argument(shape=())
    slope = derivative(getattr(sciax, name)(x), x)
    expected = jax.vmap(jax.grad(function))(jnp.array(points))
    assert_allclose(slope(points), expected, rtol=1e-5)


@TWO_NUMBERS
def test_value_of_two_numbers(name, function):
    """Each function of two numbers has the same value as in JAX."""
    f = getattr(sciax, name)(argument(0, shape=()), argument(1, shape=()))
    assert_allclose(f(0.5, 1.5), function(0.5, 1.5), rtol=1e-6)


@TWO_NUMBERS
def test_derivatives_of_two_numbers(name, function):
    """Each function of two numbers has the same partial derivatives as in JAX."""
    x, y = argument(0, shape=()), argument(1, shape=())
    both = derivative(getattr(sciax, name)(x, y), [x, y])
    expected = jax.grad(function, argnums=(0, 1))(0.5, 1.5)
    assert_allclose(both(0.5, 1.5), expected, rtol=1e-5)


def test_sum_and_mean():
    """`sum` and `mean` combine all the numbers of an array into one."""
    data = np.array([[1.0, 2.0], [3.0, 6.0]])
    assert_allclose(sum(argument())(data), 12)
    assert_allclose(mean(argument())(data), 3)
