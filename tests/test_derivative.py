"""Derivatives, compared with formulas and with JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import sciax
from sciax import Expr, argument, array, arrays, cos, derivative, exp, mean, sin, sum

MODES = pytest.mark.parametrize("mode", ["fwd", "rev"])


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("sin", jnp.sin), ("cos", jnp.cos), ("tan", jnp.tan),
        ("asin", jnp.arcsin), ("acos", jnp.arccos), ("atan", jnp.arctan),
        ("sinh", jnp.sinh), ("cosh", jnp.cosh), ("tanh", jnp.tanh),
        ("asinh", jnp.arcsinh), ("atanh", jnp.arctanh),
        ("exp", jnp.exp), ("exp2", jnp.exp2), ("expm1", jnp.expm1),
        ("log", jnp.log), ("log2", jnp.log2), ("log10", jnp.log10),
        ("log1p", jnp.log1p), ("sqrt", jnp.sqrt), ("abs", jnp.abs),
        ("sign", jnp.sign), ("ceil", jnp.ceil), ("floor", jnp.floor),
        ("round", jnp.round),
    ],
)  # fmt: skip
def test_math_functions(name, function):
    """Each function of one number has the same values and slopes as in JAX."""
    x = argument(shape=())
    f = getattr(sciax, name)(x)
    points = np.array([0.2, 0.7])
    assert_allclose(f(points), function(points), rtol=1e-6)
    expected = jax.vmap(jax.grad(function))(jnp.array(points))
    assert_allclose(derivative(f, x)(points), expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("atan2", jnp.arctan2), ("maximum", jnp.maximum),
        ("minimum", jnp.minimum), ("power", jnp.power),
    ],
)  # fmt: skip
def test_math_functions_of_two_values(name, function):
    """Each function of two numbers has the same derivatives as in JAX."""
    x, y = argument(0, shape=()), argument(1, shape=())
    f = getattr(sciax, name)(x, y)
    assert_allclose(f(0.5, 1.5), function(0.5, 1.5), rtol=1e-6)
    expected = jax.grad(function, argnums=(0, 1))(0.5, 1.5)
    assert_allclose(derivative(f, [x, y])(0.5, 1.5), expected, rtol=1e-5)


@MODES
def test_partial_derivatives_at_each_point(mode):
    """Derivatives of u = x*t + sin(x) match the formulas at every point of a batch.

    u_x = t + cos(x), u_t = x, and u_xx = -sin(x).
    """
    x, t = argument(0, shape=()), argument(1, shape=())
    u = x * t + sin(x)
    xs, ts = np.array([1.0, 3.0]), np.array([2.0, 5.0])
    assert_allclose(derivative(u, x, mode)(xs, ts), ts + np.cos(xs), rtol=1e-6)
    assert_allclose(derivative(u, t, mode)(xs, ts), xs, rtol=1e-6)
    second = derivative(derivative(u, x, mode), x, mode)
    assert_allclose(second(xs, ts), -np.sin(xs), rtol=1e-6)


@MODES
def test_gradient_and_hessian(mode):
    """For f = x*y + sin(x) at the point (3, 5), derivatives match the formulas.

    The derivative with respect to a point is the gradient, and doing it twice gives the
    Hessian. One number of the point gives a single partial derivative.
    """
    p = argument(shape=2)
    f = p[0] * p[1] + sin(p[0])
    gradient = derivative(f, p, mode)
    assert_allclose(gradient([3.0, 5.0]), [5 + np.cos(3), 3], rtol=1e-6)
    hessian = derivative(gradient, p, mode)
    assert_allclose(hessian([3.0, 5.0]), [[-np.sin(3), 1], [1, 0]], atol=1e-6)
    assert_allclose(derivative(f, p[0], mode)([3.0, 5.0]), 5 + np.cos(3), rtol=1e-6)


def test_acosh():
    """`acosh` needs numbers above 1, so it can't be in the list of functions above."""
    x = argument(shape=())
    assert_allclose(sciax.acosh(x)(2.0), np.arccosh(2), rtol=1e-6)
    assert_allclose(derivative(sciax.acosh(x), x)(2.0), 1 / np.sqrt(3), rtol=1e-6)


@MODES
def test_third_derivative(mode):
    """Differentiating x**4 three times at 2 gives 4*2**3, 12*2**2, and 24*2."""
    x = argument(shape=())
    f = x**4
    for expected in (32, 48, 48):
        f = derivative(f, x, mode)
        assert_allclose(f(2.0), expected, rtol=1e-6)


def test_whole_array_gives_a_matrix():
    """Without a shape, every output is differentiated with respect to every input.

    sin works on each number separately, so only the diagonal isn't zero.
    """
    X = argument()
    expected = np.diag(np.cos([0.0, 1.0]))
    assert_allclose(derivative(sin(X), X)([0.0, 1.0]), expected, rtol=1e-6)


@MODES
def test_subexpression_is_an_independent_variable(mode):
    """A part of a formula can be treated as a variable of its own.

    For f = u*x with u = sin(x), df/du is x. In a list, df/dx must still take into
    account that u depends on x, which gives sin(x) + x*cos(x).
    """
    x = argument(shape=())
    u = sin(x)
    f = u * x
    assert_allclose(derivative(f, u, mode)(0.5), 0.5)
    assert_allclose(derivative(u**3, u, mode)(0.5), 3 * np.sin(0.5) ** 2, rtol=1e-6)
    with_x = derivative(f, [u, x], mode)(0.5)
    assert_allclose(with_x, [0.5, np.sin(0.5) + 0.5 * np.cos(0.5)], rtol=1e-6)


def test_chain_rule():
    """Differentiate h(g(x)) with respect to g and to x, where g = [x, x**2]."""
    x = argument(shape=())
    g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
    h = sin(g[0]) + exp(g[1])
    assert_allclose(derivative(h, g)(2.0), [np.cos(2), np.exp(4)], rtol=1e-5)
    assert_allclose(derivative(h, x)(2.0), np.cos(2) + 4 * np.exp(4), rtol=1e-5)


@MODES
def test_list_of_lists(mode):
    """Differentiating a list of derivatives gives lists in a list."""
    x, t = argument(0, shape=()), argument(1, shape=())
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


@MODES
def test_vector_of_arrays(mode):
    """`arrays(a, b)` in wrt gives one vector with the derivatives for all numbers.

    For f = a*x + b0*b1, these are [x, b1, b0]. This also covers batches, lists, and
    second derivatives.
    """
    a, b = array(2.0), array([3.0, 4.0])
    params = arrays(a, b)
    x = argument(shape=())
    f = a * x + b[0] * b[1]
    assert_allclose(derivative(f, params, mode)(5.0), [5, 4, 3])
    assert_allclose(derivative(f, params, mode)([5.0, 6.0]), [[5, 4, 3], [6, 4, 3]])
    d_x, d_params = derivative(f, [x, params], mode)(5.0)
    assert_allclose(d_x, 2)
    assert_allclose(d_params, [5, 4, 3])
    hessian = derivative(derivative(sum(params**3), params, mode), params, mode)
    assert_allclose(hessian.value, np.diag([12, 18, 24]), rtol=1e-6)


def test_loss_with_respect_to_the_data():
    """A loss can be differentiated with respect to its targets, not only to weights.

    Targets that are whole numbers are converted first, because JAX can't differentiate
    them.
    """
    X, Y = argument(0), argument(1)
    loss = mean((X**2 - Y) ** 2)
    xs, ys = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])
    assert_allclose(derivative(loss, Y)(xs, ys), -2 * (xs**2 - ys) / 3, rtol=1e-6)
    whole_numbers = jnp.array([2, 2, 2])
    result = derivative(loss, Y)(xs, whole_numbers)
    assert_allclose(result, -2 * (xs**2 - ys) / 3, rtol=1e-6)


def test_unused_argument_gives_zero():
    """An input that isn't in the formula has the derivative zero."""
    x, t = argument(0, shape=()), argument(1, shape=())
    assert_allclose(derivative(sin(x), t)(1.0, 2.0), 0)


def test_errors():
    """Something that isn't in the formula, or can't be differentiated, gives an error.

    A Python function isn't an expression, and is rejected with a hint.
    """
    x, k = argument(shape=()), array(1.0)
    with pytest.raises(ValueError, match="doesn't appear"):
        derivative(sin(x), k)
    with pytest.raises(ValueError, match="doesn't appear"):
        derivative(sin(x), cos(x))
    with pytest.raises(TypeError, match="int"):
        n = array(3, dtype=int)
        derivative(x**n, n)
    with pytest.raises(TypeError, match="needs an expression"):
        derivative(lambda v: v, k)  # pyright: ignore[reportCallIssue, reportArgumentType]
