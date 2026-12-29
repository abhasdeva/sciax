"""Whole training loops, which combine all parts of the library."""

import numpy as np
from numpy.testing import assert_allclose

from sciax import argument, array, arrays, derivative, jit, mean, nn, optim, tanh


def test_compiled_training_step():
    """A whole training step can be compiled, and finds the line y = 2*x + 1."""
    a, b = array(0.0), array(0.0)
    x, X, Y = argument(shape=()), argument(0), argument(1)
    params = arrays(a, b)
    grad = derivative(mean(((a * x + b)(X) - Y) ** 2), params)

    @jit
    def step(xs, ys):
        params.value -= 0.1 * grad(xs, ys)

    xs = np.array([0.0, 1.0, 2.0])
    for _ in range(300):
        step(xs, 2 * xs + 1)
    assert_allclose(params.value, [2, 1], atol=1e-3)


def test_find_an_unknown_constant():
    """Solve u' = -k*u with u(0) = 1, and find the unknown k = 0.7 from measurements.

    This is the main use of sciax in one small test: u contains a network, the equation
    contains its derivative, and Adam fits the network and k together.
    """
    t = argument(shape=1)
    network = nn.linear(tanh(nn.linear(t, 8)), shape=())
    nn.init(network, seed=0)
    u = 1.0 + t[0] * network
    k = array(0.0)
    residual = derivative(u, t[0]) + k * u
    grid, times, values = argument(0), argument(1), argument(2)
    loss = mean(residual(grid) ** 2) + mean((u(times) - values) ** 2)
    points = np.linspace(0, 1, 11)[:, None]
    data = points, points, np.exp(-0.7 * points[:, 0])

    params = arrays(residual)
    grad, direction = jit(derivative(loss, params)), optim.adam(params)
    for _ in range(1000):
        params.value -= 0.01 * direction(grad(*data))
    assert_allclose(k.value, 0.7, atol=0.01)
    assert_allclose(u(points), data[2], atol=0.01)
