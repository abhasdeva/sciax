"""Whole training loops, which combine all parts of the library."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from sciax import (
    argument,
    array,
    arrays,
    derivative,
    jit,
    mean,
    nn,
    optim,
    sqrt,
    tanh,
)


def test_compiled_training_step():
    """A whole training step can be compiled, and finds the line y = 2*x + 1."""
    a, b = array(0.0), array(0.0)
    x, y = argument(0), argument(1)
    params = arrays(a, b)
    grad = derivative(mean((a * x + b - y) ** 2), params)

    @jit
    def step(xs, ys):
        params.value -= 0.1 * grad(xs, ys)

    xs = np.array([0.0, 1.0, 2.0])
    for _ in range(300):
        step(xs, 2 * xs + 1)
    assert_allclose(params.value, [2, 1], atol=1e-3)


def test_find_an_unknown_constant():
    """Solve u' = -k*u with u(0) = 1, and find the unknown k = 0.7 from measurements.

    This is the main use of Sciax in one small test: u contains a network, the equation
    contains its derivative, and Adam fits the network and k together.
    """
    t = argument(0)
    network = nn.linear(tanh(nn.linear(t, 8)))
    nn.init(network, seed=0)
    u = 1.0 + t * network
    k = array(0.0)
    residual = derivative(u, t) + k * u
    time, value = argument(1), argument(2)
    loss = mean(residual**2) + mean((u(time) - value) ** 2)
    points, times = np.linspace(0, 1, 11), np.linspace(0, 1, 5)
    data = points, times, np.exp(-0.7 * times)

    params = arrays(residual)
    grad, direction = jit(derivative(loss, params)), optim.adam(params)
    for _ in range(1000):
        params.value -= 0.01 * direction(grad(*data))
    assert_allclose(k.value, 0.7, atol=0.01)
    assert_allclose(u(points), np.exp(-0.7 * points), atol=0.01)


def test_batch_normalization():
    """A layer can be normalized with the mean and the spread over the batch.

    The loss and its gradients are the same as in plain JAX. The gradients include the
    change of the mean and the spread, which depend on the weights too.
    """
    p, y = argument(0, shape=2), argument(1)
    layer = nn.linear(p, 4)
    center = mean(layer, axis=0)
    spread = sqrt(mean((layer - center) ** 2, axis=0))
    output = nn.linear(tanh((layer - center) / spread))
    loss = mean((output - y) ** 2)
    nn.init(loss, seed=0)
    params = [layer.w, layer.b, output.w, output.b]

    def loss_in_jax(weights, x, y):
        w1, b1, w2, b2 = weights
        h = x @ w1 + b1
        h = (h - h.mean(axis=0)) / h.std(axis=0)
        return jnp.mean((jnp.tanh(h) @ w2 + b2 - y) ** 2)

    rng = np.random.default_rng(0)
    data = jnp.array(rng.normal(size=(20, 2))), jnp.array(rng.normal(size=20))
    weights = [param.value for param in params]
    assert_allclose(loss(*data), loss_in_jax(weights, *data), rtol=1e-5)
    gradients = derivative(loss, params)(*data)
    expected = jax.grad(loss_in_jax)(weights, *data)
    for result, reference in zip(gradients, expected, strict=True):
        assert_allclose(result, reference, atol=1e-6)
