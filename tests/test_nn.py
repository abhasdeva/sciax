"""Layers and networks, compared with the same network in plain JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import adam, argument, array, arrays, derivative, jit, mean, nn, tanh


def make_network():
    """Create a small network with two layers and random weights."""
    p = argument(shape=2)
    layer1 = nn.linear(p, 8)
    layer2 = nn.linear(nn.relu(layer1), 3)
    model = nn.sigmoid(layer2)
    nn.init(model, seed=0)
    return model, layer1, layer2


def network_in_jax(weights, x):
    """Compute the same network in plain JAX, as an independent reference."""
    w1, b1, w2, b2 = weights
    return jax.nn.sigmoid(jax.nn.relu(x @ w1 + b1) @ w2 + b2)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("count", [4, 7])
def test_loss_and_gradients(compiled, count):
    """The loss and all gradients are the same as for this network in plain JAX.

    This covers the gradients for the weights, inputs, and targets, with two sizes of
    data, and with and without `jit`.
    """
    model, layer1, layer2 = make_network()
    X, Y = argument(0), argument(1)
    loss = mean((model(X) - Y) ** 2)
    arrays_used = [layer1.w, layer1.b, layer2.w, layer2.b]
    weights = [a.value for a in arrays_used]
    rng = np.random.default_rng(0)
    data = rng.normal(size=(count, 2)), rng.normal(size=(count, 3))

    def loss_in_jax(weights, x, y):
        return jnp.mean((network_in_jax(weights, x) - y) ** 2)

    assert_allclose(loss(*data), loss_in_jax(weights, *data), rtol=1e-5)
    gradient = derivative(loss, [arrays(*arrays_used), X, Y])
    if compiled:
        gradient = jit(gradient)
    d_params, d_x, d_y = gradient(*data)
    expected, e_x, e_y = jax.grad(loss_in_jax, argnums=(0, 1, 2))(
        weights, *map(jnp.asarray, data)
    )
    assert_allclose(d_params, np.concatenate([e.ravel() for e in expected]), atol=1e-6)
    assert_allclose(d_x, e_x, atol=1e-6)
    assert_allclose(d_y, e_y, atol=1e-6)


def test_output_shapes():
    """`shape=()` gives one number per point, and `shape=8` gives 8 numbers."""
    p = argument(shape=2)
    number, vector = nn.linear(p, shape=()), nn.linear(p, 8)
    assert number.w.value.shape == (2,)
    assert number.b.value.shape == ()
    assert number(np.ones((5, 2))).shape == (5,)
    assert vector.w.value.shape == (2, 8)
    assert vector(np.ones((5, 2))).shape == (5, 8)


def test_init():
    """`nn.init` draws weights within the expected limits.

    Another seed gives other weights, and the same seed gives the same ones again.
    """
    model, layer1, _ = make_network()
    first = layer1.w.value
    assert np.abs(first).max() <= 2**-0.5
    nn.init(model, seed=1)
    assert not np.allclose(layer1.w.value, first)
    nn.init(model, seed=0)
    assert_allclose(layer1.w.value, first)


def test_init_keeps_other_arrays():
    """`nn.init` only changes weights of layers, not arrays made by the user."""
    k = array(3.0)
    nn.init(k * nn.linear(argument(shape=2), shape=()), seed=0)
    assert_allclose(k.value, 3)


def test_activation_functions():
    """The activation functions match their formulas."""
    x = argument(shape=3)
    values = np.array([-1.0, 0.0, 2.0])
    assert_allclose(nn.relu(x)(values), [0, 0, 2])
    assert_allclose(nn.sigmoid(x)(values), 1 / (1 + np.exp(-values)), rtol=1e-6)
    expected = values - np.log(np.exp(values).sum())
    assert_allclose(nn.log_softmax(x)(values), expected, rtol=1e-6)


def test_linear_errors():
    """Each input that a layer can't use gives an error that says what is wrong."""
    with pytest.raises(TypeError, match="function"):
        nn.linear(array([1.0, 2.0]), 3)
    with pytest.raises(ValueError, match="number of features"):
        nn.linear(argument(), 3)
    with pytest.raises(ValueError, match="array of features"):
        nn.linear(argument(shape=()), 3)
    with pytest.raises(ValueError, match="at most one axis"):
        nn.linear(argument(shape=2), (2, 3))


def test_solves_an_equation():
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
    grad, direction = jit(derivative(loss, params)), adam(params)
    for _ in range(1000):
        params.value -= 0.01 * direction(grad(*data))
    assert_allclose(k.value, 0.7, atol=0.01)
    assert_allclose(u(points), data[2], atol=0.01)
