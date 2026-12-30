"""Layers and networks, compared with the same network in plain JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, derivative, jit, mean, nn


def make_network(p):
    """Create a small network with two layers and random weights for the input p."""
    layer1 = nn.linear(p, 8)
    layer2 = nn.linear(nn.relu(layer1), 3)
    model = nn.sigmoid(layer2)
    nn.init(model, seed=0)
    return model, layer1, layer2


def network_in_jax(weights, x):
    """Compute the same network in plain JAX, as an independent reference."""
    w1, b1, w2, b2 = weights
    return jax.nn.sigmoid(jax.nn.relu(x @ w1 + b1) @ w2 + b2)


def loss_in_jax(weights, x, y):
    """Compute the mean squared error of the network in plain JAX."""
    return jnp.mean((network_in_jax(weights, x) - y) ** 2)


def make_data(count):
    """Return random inputs and targets, always the same for the same count."""
    rng = np.random.default_rng(0)
    inputs, targets = rng.normal(size=(count, 2)), rng.normal(size=(count, 3))
    return jnp.array(inputs), jnp.array(targets)


@pytest.mark.parametrize("count", [4, 7])
def test_loss(count):
    """The loss is the same as in plain JAX, for any number of points."""
    model, layer1, layer2 = make_network(argument(shape=2))
    loss = mean(mean((model - argument(1, shape=3)) ** 2))
    weights = [layer1.w.value, layer1.b.value, layer2.w.value, layer2.b.value]
    data = make_data(count)
    assert_allclose(loss(*data), loss_in_jax(weights, *data), rtol=1e-5)


@pytest.mark.parametrize("compiled", [False, True])
def test_gradients(compiled):
    """The gradients for weights, inputs, and targets are the same as in plain JAX."""
    x, y = argument(0, shape=2), argument(1, shape=3)
    model, layer1, layer2 = make_network(x)
    params = [layer1.w, layer1.b, layer2.w, layer2.b]
    gradients = derivative(mean(mean((model - y) ** 2)), [*params, x, y])
    if compiled:
        gradients = jit(gradients)
    data = make_data(4)
    d_weights, d_x, d_y = jax.grad(loss_in_jax, argnums=(0, 1, 2))(
        [p.value for p in params], *data
    )
    for result, expected in zip(gradients(*data), [*d_weights, d_x, d_y], strict=True):
        assert_allclose(result, expected, atol=1e-6)


@pytest.mark.parametrize("shape", [(), (8,)])
def test_output_shape(shape):
    """`shape=()` gives one number for each point, and `shape=8` gives 8 numbers."""
    layer = nn.linear(argument(shape=2), shape)
    assert layer.w.value.shape == (2, *shape)
    assert layer.b.value.shape == shape
    assert layer(np.ones((5, 2))).shape == (5, *shape)


def test_output_is_a_single_number_by_default():
    """Without a shape, the output can be compared with a plain list of targets."""
    layer = nn.linear(argument(shape=2))
    assert layer(np.ones((5, 2))).shape == (5,)


def test_input_of_a_single_number():
    """A single number is one feature, so the layer computes x*w + b."""
    layer = nn.linear(argument(), 3)
    layer.w.value, layer.b.value = [[1.0, 2.0, 3.0]], [0.5, 0.0, 0.0]
    assert_allclose(layer([2.0, 4.0]), [[2.5, 4, 6], [4.5, 8, 12]])


def test_init_limits():
    """Random weights lie between -1/sqrt(n) and 1/sqrt(n) for n input numbers."""
    _, layer1, _ = make_network(argument(shape=2))
    assert 0 < np.abs(layer1.w.value).max() <= 2**-0.5


def test_init_seed():
    """The same seed gives the same weights again, and another seed gives others."""
    model, layer1, _ = make_network(argument(shape=2))
    first = layer1.w.value
    nn.init(model, seed=1)
    assert not np.allclose(layer1.w.value, first)
    nn.init(model, seed=0)
    assert_allclose(layer1.w.value, first)


def test_init_keeps_other_arrays():
    """`nn.init` only changes weights of layers, not arrays made by the user."""
    k = array(3.0)
    nn.init(k * nn.linear(argument(shape=2)), seed=0)
    assert_allclose(k.value, 3)


def test_relu():
    """`relu` replaces negative numbers by zero."""
    assert_allclose(nn.relu(argument())([-1.0, 0.0, 2.0]), [0, 0, 2])


def test_sigmoid():
    """`sigmoid` is 1 / (1 + exp(-x))."""
    x = np.array([-1.0, 0.0, 2.0])
    assert_allclose(nn.sigmoid(argument())(x), 1 / (1 + np.exp(-x)), rtol=1e-6)


def test_log_softmax():
    """`log_softmax` is x - log(sum(exp(x))), for each point separately."""
    x = np.array([[-1.0, 0.0, 2.0], [1.0, 1.0, 1.0]])
    expected = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    assert_allclose(nn.log_softmax(argument(shape=3))(x), expected, rtol=1e-6)


def test_linear_needs_a_function():
    """A layer without an input would only give constants."""
    with pytest.raises(TypeError, match="function"):
        nn.linear(array([1.0, 2.0]), 3)


def test_linear_output_has_at_most_one_axis():
    """The output is a single number or an array of numbers, never a matrix."""
    with pytest.raises(ValueError, match="at most one axis"):
        nn.linear(argument(shape=2), (2, 3))
