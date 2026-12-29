"""The optimizers, compared with separate formulas and known solutions."""

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, arrays, exp, jit, mean, nn, optim, sum

# Adam


def adam_in_numpy(beta1, beta2, epsilon):
    """Return the same kind of function as `adam`, written directly from the formula."""
    m = v = step = 0

    def direction(g):
        nonlocal m, v, step
        step += 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        return m / (1 - beta1**step) / (np.sqrt(v / (1 - beta2**step)) + epsilon)

    return direction


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("settings", [(0.9, 0.999, 1e-8), (0.5, 0.9, 1e-3)])
def test_adam_formula(compiled, settings):
    """`adam` gives the same directions as the formula written in NumPy.

    It is compared over 50 random gradients of very different sizes, with the usual and
    with other settings, and with and without `jit`. The parameters must not change,
    because `adam` only computes directions.
    """
    params = arrays(array(1.0), array([2.0, 3.0, 4.0]))
    direction = optim.adam(params, *settings)
    if compiled:
        direction = jit(direction)
    expected = adam_in_numpy(*settings)
    rng = np.random.default_rng(0)
    for _ in range(50):
        gradient = rng.normal(size=4) * [1, 10, 0.1, 100]
        assert_allclose(direction(gradient), expected(gradient), rtol=1e-3)
    assert_allclose(params.value, [1, 2, 3, 4])


def test_adam_wrong_shape():
    """A gradient that doesn't have the shape of the parameters gives an error."""
    with pytest.raises(ValueError, match="gradient has shape"):
        optim.adam(array([1.0, 2.0]))(1.0)


# Self-scaled Broyden


@pytest.mark.parametrize("compiled", [False, True])
def test_rosenbrock_function(compiled):
    """The minimum of the Rosenbrock function is found, with and without `jit`.

    This function is a standard test for optimizers, because its minimum lies in a long
    curved valley. All 10 numbers are 1 there. It doesn't depend on data, so the loss is
    an array.
    """
    z = array(np.full(10, -1.2))
    loss = sum(100 * (z[1:] - z[:-1] ** 2) ** 2 + (1 - z[:-1]) ** 2)
    step = optim.ssbroyden(loss, z)

    def update():
        z.value -= step()

    if compiled:
        update = jit(update)
    for _ in range(200):
        update()
    assert_allclose(z.value, np.ones(10), atol=1e-3)


def test_least_squares():
    """A linear fit gives the same result as solving the least-squares problem.

    The loss is a function of the data here, which is passed as arrays and as lists. The
    parameters are arrays of different shapes, joined with `arrays`.
    """
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(30, 3))
    targets = inputs @ [1.0, -2.0, 0.5] + 4 + rng.normal(size=30)
    weights, offset = array(np.zeros(3)), array(0.0)
    X, Y = argument(0), argument(1)
    params = arrays(weights, offset)
    step = optim.ssbroyden(mean((X @ weights + offset - Y) ** 2), params)
    for _ in range(30):
        params.value -= step(inputs, targets.tolist())

    matrix = np.column_stack([inputs, np.ones(30)])
    expected = np.linalg.lstsq(matrix, targets)[0]
    assert_allclose(weights.value, expected[:3], atol=1e-4)
    assert_allclose(offset.value, expected[3], atol=1e-4)


@pytest.mark.parametrize("compiled", [False, True])
def test_data_in_arrays(compiled):
    """Data created with `array` can be passed, with and without `jit`.

    The mean of the data minimizes the loss.
    """
    k = array(0.0)
    data = array([1.0, 2.0, 6.0])
    step = optim.ssbroyden(mean((k - argument()) ** 2), k)

    def update(values):
        k.value -= step(values)

    if compiled:
        update = jit(update)
    for _ in range(10):
        update(data)
    assert_allclose(k.value, 3, atol=1e-4)


def test_never_increases_the_loss():
    """No step makes the loss larger, including steps at the limit of the precision.

    The loss of a small network is compared before and after each of 150 steps. It ends
    near 1e-8, so the errors of the model are near 1e-4. Single precision gives them only
    to about 1e-7, which changes the loss by up to about 1e-10.
    """
    x = argument(shape=1)
    model = nn.linear(nn.sigmoid(nn.linear(x, 5)), shape=())
    nn.init(model, seed=0)
    X, Y = argument(0), argument(1)
    loss = jit(mean((model(X) - Y) ** 2))
    inputs = jnp.linspace(-1, 1, 20)[:, None]
    targets = jnp.sin(3 * inputs[:, 0])
    params = arrays(model)
    step = optim.ssbroyden(mean((model(X) - Y) ** 2), params)
    losses = [float(loss(inputs, targets))]
    for _ in range(150):
        params.value -= step(inputs, targets)
        losses.append(float(loss(inputs, targets)))
    assert np.max(np.diff(losses)) < 1e-10
    assert losses[-1] < 1e-3 * losses[0]


def test_only_computes_the_step():
    """Computing a step changes neither the parameters nor other arrays in the loss."""
    a, b = array(3.0), array([1.0, 2.0])
    step = optim.ssbroyden(sum((a * b - 1) ** 2), a)
    assert step().shape == ()
    assert_allclose(a.value, 3)
    assert_allclose(b.value, [1, 2])


def test_follows_changes_of_other_arrays():
    """A step uses the current values of arrays that aren't fitted.

    The minimum of (a - target)^2 moves with the target, which changes after 10 steps.
    """
    a, target = array(0.0), array(1.0)
    step = optim.ssbroyden((a - target) ** 2, a)
    for expected in (1.0, 5.0):
        target.value = expected
        for _ in range(10):
            a.value -= step()
        assert_allclose(a.value, expected, atol=1e-4)


def test_zero_at_the_minimum():
    """At the minimum, the step is zero and not a division by zero."""
    a = array([1.0, 2.0])
    step = optim.ssbroyden(sum((a - array([1.0, 2.0]).value) ** 2), a)
    for _ in range(3):
        assert_allclose(step(), [0, 0])


def test_double_precision():
    """In double precision, the solution is found far beyond single precision.

    JAX sets the precision for a whole program, so this runs in a separate one. It fits
    exp(-k*x) to data with k = 0.7.
    """
    code = """
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from sciax import argument, array, exp, mean, optim
k = array(0.0)
x = argument(0)
times = np.linspace(0, 3, 20)
step = optim.ssbroyden(mean((exp(-k * x) - np.exp(-0.7 * times)) ** 2), k)
for _ in range(30):
    k.value -= step(times)
assert abs(float(k) - 0.7) < 1e-10, float(k)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_loss_with_several_numbers():
    """A loss that isn't a single number gives an error that says what to do."""
    k = array(1.0)
    step = optim.ssbroyden(exp(-k * argument()), k)
    with pytest.raises(ValueError, match="combine its numbers with mean or sum"):
        step([1.0, 2.0])


def test_params_that_are_not_an_array():
    """Parameters computed from other arrays give an error, as they can't be set."""
    k = array(1.0)
    square = k**2
    with pytest.raises(TypeError, match="created with array or arrays"):
        optim.ssbroyden(square + 1, square)


def test_params_that_are_not_in_the_loss():
    """Parameters that the loss doesn't contain give an error."""
    with pytest.raises(ValueError, match="wrt doesn't appear"):
        optim.ssbroyden(array(1.0) ** 2, array(1.0))
