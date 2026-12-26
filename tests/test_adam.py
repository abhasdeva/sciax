"""Adam, compared with a separate version of its formula."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import adam, array, arrays, jit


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
def test_formula(compiled, settings):
    """`adam` gives the same directions as the formula written in NumPy.

    It is compared over 50 random gradients of very different sizes, with the usual and
    with other settings, and with and without `jit`. The parameters must not change,
    because `adam` only computes directions.
    """
    params = arrays(array(1.0), array([2.0, 3.0, 4.0]))
    direction = adam(params, *settings)
    if compiled:
        direction = jit(direction)
    expected = adam_in_numpy(*settings)
    rng = np.random.default_rng(0)
    for _ in range(50):
        gradient = rng.normal(size=4) * [1, 10, 0.1, 100]
        assert_allclose(direction(gradient), expected(gradient), rtol=1e-3)
    assert_allclose(params.value, [1, 2, 3, 4])


def test_wrong_shape():
    """A gradient that doesn't have the shape of the parameters gives an error."""
    with pytest.raises(ValueError, match="gradient has shape"):
        adam(array([1.0, 2.0]))(1.0)
