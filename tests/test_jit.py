"""Compiling functions that read and change arrays."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, arrays, derivative, jit, mean


def test_follows_changes():
    k = array(1.0)
    f = jit(k * argument(shape=()))
    assert_allclose(f(2.0), 2)
    k.value = 5.0
    assert_allclose(f(2.0), 10)


def test_changes_arrays():
    a, b = array(1.0), array(10.0)

    @jit
    def swap():
        a.value, b.value = b.value, a.value

    swap()
    assert_allclose([a.value, b.value], [10, 1])
    swap()
    assert_allclose([a.value, b.value], [1, 10])


def test_is_compiled_once():
    k = array(1.0)
    runs = []

    @jit
    def f(x):
        runs.append(1)
        return k * x

    f(1.0)
    first = len(runs)
    for i in range(5):
        k.value = float(i)
        assert_allclose(f(2.0), 2 * i)
    assert len(runs) == first


def test_training_step():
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


def test_passed_arrays_are_read_only():
    k = array(1.0)
    assert_allclose(jit(lambda q: q * 2)(k), 2)

    @jit
    def change(q):
        q.value = 3.0

    with pytest.raises(TypeError, match="passed as an argument"):
        change(k)


def test_arrays_are_restored_after_an_error():
    k = array(1.0)

    @jit
    def fail():
        k.value = 2.0
        raise KeyError("wrong")

    with pytest.raises(KeyError):
        fail()
    assert_allclose(k.value, 1)


def test_jax_jit_cannot_change_arrays():
    k = array(1.0)

    @jax.jit
    def change(v):
        k.value = v

    with pytest.raises(RuntimeError, match=r"sciax\.jit"):
        change(2.0)
