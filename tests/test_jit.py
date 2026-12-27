"""Compiling functions that read and change arrays."""

import jax
import pytest
from numpy.testing import assert_allclose

from sciax import argument, array, jit


def test_follows_changes():
    """A compiled function uses the current value of an array.

    `jax.jit` would keep the value from when it was compiled. That is why sciax has its
    own version.
    """
    k = array(1.0)
    f = jit(k * argument(shape=()))
    assert_allclose(f(2.0), 2)
    k.value = 5.0
    assert_allclose(f(2.0), 10)


def test_changes_arrays():
    """A compiled function can change arrays, here by swapping their values."""
    a, b = array(1.0), array(10.0)

    @jit
    def swap():
        a.value, b.value = b.value, a.value

    swap()
    assert_allclose([a.value, b.value], [10, 1])
    swap()
    assert_allclose([a.value, b.value], [1, 10])


def test_is_compiled_once():
    """Changing an array doesn't compile the function again.

    The Python code only runs while the function is compiled, so `runs` counts how often
    that happens.
    """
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


def test_pass_an_array():
    """An array can be passed to a compiled function, which then returns numbers."""
    assert_allclose(jit(lambda q: q * 2)(array(1.0)), 2)


def test_passed_arrays_are_read_only():
    """An array passed as an argument can't be changed.

    The function only sees a copy, so a change would be lost without anyone noticing.
    """

    @jit
    def change(q):
        q.value = 3.0

    with pytest.raises(TypeError, match="passed as an argument"):
        change(array(1.0))


def test_arrays_are_restored_after_an_error():
    """If a compiled function fails, the arrays keep the values they had before."""
    k = array(1.0)

    @jit
    def fail():
        k.value = 2.0
        raise KeyError("wrong")

    with pytest.raises(KeyError):
        fail()
    assert_allclose(k.value, 1)


def test_jax_jit_cannot_change_arrays():
    """Changing an array in `jax.jit` gives an error that names sciax's `jit`."""
    k = array(1.0)

    @jax.jit
    def change(v):
        k.value = v

    with pytest.raises(RuntimeError, match=r"sciax\.jit"):
        change(2.0)
