"""Creating the inputs of functions, as points or as whole arrays."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sciax import argument, mean


def test_unpack_a_point():
    """With `shape=2`, the input is a point that can be unpacked into two numbers."""
    x, t = argument(shape=2)
    assert_allclose((x * t)([3.0, 5.0]), 15)


def test_index_a_point():
    """Indexing a point takes the same number out of every point of a batch."""
    p = argument(shape=2)
    assert_allclose((p[0] * p[1])([[3.0, 5.0], [1.0, 2.0]]), [15, 2])


def test_slice_a_point():
    """A slice of a point is a smaller point."""
    p = argument(shape=3)
    assert_allclose(p[1:]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), [[2, 3], [5, 6]])


def test_point_of_the_wrong_size():
    """A value that doesn't fit the shape of a point gives an error."""
    with pytest.raises(TypeError, match="must be points of shape"):
        argument(shape=2)([1.0, 2.0, 3.0])


def test_whole_array_has_no_batch():
    """Without a shape, the input is one array, and `mean` averages all its numbers."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert_allclose(mean(argument() ** 2)(data), 7.5)


def test_index_a_whole_array():
    """`X[0]` is the first row of an array, not the first number of every point."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert_allclose(argument()[0](data), [1, 2])


def test_whole_array_keeps_whole_numbers():
    """Whole numbers aren't converted, so that they can be used as labels or indices."""
    assert jnp.issubdtype(argument()(jnp.array([1, 2])).dtype, jnp.integer)


def test_negative_position():
    """Positions are counted from 0."""
    with pytest.raises(ValueError, match="position"):
        argument(-1)


def test_size_of_zero():
    """A point has at least one number."""
    with pytest.raises(ValueError, match="sizes"):
        argument(shape=0)


@pytest.mark.parametrize("shape", [None, ()])
def test_only_points_can_be_unpacked(shape):
    """Unpacking a whole array or a single number gives an error, and never hangs."""
    with pytest.raises(TypeError, match="can't unpack"):
        iter(argument(shape=shape))


def test_index_a_single_number():
    """A single number has no items."""
    with pytest.raises(TypeError, match="can't index"):
        argument(shape=())[0]
