"""Creating the inputs of functions, as single numbers or as points."""

import pytest
from numpy.testing import assert_allclose

from sciax import argument


def test_single_number():
    """Without a shape, the input is a single number, and a list is several of them."""
    x = argument()
    assert_allclose((x**2)(3.0), 9)
    assert_allclose((x**2)([1.0, 2.0, 3.0]), [1, 4, 9])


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


def test_index_a_matrix():
    """A point can also be a matrix, which is indexed like a matrix in NumPy."""
    m = argument(shape=(2, 3))
    value = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert_allclose(m[1](value), [4, 5, 6])
    assert_allclose(m[1, 0](value), 4)


def test_negative_position():
    """Positions are counted from 0."""
    with pytest.raises(ValueError, match="position"):
        argument(-1)


def test_size_of_zero():
    """A point has at least one number."""
    with pytest.raises(ValueError, match="sizes"):
        argument(shape=0)


@pytest.mark.parametrize("shape", [(), (2, 2)])
def test_only_points_can_be_unpacked(shape):
    """Unpacking a single number or a matrix gives an error, and never hangs."""
    with pytest.raises(TypeError, match="can't unpack"):
        iter(argument(shape=shape))


def test_index_a_single_number():
    """A single number has no items."""
    with pytest.raises(TypeError, match="can't index"):
        argument()[0]
