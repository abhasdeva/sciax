import jax
import jax.numpy as jnp

from .expr import Expr, Function
from .array import ArrayValue


class Linear(Function):
    """The output of a linear layer, which also gives access to its weights.

    Create it with `linear`.

    Attributes:
        w: Weights, an array of shape (in_features, out_features).
        b: Biases, an array of shape (out_features,).
    """

    def __init__(self, expr: Expr, w: ArrayValue, b: ArrayValue) -> None:
        """Create the function `expr @ w + b`."""
        super().__init__(jnp.add, (expr @ w, b))
        self.w = w
        self.b = b


def linear(expr: Expr, out_features: int) -> Linear:
    """Apply a linear layer, `expr @ w + b`.

    The weights start at zero, which can't be trained in networks with several
    layers. Call `init` to draw them uniformly between -1/sqrt(in_features) and
    1/sqrt(in_features).

    Args:
        expr: Input of the layer, a function of coordinates. For each point, its
            value must be an array whose last axis holds the input features.
        out_features: Length of the output.

    Returns:
        The output of the layer, with out_features as the last axis. Its weights
        are its attributes `w` and `b`.

    Raises:
        TypeError: If expr doesn't contain coordinates.
        ValueError: If the value of expr is a single number.

    Example:
        x = coordinates(2)
        layer1 = linear(x, 8)
        layer2 = linear(tanh(layer1), 1)
        init(layer2, seed=0)
        params = [layer1.w, layer1.b, layer2.w, layer2.b]
    """
    if not isinstance(expr, Function):
        raise TypeError("linear needs a function of coordinates")

    def evaluate(*points: jax.Array) -> jax.Array:
        return jnp.asarray(expr._evaluate(dict(zip(expr._variables, points))))

    # Trace one point to get the shape without computing any values.
    dtype = jnp.result_type(float)
    points = (jax.ShapeDtypeStruct(v.shape, dtype) for v in expr._variables)
    shape = jax.eval_shape(evaluate, *points).shape
    if not shape:
        raise ValueError(
            "linear needs an array of features, got a single number; "
            "for one input number, use coordinates(1)"
        )
    in_features = shape[-1]
    bound = in_features**-0.5

    def initializer(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        return jax.random.uniform(key, shape, minval=-bound, maxval=bound)

    w = ArrayValue(jnp.zeros((in_features, out_features)), initializer)
    b = ArrayValue(jnp.zeros((out_features,)), initializer)
    return Linear(expr, w, b)


__all__ = ["Linear", "linear"]
