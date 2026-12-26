import jax
import jax.numpy as jnp

from .array import ArrayValue, arrays
from .expr import Expr, ExprT, Function


class Linear(Function):
    """The output of a linear layer, which also gives access to its weights.

    Create it with `linear`.

    Attributes:
        w: Weights, an array of shape (in_features, *shape), where shape is the shape
            of the output.
        b: Biases, an array with the shape of the output.
    """

    def __init__(self, expr: Expr, w: ArrayValue, b: ArrayValue) -> None:
        """Create the function `expr @ w + b`."""
        super().__init__(jnp.add, (expr @ w, b))
        self.w = w
        self.b = b


def linear(expr: Expr, shape: int | tuple[int, ...]) -> Linear:
    """Apply a linear layer, `expr @ w + b`.

    The weights start at zero, which can't be trained in networks with several
    layers. Call `nn.init` to draw them uniformly between -1/sqrt(in_features) and
    1/sqrt(in_features).

    Args:
        expr: Input of the layer, a function of arguments with a shape. For each
            point, its value must be an array whose last axis holds the input features.
        shape: Shape of the output for each point, where a whole number n means an
            array of n numbers and `()` means a single number.

    Returns:
        The output of the layer. Its weights are its attributes `w` and `b`.

    Raises:
        TypeError: If expr doesn't contain arguments.
        ValueError: If shape has more than one axis, the value of expr is a single
            number, or an argument in it has no shape.

    Example:
        x = argument(shape=2)
        layer1 = nn.linear(x, 8)
        layer2 = nn.linear(tanh(layer1), 1)
        nn.init(layer2, seed=0)
        params = [layer1.w, layer1.b, layer2.w, layer2.b]
    """
    if not isinstance(expr, Function):
        raise TypeError("linear needs a function of arguments")
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if len(shape) > 1:
        raise ValueError(f"the output can have at most one axis, got shape {shape}")

    def evaluate(*points: jax.Array) -> jax.Array:
        return expr._evaluate(dict(zip(expr._variables, points)))

    # Trace one point to get the shape without computing any values.
    dtype = jnp.result_type(float)
    points = []
    for v in expr._variables:
        if v.shape is None:
            raise ValueError(
                "linear needs to know the number of features; give the argument a "
                f"shape, such as argument({v.position}, shape=2)"
            )
        points.append(jax.ShapeDtypeStruct(v.shape, dtype))
    in_shape = jax.eval_shape(evaluate, *points).shape
    if not in_shape:
        raise ValueError(
            "linear needs an array of features, got a single number; "
            "for one input number, use argument(shape=1)"
        )
    in_features = in_shape[-1]
    bound = in_features**-0.5

    def initializer(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        return jax.random.uniform(key, shape, minval=-bound, maxval=bound)

    w = ArrayValue(jnp.zeros((in_features, *shape)), initializer)
    b = ArrayValue(jnp.zeros(shape), initializer)
    return Linear(expr, w, b)


def init(expr: Expr, seed: int) -> None:
    """Give the weights in an expression random starting values, in place.

    Args:
        expr: Expression whose weights to set, usually a network. Arrays created
            with `array` keep their value.
        seed: Whole number that determines the random values. The same seed
            always gives the same values.
    """
    found = arrays(expr).args
    for a, k in zip(found, jax.random.split(jax.random.key(seed), len(found))):
        if a.initializer is not None:
            a.value = a.initializer(k, a.value.shape)


def relu(expr: ExprT) -> ExprT:
    """Apply the rectified linear unit, `maximum(expr, 0)`, elementwise."""
    return Expr(jax.nn.relu, (expr,))


def sigmoid(expr: ExprT) -> ExprT:
    """Apply the logistic function, `1 / (1 + exp(-expr))`, elementwise."""
    return Expr(jax.nn.sigmoid, (expr,))


def log_softmax(expr: ExprT) -> ExprT:
    """Return the logarithm of the softmax of expr over its last axis."""
    return Expr(jax.nn.log_softmax, (expr,))


__all__ = ["Linear", "init", "linear", "log_softmax", "relu", "sigmoid"]
