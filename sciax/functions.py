import jax.numpy as jnp

from .expr import Expr


def _wrap_unary(op):
    return lambda expr: Expr(op, (expr,))


def _wrap_binary(op):
    return lambda expr1, expr2: Expr(op, (expr1, expr2))


def constant(value):
    """Create an expression node that always returns a constant value.
    
    Useful for replacing variables with fixed values in expressions.
    
    Example:
        x, y = Expr(None), Expr(None)
        f = x**2 + y**2
        f_at_y3 = replace(f, {y: constant(3.0)})
        result = f_at_y3(2.0)  # Evaluates 2**2 + 3**2 = 13
    """
    return Expr(lambda: value, ())


# Trigonometric functions
sin = _wrap_unary(jnp.sin)
cos = _wrap_unary(jnp.cos)
tan = _wrap_unary(jnp.tan)

# Inverse trigonometric functions
asin = _wrap_unary(jnp.arcsin)
acos = _wrap_unary(jnp.arccos)
atan = _wrap_unary(jnp.arctan)

# Hyperbolic functions
sinh = _wrap_unary(jnp.sinh)
cosh = _wrap_unary(jnp.cosh)
tanh = _wrap_unary(jnp.tanh)

# Inverse hyperbolic functions
asinh = _wrap_unary(jnp.arcsinh)
acosh = _wrap_unary(jnp.arccosh)
atanh = _wrap_unary(jnp.arctanh)

# Exponential and logarithmic functions
exp = _wrap_unary(jnp.exp)
exp2 = _wrap_unary(jnp.exp2)
expm1 = _wrap_unary(jnp.expm1)
log = _wrap_unary(jnp.log)
log2 = _wrap_unary(jnp.log2)
log10 = _wrap_unary(jnp.log10)
log1p = _wrap_unary(jnp.log1p)
sqrt = _wrap_unary(jnp.sqrt)

# Absolute value, sign, and rounding functions
abs = _wrap_unary(jnp.abs)
sign = _wrap_unary(jnp.sign)
ceil = _wrap_unary(jnp.ceil)
floor = _wrap_unary(jnp.floor)
round = _wrap_unary(jnp.round)

# Reduction functions
sum = _wrap_unary(jnp.sum)
mean = _wrap_unary(jnp.mean)

# Binary functions
atan2 = _wrap_binary(jnp.arctan2)
maximum = _wrap_binary(jnp.maximum)
minimum = _wrap_binary(jnp.minimum)
power = _wrap_binary(jnp.power)


__all__ = [
    # Utilities
    "constant",
    # Trigonometric
    "sin", "cos", "tan",
    # Inverse trigonometric
    "asin", "acos", "atan",
    # Hyperbolic
    "sinh", "cosh", "tanh",
    # Inverse hyperbolic
    "asinh", "acosh", "atanh",
    # Exponential and logarithmic
    "exp", "exp2", "expm1",
    "log", "log2", "log10", "log1p",
    "sqrt",
    # Absolute, sign, and rounding
    "abs", "sign",
    "ceil", "floor", "round",
    # Reductions
    "sum", "mean",
    # Binary functions
    "atan2", "maximum", "minimum", "power",
]