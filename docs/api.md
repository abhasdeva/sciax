# API reference

All functions are imported from `sciax`, except for those for neural networks, which are
in `sciax.nn`.

An expression that contains arguments is a **function** and can be called. Any other
expression is an **array** and has a value. Arrays can be printed, iterated over, and
converted to a number with `float`. `.value` returns the value as a JAX array. It can be
set for arrays created with `array`, with `arrays`, or by a layer.

## Building expressions

```{eval-rst}
.. autofunction:: sciax.argument
.. autofunction:: sciax.array
.. autofunction:: sciax.arrays
```

## Derivatives and training

```{eval-rst}
.. autofunction:: sciax.derivative
.. autofunction:: sciax.jit
.. autofunction:: sciax.adam
.. autofunction:: sciax.ssbroyden
```

## Math functions

These work on functions, arrays, and numbers. They apply to each number separately,
except for `sum` and `mean`, which combine all the numbers of an array into one.

| Kind | Functions |
|---|---|
| Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Exponential and logarithmic | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| Powers and roots | `power`, `sqrt` |
| Rounding and sign | `abs`, `sign`, `ceil`, `floor`, `round` |
| Comparing two values | `maximum`, `minimum` |
| Combining an array | `sum`, `mean` |

The operators `+`, `-`, `*`, `/`, `**`, and `@` work too, where `@` is the matrix
product.

:::{note}
`abs`, `round`, and `sum` have the same names as functions that are built into Python.
Importing them replaces the built-in functions in that file.
:::

## Neural networks

```{eval-rst}
.. autofunction:: sciax.nn.linear
.. autofunction:: sciax.nn.init
.. autofunction:: sciax.nn.relu
.. autofunction:: sciax.nn.sigmoid
.. autofunction:: sciax.nn.log_softmax
```

## Custom operations

```{eval-rst}
.. autoclass:: sciax.Expr(op, args=())
```
