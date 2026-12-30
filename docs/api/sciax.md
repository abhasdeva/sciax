# sciax

## Building expressions

```{eval-rst}
.. autofunction:: sciax.argument
.. autofunction:: sciax.array
.. autofunction:: sciax.arrays
```

## Derivatives and compilation

```{eval-rst}
.. autofunction:: sciax.derivative
.. autofunction:: sciax.jit
```

(math-functions)=
## Math functions

These work on functions, arrays, and numbers, and apply to each number separately.

| Kind | Functions |
|---|---|
| Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Exponential and logarithmic | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| Powers and roots | `power`, `sqrt` |
| Rounding and sign | `abs`, `sign`, `ceil`, `floor`, `round` |
| Comparing two values | `maximum`, `minimum` |

The operators `+`, `-`, `*`, `/`, `**`, and `@` work too, where `@` is the matrix
product.

:::{note}
`abs`, `round`, and `sum` have the same names as functions that are built into Python.
Importing them replaces the built-in functions in that file.
:::

## Sums and means

```{eval-rst}
.. autofunction:: sciax.sum
.. autofunction:: sciax.mean
```

## Custom operations

The operation of an `Expr` is applied to the values for one point.

```{eval-rst}
.. autoclass:: sciax.Expr(op, args=())
```
