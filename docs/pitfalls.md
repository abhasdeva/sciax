---
file_format: mystnb
kernelspec:
  name: python3
---

# Pitfalls

Most of the pitfalls on this page give a wrong result and no error message, because the
code is valid but has a different meaning than intended.

```{code-cell}
:tags: [remove-cell]

import jax
import numpy as np

from sciax import argument, array, arrays, cos, derivative, jit, mean, nn, sin
```

## Using `model` instead of `model(X)` in a loss

`model` is a function of one point. In `model - Y`, each point is compared with **all**
targets:

```{code-cell}
x = argument(shape=())
model = 2.0 * x

X = argument(0)
Y = argument(1)
inputs = [1.0, 2.0, 3.0]
targets = [2.0, 4.0, 6.0]

wrong = mean((model - Y) ** 2)
right = mean((model(X) - Y) ** 2)

print("model:   ", wrong(inputs, targets))
print("model(X):", right(inputs, targets))
```

The model fits the data exactly, so the loss should be 0. A loss that returns several
numbers instead of one usually has this cause.

## An output of length 1 instead of a number

`nn.linear(p, 1)` gives an array that contains one number. For three points, that is
a 3×1 array, and subtracting a list of 3 targets from it gives a 3×3 array:

```{code-cell}
p = argument(shape=2)
points = [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

one_long = nn.linear(p, 1)
number = nn.linear(p, shape=())

print("shape 1: ", (one_long(X) - Y)(points, targets).shape)
print("shape (): ", (number(X) - Y)(points, targets).shape)
```

A network with a single number as its output needs `shape=()`.

## Getting a matrix instead of slopes

Without a shape, an argument is one whole array. The derivative with respect to it
contains the dependence of every output on every input, which is a matrix:

```{code-cell}
whole = argument()
number = argument(shape=())

print(derivative(sin(whole), whole)([0.0, 1.0]))
print(derivative(sin(number), number)([0.0, 1.0]))
```

With `shape=()`, the result is the slope at each point.

## Using `jax.jit` instead of sciax's `jit`

`jax.jit` uses the values that the arrays have when the function is compiled, and ignores
later changes:

```{code-cell}
k = array(1.0)
f = k * argument(shape=())

compiled_by_jax = jax.jit(f)
compiled_by_sciax = jit(f)
compiled_by_jax(1.0), compiled_by_sciax(1.0)

k.value = 5.0
print("jax.jit:  ", compiled_by_jax(1.0))
print("sciax.jit:", compiled_by_sciax(1.0))
```

## Random numbers in a compiled function

sciax has no functions for random numbers, except for `nn.init`. The examples use NumPy.
Its random numbers must be created outside of compiled functions, because `jit` runs the
Python code only while it compiles the function:

```{code-cell}
rng = np.random.default_rng(0)
k = array(0.0)

inside = jit(lambda: k.value + rng.uniform())
print("inside: ", inside(), inside(), inside())

passed = jit(lambda number: k.value + number)
print("passed: ", passed(rng.uniform()), passed(rng.uniform()))
```

New random points for each training step are therefore passed to the compiled gradient, as
in [](examples/nonlinear-pdes.md).

## Single precision

Like JAX, sciax uses single precision by default, which is accurate to about 7 digits.
Smaller differences are lost:

```{code-cell}
print((x + 1e-9 - 1)(1.0))
```

Double precision has to be switched on for the whole program, before any array is created:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

The environment variable `JAX_ENABLE_X64=1` has the same effect.

## Fitting a constant by accident

`arrays` joins every array in an expression, including those that represent constants:

```{code-cell}
gravity = array(9.81)
speed = array(0.0)

print(arrays(speed - gravity * x))
print(arrays(speed - 9.81 * x))
```

In the first case, training would change `gravity` as well. Constants should be plain
numbers. Alternatively, the arrays to be fitted can be named, as in `arrays(speed)`.

## Changing an array without `.value`

`a = array(1.0)` creates a variable, and `a.value` is its current value. Setting the value
changes every expression that contains the variable:

```{code-cell}
a = array(1.0)
f = a * x

a.value -= 0.5
print(f(1.0))
```

`a = a - 0.5` has a different effect. It creates a new expression and assigns it to the
name `a`. The variable itself does not change, and `f` still refers to it:

```{code-cell}
a = array(1.0)
f = a * x

a = a - 0.5
print("a:   ", a)
print("f(1):", f(1.0))
```

`a -= 0.5` would have the same effect, so sciax raises an error for it.

Only variables can be changed. Everything computed from them is an expression, including
single items:

```{code-cell}
prices = array([10.0, 20.0, 30.0])
total = prices[0] + prices[1] + prices[2]

first = prices[0]
first -= 5.0  # makes a new expression

print("first: ", first)
print("prices:", prices)
print("total: ", total)
```

`first` has the expected value, but the prices are unchanged. Setting the value of the
variable changes the total as well:

```{code-cell}
prices.value = [5.0, 20.0, 30.0]
print("total: ", total)
```

## Using the same position twice

Every argument of a function needs its own position. This mistake raises an error:

```{code-cell}
try:
    argument(0) - argument(0)
except ValueError as error:
    print(error)
```

The same error occurs when two separately defined functions are combined. Calling both
with the same argument first avoids it:

```{code-cell}
f = sin(argument(shape=()))
g = cos(argument(shape=()))

total = f(x) + g(x)
print(total(0.0))
```
