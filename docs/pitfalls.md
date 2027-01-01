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

from sciax import (
    argument, array, arrays, cos, derivative, jit, mean, nn, sin, sum
)
```

## A loss with one value for each point

`mean` averages the numbers of each point first. If the model gives several numbers, the
mean of the squared errors therefore still has one value for each point:

```{code-cell}
p = argument(0, shape=2)
y = argument(1, shape=3)
model = nn.linear(p, 3)

points = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
targets = np.ones((4, 3))

print("one mean: ", mean((model - y) ** 2)(points, targets))
print("two means:", mean(mean((model - y) ** 2))(points, targets))
```

The second `mean` goes over the points. With only one, an update of the parameters raises
an error, because the gradient does not have the same shape as the parameters.

## The sum of a single number

For a function with a single number for each point, `sum` goes over all the points. It
does not leave the number as it is:

```{code-cell}
x = argument()
u = x**2
slope = derivative(u, x)

print("with sum:   ", (sum(slope**2) - u)([1.0, 2.0, 3.0]))
print("without sum:", (slope**2 - u)([1.0, 2.0, 3.0]))
```

An expression that is written for any number of dimensions, such as the squared length of
a gradient, needs an argument with a shape. `shape=1` is a point with one number, and
`sum` then adds up the numbers of each point.

## A mean that changes with the other points

A mean over the points uses the points in the call. The result for one point is then
different if other points are passed with it:

```{code-cell}
centered = x - mean(x)

print(centered([1.0, 2.0, 6.0]))
print(centered(1.0))
```

In the second call, the mean of the only point is the point itself. A separate argument
keeps the points of the mean fixed:

```{code-cell}
x = argument(0)
data = argument(1)
centered = x - mean(data)

print(centered(1.0, [1.0, 2.0, 6.0]))
```

This is important for batch normalization, where a trained network is used with the mean
of the training data.

## Numbers in a column

A list of numbers and a column combine to a table, by the same rules as in NumPy. A loss
then compares each input with **all** targets:

```{code-cell}
x = argument(0)
y = argument(1)
loss = mean((2.0 * x - y) ** 2)
inputs = [1.0, 2.0, 3.0]

print("list:  ", loss(inputs, [2.0, 4.0, 6.0]))
print("column:", loss(inputs, [[2.0], [4.0], [6.0]]))
```

The model fits the data exactly, so the loss should be 0. For a NumPy array of shape
(n, 1), `targets[:, 0]` gives the list.

## Using `jax.jit` instead of Sciax's `jit`

`jax.jit` uses the values that the arrays have when the function is compiled, and ignores
later changes:

```{code-cell}
k = array(1.0)
f = k * argument()

compiled_by_jax = jax.jit(f)
compiled_by_sciax = jit(f)
compiled_by_jax(1.0), compiled_by_sciax(1.0)

k.value = 5.0
print("jax.jit:  ", compiled_by_jax(1.0))
print("sciax.jit:", compiled_by_sciax(1.0))
```

## Random numbers in a compiled function

Sciax has no functions for random numbers, except for `nn.init`. The examples use NumPy.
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

Like JAX, Sciax uses single precision by default, which is accurate to about 7 digits.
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

`a -= 0.5` would have the same effect, so Sciax raises an error for it.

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
f = sin(argument())
g = cos(argument())

total = f(x) + g(x)
print(total(0.0))
```
