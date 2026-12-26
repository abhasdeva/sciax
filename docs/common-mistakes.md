---
file_format: mystnb
kernelspec:
  name: python3
---

# Common mistakes

Some mistakes give an error message. This page is mostly about the ones that don't,
because sciax can't know that you meant something else.

```{code-cell}
:tags: [remove-cell]

import jax

from sciax import argument, array, arrays, cos, derivative, jit, mean, nn, sin
```

## Using `model` instead of `model(X)` in a loss

`model` is a function of one point. If you subtract a whole dataset from it, each
point is compared with **all** the targets:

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

This model is perfect, so the loss should be 0. If a loss gives several numbers
instead of one, this is the likely reason.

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

Use `shape=()` for a network that gives a single number.

## Getting a matrix instead of slopes

Without a shape, an argument is one whole array. Its derivative tells you how every
output depends on every input, which is a matrix:

```{code-cell}
whole = argument()
number = argument(shape=())

print(derivative(sin(whole), whole)([0.0, 1.0]))
print(derivative(sin(number), number)([0.0, 1.0]))
```

Use `shape=()` to get the slope at each point.

## Using `jax.jit` instead of sciax's `jit`

`jax.jit` stores the values that the arrays have when it compiles the function, and
never looks at them again:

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

## Fitting a constant by accident

`arrays` joins every array in an expression, including those that you created for
constants:

```{code-cell}
gravity = array(9.81)
speed = array(0.0)

print(arrays(speed - gravity * x))
print(arrays(speed - 9.81 * x))
```

In the first case, training would change `gravity` too. Write constants as plain
numbers, or name the arrays that you want to fit, as in `arrays(speed)`.

## Changing an array without `.value`

`a = array(1.0)` creates a variable, and `a.value` is the number it holds right now. To
change it, set its value. Every expression that contains the variable follows:

```{code-cell}
a = array(1.0)
f = a * x

a.value -= 0.5
print(f(1.0))
```

`a = a - 0.5` does something else. It makes a new expression, and the name `a` now
refers to that one. Python does this without telling sciax, so `f` still uses the old
variable:

```{code-cell}
a = array(1.0)
f = a * x

a = a - 0.5
print("a:   ", a)
print("f(1):", f(1.0))
```

`a -= 0.5` would have the same effect, so sciax gives an error for it.

Only variables can be changed. Everything that you calculate from them is an
expression, even a single item:

```{code-cell}
prices = array([10.0, 20.0, 30.0])
total = prices[0] + prices[1] + prices[2]

first = prices[0]
first -= 5.0  # makes a new expression

print("first: ", first)
print("prices:", prices)
print("total: ", total)
```

`first` looks right, but the prices are the same as before. Change the variable
itself, and the total follows:

```{code-cell}
prices.value = [5.0, 20.0, 30.0]
print("total: ", total)
```

## Using the same position twice

Every input of a function needs its own position. This mistake does give an error:

```{code-cell}
try:
    argument(0) - argument(0)
except ValueError as error:
    print(error)
```

You can see the same message if you combine two functions that were written
separately. Call both with the same input first:

```{code-cell}
f = sin(argument(shape=()))
g = cos(argument(shape=()))

total = f(x) + g(x)
print(total(0.0))
```
