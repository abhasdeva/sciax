---
file_format: mystnb
kernelspec:
  name: python3
---

# Regression

Regression estimates the parameters of a model from data. In sciax, parameters are
variables that formulas refer to. An expression always uses their current values, so a
model does not have to be rebuilt or passed its parameters after an update. This tutorial
covers

- `array`, which creates parameters,
- arguments without a shape, for functions of a whole dataset,
- `derivative` with respect to parameters, and `arrays`, which joins them,
- `jit`, which compiles a function,
- updates through `.value`.

The same features are used for every model, from a formula with two parameters to a neural
network.

## Example problem

The example is a nonlinear regression: an exponential decay with two unknown parameters,

$$
u(x) = a\,e^{-b x}
$$

The data is synthetic, generated with $a = 2.5$ and $b = 0.7$, plus Gaussian noise:

```{code-cell}
import math
import random

import matplotlib.pyplot as plt

random.seed(0)
times = [i / 10 for i in range(31)]
measured = [
    2.5 * math.exp(-0.7 * time) + random.gauss(0, 0.05) for time in times
]

plt.plot(times, measured, "o")
plt.xlabel("time")
plt.ylabel("measured value")
plt.show()
```

## Parameters as variables

`array` creates a parameter with an initial value, here 0 for both. The model is a formula
that contains the parameters and an argument:

```{code-cell}
from sciax import argument, array, arrays, derivative, exp, jit, mean

a = array(0.0)
b = array(0.0)

x = argument(shape=())
model = a * exp(-b * x)
```

`model` is a function of `x` only. The parameters are not passed in a call. They are read
and changed through `.value`, and `model` follows:

```{code-cell}
print(model(1.0))

a.value = 2.0
print(model(1.0))

a.value = 0.0
```

## Losses as functions of the data

An argument with a shape is a single point, and an argument without a shape is a whole
array of any size. A loss depends on the **whole dataset**, so its arguments have no
shape. The mean squared error between model and data is

```{code-cell}
X = argument(0)  # all the times
Y = argument(1)  # all the measured values

loss = mean((model(X) - Y) ** 2)
print(loss(times, measured))
```

:::{important}
The loss contains `model(X)`, not `model`. `model` is a function of one point `x`, and
`model(X)` applies it to every point in the dataset, so that each prediction is
compared with its own measurement.
:::

## Gradients with respect to parameters

`derivative` differentiates with respect to parameters in the same way as with respect to
arguments. `arrays` joins `a` and `b` into one vector, and the derivative with respect to
it is the gradient, a vector of the same length:

```{code-cell}
params = arrays(a, b)
grad = derivative(loss, wrt=params)

print(grad(times, measured))
```

The gradient is a function of the same arguments as the loss. What is fitted is decided
only by `wrt`: with `wrt=a`, `b` would remain constant.

The first component is negative, so the loss decreases as `a` increases. The second is
zero, because the model does not depend on `b` while `a` is 0.

## Compiled functions

`jit` compiles a function for repeated calls:

```{code-cell}
grad = jit(grad)
```

The compiled function still follows changes of `a` and `b`. This requires the `jit` from
sciax: `jax.jit` would keep the values that they have at the time of compilation.

## Parameter updates

`params.value` contains the values of `a` and `b`, and setting it changes both. A step of
gradient descent is therefore a single line, and `model`, `loss`, and `grad` follow every
update:

```{code-cell}
history = []
for step in range(300):
    history.append(float(loss(times, measured)))
    params.value -= 0.3 * grad(times, measured)

print(f"a = {a:.3f}, b = {b:.3f}")
```

The estimates are close to 2.5 and 0.7. The remaining difference is caused by the noise.

The factor `0.3` is the step size. Smaller values slow the training down, and larger
ones can make it diverge.

## Evaluation of the fitted model

`model` now uses the fitted values. It is the same function as before, and accepts a
single number or a list of them:

```{code-cell}
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))

left.plot(times, measured, "o", label="measurements")
left.plot(times, model(times), label="model")
left.set_xlabel("time")
left.legend()

right.semilogy(history)
right.set_xlabel("step")
right.set_ylabel("loss")
plt.tight_layout()
plt.show()
```

This includes times outside the measured range:

```{code-cell}
print(model(4.0))
```

## Summary

| Step | Code |
|---|---|
| Create parameters | `a = array(0.0)` |
| Write the model | `model = a * exp(-b * x)` |
| Write the loss | `loss = mean((model(X) - Y) ** 2)` |
| Differentiate and compile | `grad = jit(derivative(loss, wrt=params))` |
| Update the parameters | `params.value -= rate * grad(inputs, targets)` |

**Exercise:** many quantities decay to a nonzero value. Extend the model to
$u(x) = a\,e^{-b x} + c$ and add 1 to all measurements. Times up to about 8 are needed,
because `b` and `c` can only be separated once the curve levels off.

[](classification.md) applies the same steps to a model built from layers.
