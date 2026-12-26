---
file_format: mystnb
kernelspec:
  name: python3
---

# Fit a curve to data

You have measurements of something that fades over time, such as a cooling cup of
tea, and want to know how fast it fades. In this tutorial, you find the two unknown
numbers in

$$
u(x) = a\,e^{-b x}
$$

from noisy data. Training a neural network later works in exactly the same way, only
with more unknown numbers.

## The data

There is no real cup of tea here, so make up some measurements. They use $a = 2.5$
and $b = 0.7$, with a little random noise added:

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

From here on, pretend that you don't know 2.5 and 0.7.

## The model

Numbers that you want to find are created with `array`. They need a first guess,
and 0 is good enough here:

```{code-cell}
from sciax import argument, array, arrays, derivative, exp, jit, mean

a = array(0.0)
b = array(0.0)

x = argument(shape=())
model = a * exp(-b * x)
```

`model` is a function of one number, `x`. It always uses the current values of `a`
and `b`, so for now it gives 0 everywhere:

```{code-cell}
print(model(1.0))
```

## The loss

To improve the guess, you need to measure how wrong it is. A common choice is the
mean squared error: take the difference between the model and the data at each point,
square it, and average over all points.

This is a function of the **whole dataset**, so its inputs are not single numbers.
Leave out the shape to say that an input is an array of any size:

```{code-cell}
X = argument(0)  # all the times
Y = argument(1)  # all the measured values

loss = mean((model(X) - Y) ** 2)
print(loss(times, measured))
```

:::{important}
Write `model(X)`, not `model`. `model` is about one point `x`, and `model(X)` applies
it to every point in the dataset. Then each result is compared with its own
measurement.
:::

## The gradient

The derivative of the loss with respect to `a` and `b` tells you how to change them.
`arrays` joins the two into one vector, and the derivative is then a vector too:

```{code-cell}
params = arrays(a, b)
grad = jit(derivative(loss, wrt=params))

print(grad(times, measured))
```

The first number is negative, so the loss gets smaller if `a` gets larger. The second
is zero, because `b` makes no difference as long as `a` is 0.

`jit` compiles the function, which makes repeated calls much faster. Use the one from
sciax, because `jax.jit` would keep using the old values of `a` and `b`.

## Training

`a` and `b` are variables, and `a.value` is the number that `a` holds right now.
`params.value` is a vector with both numbers, and setting it changes `a` and `b`. Now
take many small steps against the gradient. `model` and `loss` always use the current
numbers:

```{code-cell}
history = []
for step in range(300):
    history.append(float(loss(times, measured)))
    params.value -= 0.3 * grad(times, measured)

print(f"a = {a:.3f}, b = {b:.3f}")
```

That is close to 2.5 and 0.7. The small difference comes from the noise in the
measurements.

The number `0.3` is the size of the steps. If it is too small, training takes longer,
and if it is too large, the loss grows instead of shrinking.

## The result

`model` now contains the fitted values, so you can call it to draw the curve:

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

You can also use it for a time that you never measured:

```{code-cell}
print(model(4.0))
```

## What you did

Every fit in sciax has these four steps:

1. Write a **model** with `array` for the unknown numbers.
2. Write a **loss** as a function of the whole dataset.
3. Get its **gradient** with `arrays`, `derivative`, and `jit`.
4. **Update** the unknown numbers in a loop.

**Try it yourself:** the tea cools down to room temperature, not to 0. Add a third
unknown number `c` to the model, so that $u(x) = a\,e^{-b x} + c$. Then add 1 to all
the measurements and see if you find it. You need times up to about 8, because the
curve has to level off before the data can tell `b` and `c` apart.

Next, [](neural-network.md) fits something that has no formula.
