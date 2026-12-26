---
file_format: mystnb
kernelspec:
  name: python3
---

# Find an unknown constant

In [](heat-equation.md), you knew how well the rod conducts heat and calculated its
temperature. Now turn the question around: you measured the temperature at a few
places and times, and want to know the constant $k$.

This is called an inverse problem. In sciax, it takes only small changes: `k` becomes
an `array`, and the loss also compares `u` with the measurements.

## The measurements

Make up 50 measurements from the exact solution for $k = 0.1$, with some random
noise:

```{code-cell}
import random
from math import pi

import matplotlib.pyplot as plt

from sciax import adam, argument, array, arrays, exp, jit, mean
from sciax import nn, sin, tanh
from sciax import derivative as D

p = argument(shape=2)
x, t = p

true_k = 0.1
exact = exp(-true_k * pi**2 * t) * sin(pi * x)

random.seed(0)
points = [[random.random(), random.random()] for _ in range(50)]
noisy = [value + random.gauss(0, 0.01) for value in exact(points).tolist()]

measured_points = array(points)
measured_values = array(noisy)
```

From here on, pretend that you don't know `true_k`.

## The equation

The solution is built in the same way as before. The only difference is that `k` is an
`array`, with 0 as a first guess:

```{code-cell}
hidden = tanh(nn.linear(p, 16))
hidden = tanh(nn.linear(hidden, 16))
network = nn.linear(hidden, shape=())
nn.init(network, seed=0)

u = sin(pi * x) + t * x * (1 - x) * network

k = array(0.0)
residual = D(u, t) - k * D(D(u, x), x)
```

## The loss

The loss has two parts. The first one is small if `u` satisfies the equation, and the
second one is small if `u` matches the measurements. It has three inputs, which stand
for whole sets of points and values:

```{code-cell}
grid = argument(0)  # points where the equation is checked
places = argument(1)  # points where u was measured
values = argument(2)  # the measured values

equation_loss = mean(residual(grid) ** 2)
data_loss = mean((u(places) - values) ** 2)
loss = equation_loss + data_loss

grid_points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
data = (grid_points, measured_points, measured_values)
```

## Training

`residual` contains the weights and `k`, so `arrays(residual)` finds all of them:

```{code-cell}
params = arrays(residual)
grad = jit(D(loss, wrt=params))
```

There is one new problem. This loss reacts much more strongly to `k` than to the
weights. Steps that are right for the weights are far too large for `k`, and steps that
are right for `k` would take forever to train the weights.

Adam solves this by scaling the steps for each number separately. It keeps an average
$m$ of the gradients $g$ and an average $v$ of their squares. In step $n$, it goes in the
direction

$$
\frac{m / (1 - 0.9^n)}{\sqrt{v / (1 - 0.999^n)} + 10^{-8}},
\qquad m \leftarrow 0.9\,m + 0.1\,g,
\quad v \leftarrow 0.999\,v + 0.001\,g^2
$$

A number with large gradients is divided by a large $\sqrt{v}$, so all numbers move at a
similar speed. In sciax, `adam` gives a function that turns a gradient into this
direction:

```{code-cell}
direction = adam(params)

history = []
for step in range(1001):
    history.append(float(k))
    params.value -= 0.01 * direction(grad(*data))

print(f"k = {k:.4f}")
```

The true value is 0.1. This is how the guess changed during the training:

```{code-cell}
plt.plot(history, label="k during training")
plt.axhline(true_k, color="black", linestyle="--", label="true value")
plt.xlabel("step")
plt.legend()
plt.show()
```

At first, `k` jumps around, because the network is not good yet. After about 200 steps,
both have settled.

## Use the result

You now have the temperature everywhere, and not only at the 50 places where you
measured it. For example, this is the middle of the rod at $t = 0.5$:

```{code-cell}
print(u([0.5, 0.5]), exact([0.5, 0.5]))
```

**Try it yourself:** use only 10 measurements, or make the noise 5 times larger. How
far off is `k` then?
