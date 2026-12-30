---
file_format: mystnb
kernelspec:
  name: python3
---

# PINNs for inverse problems

The temperature of a metal rod is measured at 50 points, but its diffusivity is unknown.
This example estimates the diffusivity from the measurements and the heat equation. This
is an inverse problem: the solution of an equation is measured, and a constant of the
equation is wanted. It is solved with a network trained as in [](pinns.md), and the
unknown constant is an `array` that is fitted together with the weights. The example
covers

- partial differential equations (PDEs) with unknown constants,
- losses with several terms and arguments,
- `arrays` for the parameters of a network and an equation,
- `optim.adam`, for parameters that need different step sizes.

## Problem

The equation is the heat equation $u_t = k\,u_{xx}$ with an unknown diffusivity $k$. The
50 measurements of the temperature are synthetic. They are taken from the exact solution
for $k = 0.1$ at random points, with Gaussian noise:

```{code-cell}
import random
from math import pi

import matplotlib.pyplot as plt

from sciax import argument, array, arrays, exp, jit, mean
from sciax import nn, optim, sin, tanh
from sciax import derivative as D

p = argument(0, shape=2)
x, t = p

true_k = 0.1
exact = exp(-true_k * pi**2 * t) * sin(pi * x)

random.seed(0)
points = [[random.random(), random.random()] for _ in range(50)]
noisy = [value + random.gauss(0, 0.01) for value in exact(points).tolist()]

measured_points = array(points)
measured_values = array(noisy)
```

## Unknown constants in an equation

The solution and the residual are written as for a known $k$. The only difference is that
`k` is an `array`, with 0 as the initial guess:

```{code-cell}
hidden = tanh(nn.linear(p, 16))
hidden = tanh(nn.linear(hidden, 16))
network = nn.linear(hidden)
nn.init(network, seed=0)

u = sin(pi * x) + t * x * (1 - x) * network

k = array(0.0)
residual = D(u, t) - k * D(D(u, x), x)
```

## Losses with several terms

Losses are functions, and can be added like functions. Here the terms are the mean
squared residual of the equation and the mean squared error of the measurements. The
equation is not checked at the measured points, so these are an argument of their own:

```{code-cell}
place = argument(1, shape=2)  # a point where u was measured
value = argument(2)  # the value measured there

equation_loss = mean(residual**2)
data_loss = mean((u(place) - value) ** 2)
loss = equation_loss + data_loss

grid_points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
data = (grid_points, measured_points, measured_values)
```

Each mean goes over its own points: the first over the 441 points of the grid, and the
second over the 50 measurements.

## Parameters of the network and the equation

`arrays` collects the arrays of any expression, not only of a network. `residual`
contains the weights and `k`, so `arrays(residual)` joins both in one vector:

```{code-cell}
params = arrays(residual)
grad = jit(D(loss, wrt=params))
```

## The Adam optimizer

This loss is much more sensitive to `k` than to the weights. With gradient descent, a
step size suitable for the weights makes `k` diverge, and one suitable for `k` makes the
training of the weights very slow.

Adam scales the step for each parameter separately. It maintains a running average $m$ of
the gradient $g$ and a running average $v$ of its square. The direction in step $n$ is

$$
\frac{m / (1 - 0.9^n)}{\sqrt{v / (1 - 0.999^n)} + 10^{-8}},
\qquad m \leftarrow 0.9\,m + 0.1\,g,
\quad v \leftarrow 0.999\,v + 0.001\,g^2
$$

Dividing by $\sqrt{v}$ gives all parameters steps of similar size. `optim.adam` returns a
function that maps a gradient to this direction and stores the averages. It does not
change the parameters, so the update has the same form as before, with
`direction(grad(...))` in place of `grad(...)`:

```{code-cell}
direction = optim.adam(params)

history = []
for step in range(1001):
    history.append(float(k))
    params.value -= 0.01 * direction(grad(*data))

print(f"k = {k:.4f}")
```

The true value is 0.1. The estimate develops as follows during training:

```{code-cell}
plt.plot(history, label="k during training")
plt.axhline(true_k, color="black", linestyle="--", label="true value")
plt.xlabel("step")
plt.legend()
plt.show()
```

The estimate fluctuates while the network is still inaccurate, and settles after about
200 steps.

## Evaluation of the solution

`u` uses the fitted weights and is defined everywhere, not only at the 50 measured
points. In the middle of the rod at $t = 0.5$, the computed and the exact temperature
are

```{code-cell}
print(u([0.5, 0.5]), exact([0.5, 0.5]))
```
