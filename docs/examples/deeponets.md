---
file_format: mystnb
kernelspec:
  name: python3
---

# Deep operator networks (DeepONets)

An operator maps a function to another function. A deep operator network learns an
operator, and can then be applied to new functions without further training. DeepONets
are one of several methods for operator learning. This example covers

- functions as the input of a network,
- networks with several inputs,
- data that combines every function with every point,
- training with an equation instead of known solutions.

## Problem

The operator $G$ maps a function $f$ to its integral:

$$
G(f; x) = \int_0^x f(s)\,ds
$$

It is the solution of a differential equation, which is used for the training:

$$
\frac{\partial}{\partial x} G(f; x) = f(x), \qquad G(f; 0) = 0
$$

## Functions as inputs

A network needs a fixed number of inputs. A function is therefore represented by its
values at fixed points, the sensors. Here, these are 50 points between 0 and 1. The
training data consists of 200 random sums of waves:

```{code-cell}
from math import pi

import matplotlib.pyplot as plt
import numpy as np

from sciax import argument, arrays, mean, nn, optim, sum, tanh
from sciax import derivative as D

rng = np.random.default_rng(0)
sensors = np.linspace(0, 1, 50)


def random_functions(count):
    total = np.zeros((count, 50))
    for k in range(5):
        size = rng.normal(size=(count, 1)) / (1 + k)
        shift = 2 * pi * rng.random((count, 1))
        total += size * np.cos(k * pi * sensors + shift)
    return total


functions = random_functions(200)

plt.plot(sensors, functions[:5].T)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.show()
```

## Networks with several inputs

A DeepONet consists of two networks. The *branch* depends on the function, and the
*trunk* on the point. The output is the sum of the products of their values, and the
factor $x$ ensures that $G(f; 0) = 0$:

$$
G(f; x) = x \sum_{i=1}^{20} \mathrm{branch}_i(f)\;\mathrm{trunk}_i(x)
$$

The function and the point are two arguments with different shapes:

```{code-cell}
f = argument(0, shape=50)
x = argument(1)

branch = nn.linear(tanh(nn.linear(f, 20)), 20)
trunk = tanh(nn.linear(tanh(nn.linear(x, 20)), 20))
G = x * sum(branch * trunk)

nn.init(G, seed=0)
```

`branch * trunk` has 20 numbers for each $f$ and $x$, and `sum` adds them up.

## Every function with every point

`G` is a function of one $f$ and one $x$. With one function and all 50 points, it gives
50 values:

```{code-cell}
print(functions[0].shape, sensors.shape)
print(G(functions[0], sensors).shape)
```

For the training, each of the 200 functions is combined with each of the 50 points. An
additional axis of length 1 arranges the functions as the rows of a table, and the
points become its columns, by the same rules as in NumPy:

```{code-cell}
rows = functions[:, None, :]

print(rows.shape, sensors.shape)
print(G(rows, sensors).shape)
```

Without the additional axis, 200 functions and 50 points would not fit together. In a
table, Sciax evaluates the branch once for each function and the trunk once for each
point, and not for each of the 10,000 combinations.

## An equation as the loss

The loss is the mean squared residual of the equation, as in [](pinns.md). It contains
the functions, but not their integrals. The points are the sensors, where the values of
$f$ are known:

```{code-cell}
value = argument(2)  # the value of f at x

loss = mean((D(G, x) - value) ** 2)
```

The derivative is taken with respect to `x`, while the function `f` is fixed. The mean
goes over the whole table, which means every function at every point.

The network is small, and the data is the same in every step. This suits
`optim.ssbroyden`, which is described in [](nonlinear-pdes.md) and has no learning
rate:

```{code-cell}
params = arrays(G)
step = optim.ssbroyden(loss, params)

for n in range(301):
    if n % 100 == 0:
        print(f"Step {n:3d}: loss {loss(rows, sensors, functions):.6f}")
    params.value -= step(rows, sensors, functions)
```

If the integrals are known, for example from measurements or simulations, they can be
used instead. The loss is then `mean((G - value) ** 2)`, with the integrals as the
values.

## Application to new functions

The network has learned the operator, not the solution for a single function. The
following functions are not part of the training data, and their integrals are known.
The dashed lines are the exact integrals:

```{code-cell}
examples = {
    "sin(πx)": (np.sin(pi * sensors), (1 - np.cos(pi * sensors)) / pi),
    "x²": (sensors**2, sensors**3 / 3),
    "exp(−x)": (np.exp(-sensors), 1 - np.exp(-sensors)),
}

for name, (new_function, integral) in examples.items():
    output = G(new_function, sensors)
    error = np.linalg.norm(output - integral) / np.linalg.norm(integral)
    print(f"{name:8s} error {error:.1%}")
    plt.plot(sensors, output, label=name)
    plt.plot(sensors, integral, "k--", linewidth=1)

plt.xlabel("x")
plt.ylabel("integral from 0 to x")
plt.legend()
plt.show()
```

Each evaluation takes a single call and no training. The accuracy depends on the
training data: functions that differ strongly from it, for example because they change
faster, have larger errors.

Other operators only need a different equation. Adding `G` to the derivative in the
loss, for example, gives the solution of $u' + u = f$ with $u(0) = 0$.

DeepONets were introduced by [Lu et al.](https://arxiv.org/abs/1910.03193), and their
training with an equation by [Wang et al.](https://arxiv.org/abs/2103.10974)
