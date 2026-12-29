---
file_format: mystnb
kernelspec:
  name: python3
---

# sciax

**Scientific computing with JAX that reads like math.**

sciax expresses neural networks and differential equations in Python in a form close to
their mathematical notation. This example solves $u' = -2u$ with $u(0) = 1$, using a
small neural network:

```{code-cell}
import numpy as np

from sciax import argument, arrays, mean, nn, optim, tanh
from sciax import derivative as D

# The solution contains a network, and has the value 1 at t = 0
t = argument(shape=1)
network = nn.linear(tanh(nn.linear(t, 16)), shape=())
nn.init(network, seed=0)
u = 1 + t[0] * network

# The equation, which is satisfied where the residual is zero
residual = D(u, t[0]) + 2 * u

# Training makes the residual small at 50 points
points = argument()
loss = mean(residual(points) ** 2)
params = arrays(network)
step = optim.ssbroyden(loss, params)

times = np.linspace(0, 1, 50)[:, None]
for _ in range(100):
    params.value -= step(times)

print("network:", u([0.5]))
print("exact:  ", np.exp(-1.0))
```

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

Installation, functions, and derivatives.
:::

:::{grid-item-card} Examples
:link: examples/regression
:link-type: doc

From fitting a curve to networks that solve equations.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

All functions, by module.
:::
::::

## Features

- **Formulas:** models, losses, and derivatives are functions that can be called,
  combined, and differentiated again.
- **Networks without classes:** a layer is a function applied to an expression, and every
  expression that contains a weight uses its current value.
- **Equations and data together:** a loss can contain derivatives, measurements, and
  unknown constants.
- **Speed:** functions, gradients, and training steps are compiled with
  [JAX](https://docs.jax.dev).

## Examples

| Example | Topic |
|---|---|
| [](examples/regression.md) | fitting the parameters of a formula |
| [](examples/classification.md) | training a neural network on labeled points |
| [PINNs](examples/pinns.md) | solving the heat equation with a neural network |
| [Inverse PINNs](examples/inverse-pinns.md) | estimating an unknown constant of a PDE from measurements |
| [](examples/nonlinear-pdes.md) | solving Burgers' equation, whose solution has a steep front |
| [DeepONets](examples/deeponets.md) | learning an operator that integrates functions |

## Current limits

sciax is at an early stage:

- The API can change with every version until 1.0. The [](changelog.md) lists the changes.
- There is one type of layer, `nn.linear`, and there are two optimizers.
- It has only been used for small problems on a CPU, and has not been tested on a GPU.

Problems and suggestions can be reported on
[GitHub](https://github.com/abhasdeva/sciax/issues).

```{toctree}
:hidden:

getting-started
```

```{toctree}
:hidden:
:caption: Examples

examples/regression
examples/classification
PINNs <examples/pinns>
Inverse PINNs <examples/inverse-pinns>
examples/nonlinear-pdes
DeepONets <examples/deeponets>
```

```{toctree}
:hidden:
:caption: Reference

pitfalls
api
changelog
```
