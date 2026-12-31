---
file_format: mystnb
kernelspec:
  name: python3
---

# Sciax

::::{div} banner
```{image} _static/logo-dark.svg
:alt: Sciax
:width: 190px
```

:::{div} tagline
Scientific computing as a function of *x*
:::

Sciax is a symbolic Python library for neural networks and differential equations, built
on JAX.
::::

::::{grid} 1 1 3 3
:class-container: features
:gutter: 4

:::{grid-item}
**Formulas**

Models, losses, and derivatives are functions that can be called, combined, and
differentiated again.
:::

:::{grid-item}
**No classes**

A layer is a function applied to an expression, and brings its own weights.
:::

:::{grid-item}
**Equations and data**

A loss can contain derivatives, measurements, and unknown constants.
:::
::::

::::{grid} 1 1 3 3
:class-container: buttons
:gutter: 3

:::{grid-item-card} {octicon}`rocket;2.5em` Getting started
:link: getting-started
:link-type: doc
:::

:::{grid-item-card} {octicon}`beaker;2.5em` Examples
:link: examples/regression
:link-type: doc
:::

:::{grid-item-card} {octicon}`book;2.5em` API reference
:link: api
:link-type: doc
:::
::::

## A first example

This code solves $u' = -2u$ with $u(0) = 1$, using a small neural network:

```{code-cell}
import numpy as np

from sciax import argument, arrays, mean, nn, optim, tanh
from sciax import derivative as D

# The solution contains a network, and has the value 1 at t = 0
t = argument()
network = nn.linear(tanh(nn.linear(t, 16)))
nn.init(network, seed=0)
u = 1 + t * network

# The equation, which is satisfied where the residual is zero
residual = D(u, t) + 2 * u

# Training makes the residual small at 50 points
loss = mean(residual**2)
params = arrays(network)
step = optim.ssbroyden(loss, params)

times = np.linspace(0, 1, 50)
for _ in range(100):
    params.value -= step(times)

print("network:", u(0.5))
print("exact:  ", np.exp(-1.0))
```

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

Sciax is at an early stage:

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
