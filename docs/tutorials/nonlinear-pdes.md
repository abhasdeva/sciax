---
file_format: mystnb
kernelspec:
  name: python3
---

# Nonlinear PDEs

A nonlinear equation is written in sciax in the same way as a linear one. Its solution
can be harder to approximate, because it may contain steep fronts. This tutorial covers

- nonlinear terms in an equation,
- new training points in every step,
- training points chosen where the residual is large,
- `ssbroyden`, for accurate solutions with small networks.

## Example problem

Burgers' equation is a simple model of a flow with velocity $u(x, t)$:

$$
\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x}
= \nu\,\frac{\partial^2 u}{\partial x^2}
$$

The domain extends from $x = -1$ to $x = 1$, with $u = 0$ at both ends. The initial
velocity is $-\sin(\pi x)$, and the viscosity is $\nu = 0.01 / \pi$. The term
$u\,\partial u / \partial x$ moves both halves of the wave towards the middle, where
they form a steep front. With these values, the equation is a common test for PINNs,
used in one of the [first papers](https://arxiv.org/abs/1711.10561) on them.

## Nonlinear terms

The initial and boundary conditions are built into the solution as in [](pinns.md). The
nonlinear term is the product `u * D(u, x)`:

```{code-cell}
from math import pi

import matplotlib.pyplot as plt
import numpy as np

from sciax import adam, argument, arrays, jit, mean, nn, sin, ssbroyden, tanh
from sciax import derivative as D

p = argument(shape=2)
x, t = p

hidden = p
for _ in range(4):
    hidden = tanh(nn.linear(hidden, 20))
network = nn.linear(hidden, shape=())
nn.init(network, seed=0)

u = -sin(pi * x) + t * (1 - x**2) * network

nu = 0.01 / pi
residual = D(u, t) + u * D(u, x) - nu * D(D(u, x), x)
```

The loss is the mean squared residual:

```{code-cell}
points = argument()
loss = mean(residual(points) ** 2)
params = arrays(network)
```

## New points in every step

The front is so narrow that few points of a fixed set lie inside it. A network can then
satisfy the equation at all of these points without being close to the solution. New
random points in every step prevent this:

```{code-cell}
rng = np.random.default_rng(0)


def random_points(count):
    return rng.uniform((-1, 0), (1, 1), (count, 2))


grad = jit(D(loss, wrt=params))
direction = adam(params)

for _ in range(2000):
    params.value -= 0.002 * direction(grad(random_points(2000)))
```

`grad` is compiled only once, because the number of points stays the same.

The exact solution is known as an integral, the Cole–Hopf formula, which is evaluated
here with NumPy. The error is the relative difference between both solutions on a grid:

```{code-cell}
:tags: [hide-input]

nodes, weights = np.polynomial.hermite.hermgauss(100)


def exact(x, t):
    y = x[..., None] - 2 * np.sqrt(nu * t[..., None]) * nodes
    f = weights * np.exp(-(1 + np.cos(pi * y)) / (2 * pi * nu))
    return -np.sum(f * np.sin(pi * y), axis=-1) / np.sum(f, axis=-1)


positions = np.linspace(-1, 1, 201)
times = np.linspace(0, 1, 101)
grid = np.stack(np.meshgrid(positions, times), axis=-1)
u_exact = exact(grid[..., 0], grid[..., 1])


def error():
    return np.linalg.norm(u(grid) - u_exact) / np.linalg.norm(u_exact)
```

```{code-cell}
print(f"error after Adam: {error():.1%}")
```

The network has the right shape, but the front is not accurate yet. Further steps with
Adam improve it only slowly.

## Points where the residual is large

Most random points lie where the solution is smooth and the residual is already small.
The training is more efficient with more points at the front. `choose_points` evaluates
the residual at many random points, and keeps 2000 of them. The probability of a point
increases with the size of its residual:

```{code-cell}
compiled_residual = jit(residual)


def choose_points():
    candidates = random_points(50000)
    size = np.abs(np.asarray(compiled_residual(candidates), dtype=float))
    weight = size / size.mean() + 1
    chosen = rng.choice(
        len(candidates), 2000, replace=False, p=weight / weight.sum()
    )
    return candidates[chosen]
```

The added 1 ensures that the rest of the domain keeps some points. This method is
described by [Wu et al.](https://arxiv.org/abs/2207.10289)

## Accurate solutions with `ssbroyden`

Adam uses only the gradient, which gives the slope of the loss but not how the slope
changes. `ssbroyden`, the self-scaled Broyden method, estimates this curvature from the
gradients of previous steps and uses it to choose the direction. It finds the length of
each step by evaluating the loss at several points, so there is no learning rate.

For this reason, `ssbroyden` takes the loss itself, and `step` takes the points. As with
Adam, the result is subtracted from the parameters:

```{code-cell}
step = ssbroyden(loss, params)

for _ in range(5):
    new_points = choose_points()
    for _ in range(100):
        params.value -= step(new_points)
    print(f"error: {error():.2%}")
```

The points change only every 100 steps, because the estimate of the curvature relies on
successive gradients of the same loss. The error can increase after a change of the
points, but decreases over several rounds.

| | `adam` | `ssbroyden` |
|---|---|---|
| Created from | `params` | `loss` and `params` |
| Update | `params.value -= rate * direction(grad(points))` | `params.value -= step(points)` |
| Data | can change in every step | same for many steps |
| Size of the network | any | up to a few thousand parameters |

The limit on the size results from the estimate of the curvature, a matrix with one row
and one column for each parameter. `ssbroyden` also needs a good starting point, so some
steps with Adam come first. The method is described by [Kiyani et
al.](https://arxiv.org/abs/2501.16371), who compare it with others.

:::{note}
With noisy measurements in the loss, as in [](inverse-problems.md), a more accurate
minimum is not always a better solution, because the network can begin to fit the noise.
:::

## Comparison with the exact solution

The left plot shows the solution of the network, and the right plot compares it with the
exact solution, drawn as dashed lines:

```{code-cell}
:tags: [keep-colors]

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))

colors = left.contourf(times, positions, u(grid).T, levels=40, cmap="coolwarm")
left.set_xlabel("time t")
left.set_ylabel("position x")
fig.colorbar(colors, ax=left)

for i in (0, 25, 50, 100):
    right.plot(positions, u(grid)[i], label=f"t = {times[i]:.2f}")
    right.plot(positions, u_exact[i], "k--", linewidth=1)
right.set_xticks([-1, -0.5, 0, 0.5, 1])
right.set_xlabel("position x")
right.set_ylabel("velocity u")
right.legend()
plt.tight_layout()
plt.show()
```

**Exercise:** repeat the training with the viscosity $\nu = 0.1 / \pi$. The front is
then wider, and the error after Adam is much smaller.

[](operator-learning.md) covers networks that solve an equation for many functions at
once.
