---
file_format: mystnb
kernelspec:
  name: python3
---

# Physics-informed neural networks (PINNs)

A physics-informed neural network is trained to satisfy a differential equation.
In sciax, the equation is written as a formula that contains the network and its
derivatives. This tutorial covers

- the components of an argument as coordinates,
- formulas that combine a network with known functions,
- derivatives with respect to coordinates, including higher derivatives,
- losses that contain derivatives.

## Example problem

A metal rod is heated in the middle and held at temperature 0 at both ends. Its
temperature $u(x, t)$ at position $x$ and time $t$ satisfies the heat equation

$$
\frac{\partial u}{\partial t} = k\,\frac{\partial^2 u}{\partial x^2}
$$

with the thermal diffusivity $k$. The rod extends from $x = 0$ to $x = 1$, and its
initial temperature is $\sin(\pi x)$.

## Coordinates

The argument is a point $(x, t)$. Unpacking it gives the coordinates `x` and `t`, which
are functions of the point and can be used in formulas and in derivatives:

```{code-cell}
from math import pi

import matplotlib.pyplot as plt

from sciax import argument, array, arrays, exp, jit, mean, nn, sin, tanh
from sciax import derivative as D

p = argument(shape=2)
x, t = p
```

## Networks in formulas

A network can be combined with other functions of the same argument. This makes it
possible to build the initial and boundary conditions into the solution:

$$
u(x, t) = \sin(\pi x) + t\,x\,(1 - x)\,n(x, t)
$$

Here $n$ is a neural network. The second term vanishes at $t = 0$, $x = 0$, and $x = 1$,
so the conditions hold exactly, independently of the weights:

```{code-cell}
hidden = tanh(nn.linear(p, 16))
hidden = tanh(nn.linear(hidden, 16))
network = nn.linear(hidden, shape=())
nn.init(network, seed=0)

u = sin(pi * x) + t * x * (1 - x) * network
```

## Derivatives with respect to coordinates

`D(u, t)` is the derivative of `u` with respect to `t`, and is again a function of the
point. Applying `D` twice gives the second derivative. The residual, the difference
between the two sides of the equation, is therefore written in the same form as the
equation:

```{code-cell}
k = 0.1
residual = D(u, t) - k * D(D(u, x), x)
```

The residual is zero wherever `u` satisfies the equation. Both `u` and `residual` can be
called like any other function. The initial temperature in the middle of the rod, and the
residual at the same position at $t = 0.5$, are

```{code-cell}
print(u([0.5, 0.0]), residual([0.5, 0.5]))
```

The initial condition is satisfied, but the equation is not.

## Losses with derivatives

The loss is the mean squared residual over a grid of points. No data is involved, so the
points are its only argument. `grid` stands for all of them at once and has no shape:

```{code-cell}
grid = argument()
loss = mean(residual(grid) ** 2)

grid_points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
```

The derivatives in `residual` are taken at each point separately, also when it is applied
to the whole grid. The training loop has the same form as in the previous tutorials:

```{code-cell}
params = arrays(network)
grad = jit(D(loss, wrt=params))

for step in range(2001):
    if step % 500 == 0:
        print(f"Step {step:4d}: loss {loss(grid_points):.6f}")
    params.value -= 0.5 * grad(grid_points)
```

`grad` involves three nested derivatives: two with respect to `x`, and one with respect
to the weights.

## Comparison with the exact solution

The exact solution of this problem is $e^{-k \pi^2 t} \sin(\pi x)$, drawn as dashed
lines:

```{code-cell}
exact = exp(-k * pi**2 * t) * sin(pi * x)
positions = [i / 50 for i in range(51)]

for time in (0.0, 0.25, 0.5, 1.0):
    line = [[position, time] for position in positions]
    plt.plot(positions, u(line), label=f"t = {time}")
    plt.plot(positions, exact(line), "k--", linewidth=1)

plt.xlabel("position x")
plt.ylabel("temperature u")
plt.legend()
plt.show()
```

The two agree closely. The largest difference on the grid is

```{code-cell}
print(abs(u(grid_points) - exact(grid_points)).max())
```

**Exercise:** include heat loss to the surroundings, $u_t = k\,u_{xx} - c\,u$ with
$c = 0.5$, by adding `c * u` to the residual. The exact solution is then multiplied by
$e^{-c t}$.

[](inverse-problems.md) covers equations with unknown constants.
