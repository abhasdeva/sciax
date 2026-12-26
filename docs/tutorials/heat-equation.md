---
file_format: mystnb
kernelspec:
  name: python3
---

# Solve the heat equation

A metal rod is hot in the middle and is kept at temperature 0 at both ends. How does
it cool down? The temperature $u(x, t)$ at position $x$ and time $t$ follows the heat
equation:

$$
\frac{\partial u}{\partial t} = k\,\frac{\partial^2 u}{\partial x^2}
$$

The constant $k$ says how well the rod conducts heat. In this tutorial, you solve the
equation with a neural network. There is no data to learn from. Instead, you train
the network until it satisfies the equation.

The rod goes from $x = 0$ to $x = 1$, and starts with the temperature $\sin(\pi x)$.

## Write the equation

The input is a point $(x, t)$. Unpack it to get its two numbers:

```{code-cell}
from math import pi

import matplotlib.pyplot as plt

from sciax import argument, array, arrays, exp, jit, mean, nn, sin, tanh
from sciax import derivative as D

p = argument(shape=2)
x, t = p
```

Move everything in the equation to one side. What is left over is called the
residual, and it is 0 wherever `u` satisfies the equation:

```{code-cell}
k = 0.1


def residual_of(u):
    return D(u, t) - k * D(D(u, x), x)
```

This problem is simple enough to have an exact solution,
$e^{-k \pi^2 t} \sin(\pi x)$. It lets you check the equation, because the residual
should be 0 at any point, apart from rounding errors:

```{code-cell}
exact = exp(-k * pi**2 * t) * sin(pi * x)

print(residual_of(exact)([[0.3, 0.2], [0.5, 0.5], [0.8, 0.9]]))
```

From here on, the exact solution is only used to check the result.

## Build the solution

The solution also has to start at $\sin(\pi x)$ and be 0 at both ends. You can build
that into the formula:

$$
u(x, t) = \sin(\pi x) + t\,x\,(1 - x)\,n(x, t)
$$

Here $n$ is a neural network. At $t = 0$, $x = 0$, and $x = 1$, the second term is 0,
so `u` is right there whatever the network does:

```{code-cell}
hidden = tanh(nn.linear(p, 16))
hidden = tanh(nn.linear(hidden, 16))
network = nn.linear(hidden, shape=())
nn.init(network, seed=0)

u = sin(pi * x) + t * x * (1 - x) * network
residual = residual_of(u)
```

`u` and `residual` are functions of one point, as before:

```{code-cell}
print(u([0.5, 0.0]), residual([0.5, 0.5]))
```

The temperature is right at the start, but the equation does not hold yet.

## Train the network

The loss is the mean squared residual over a grid of points. `grid` stands for all of
these points at once, so it has no shape:

```{code-cell}
grid = argument()
loss = mean(residual(grid) ** 2)

grid_points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
```

Then train as usual:

```{code-cell}
params = arrays(network)
grad = jit(D(loss, wrt=params))

for step in range(2001):
    if step % 500 == 0:
        print(f"Step {step:4d}: loss {loss(grid_points):.6f}")
    for param, g in zip(params, grad(grid_points)):
        param.value -= 0.5 * g
```

The gradient of this loss contains three derivatives inside each other: two with
respect to $x$, and one with respect to the weights. You only have to write them down.

## The result

Compare the network with the exact solution, drawn as dashed lines:

```{code-cell}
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

The lines are on top of each other. This is the largest difference on the grid:

```{code-cell}
print(abs(u(grid_points) - exact(grid_points)).max())
```

**Try it yourself:** let the rod also lose heat to the air around it. The equation
becomes $u_t = k\,u_{xx} - c\,u$, so add `c * u` to the residual, with $c = 0.5$. The
exact solution is then the old one times $e^{-c t}$.

In [](unknown-constant.md), you don't know $k$ and find it from measurements.
