---
file_format: mystnb
kernelspec:
  name: python3
---

# Getting started

In sciax, a function is written as a formula. It can then be evaluated, differentiated,
and combined with other functions.

## Install

sciax requires Python 3.12 or newer:

```bash
pip install sciax
```

## Write a function

The function $u(x, t) = x\,t + \sin(x)$ is written in two steps: the arguments `x` and
`t`, and then the formula:

```{code-cell}
from sciax import argument, derivative, sin

x = argument(0)
t = argument(1)

u = x * t + sin(x)
```

The value `0` or `1` is the position of the argument in a call. Each of these arguments
is a single number.

`u` is a symbolic expression. Calling it evaluates the formula:

```{code-cell}
print(u(3.0, 5.0))
```

## Evaluate many points at once

Lists and arrays are interpreted as several points. This call computes $u(1, 2)$ and
$u(3, 5)$:

```{code-cell}
print(u([1.0, 3.0], [2.0, 5.0]))
```

A single number is combined with every point, here giving $u(1, 2)$ and $u(3, 2)$:

```{code-cell}
print(u([1.0, 3.0], 2.0))
```

## Differentiate

`derivative` returns a new function of the same arguments. The derivative of $u$ with
respect to $x$ is $t + \cos(x)$:

```{code-cell}
u_x = derivative(u, wrt=x)

print(u_x(3.0, 5.0))
print(u_x([1.0, 3.0], [2.0, 5.0]))
```

The result can be differentiated again. The second derivative is $-\sin(x)$:

```{code-cell}
u_xx = derivative(u_x, wrt=x)

print(u_xx(3.0, 5.0))
```

A shorter name keeps long equations readable:

```{code-cell}
from sciax import derivative as D

residual = D(u, t) - D(D(u, x), x)
print(residual(3.0, 5.0))
```

## Compose functions

Calling a function with another function composes the two. Mixed calls are possible as
well: $u(x, 0)$ is a function of $x$ only:

```{code-cell}
start = u(x, 0.0)

print(start(3.0))
```

The position belongs to the argument. `u(2.0, t)` therefore still expects two values,
because `t` has position 1. Replacing it with an argument at position 0, the default,
gives a function of one argument:

```{code-cell}
s = argument()
end = u(2.0, s)

print(end(5.0))
```

## Use points with several numbers

`shape=2` makes an argument a point with two numbers. Unpacking it gives its components.
Formulas can contain the components or the whole point:

```{code-cell}
from sciax import mean, sum

p = argument(shape=2)
x, y = p
points = [[1.0, 2.0], [3.0, 4.0]]

print((x * y)(points))
print(sum(p**2)(points))
```

`sum` adds up the numbers of each point, here $1^2 + 2^2$ and $3^2 + 4^2$. The result has
one number for each of the two points.

## Combine all points

If a function has a single number for each point, there is nothing to add up within a
point. `sum` and `mean` then go over all the points in the call:

```{code-cell}
print(sum(x)(points))
print(mean(sum(p**2))(points))
```

The second line averages the two sums of squares from above. The losses in the examples
are means of this kind.
