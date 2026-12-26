---
file_format: mystnb
kernelspec:
  name: python3
---

# Getting started

This page shows the main idea of sciax: you write a function as a formula, and then
call it or differentiate it.

## Install

sciax needs Python 3.12 or newer:

```bash
pip install git+https://github.com/abhasdeva/sciax.git
```

## Write a function

On paper, you might write $u(x, t) = x\,t + \sin(x)$. In sciax, first create the
inputs `x` and `t`, and then write the formula:

```{code-cell}
from sciax import argument, derivative, sin

x = argument(0, shape=())
t = argument(1, shape=())

u = x * t + sin(x)
```

The first value, `0` or `1`, is the position of the input when you call the
function, counted from 0 as usual in Python. `shape=()` means that the input is a
single number.

Nothing is computed yet, because `u` is a formula. Call it to get a value:

```{code-cell}
print(u(3.0, 5.0))
```

## Evaluate many points at once

Pass lists or arrays to evaluate the function at several points. This computes
$u(1, 2)$ and $u(3, 5)$:

```{code-cell}
print(u([1.0, 3.0], [2.0, 5.0]))
```

A single number is combined with every point, which here gives $u(1, 2)$ and
$u(3, 2)$:

```{code-cell}
print(u([1.0, 3.0], 2.0))
```

## Differentiate

`derivative` gives a new function, with the same inputs. The derivative of $u$ with
respect to $x$ is $t + \cos(x)$:

```{code-cell}
u_x = derivative(u, wrt=x)

print(u_x(3.0, 5.0))
print(u_x([1.0, 3.0], [2.0, 5.0]))
```

Because the result is a function too, you can differentiate it again. The second
derivative is $-\sin(x)$:

```{code-cell}
u_xx = derivative(u_x, wrt=x)

print(u_xx(3.0, 5.0))
```

In long equations, a shorter name is easier to read:

```{code-cell}
from sciax import derivative as D

residual = D(u, t) - D(D(u, x), x)
print(residual(3.0, 5.0))
```

## Put one function into another

Pass a function instead of a number to replace an input. This gives $u(x, 0)$, a
function of $x$ only:

```{code-cell}
start = u(x, 0.0)

print(start(3.0))
```

Replacing the first input, as in `u(2.0, t)`, works too, but the result still expects
two values. `t` was created with position 1, so it is always the second one. To get a
function of one input, pass a new argument with position 0, which is the default:

```{code-cell}
s = argument(shape=())
end = u(2.0, s)

print(end(5.0))
```

## Next step

So far, every number in the formulas was known. In [](tutorials/fit-a-curve.md), you
let sciax find the unknown ones from data.
