---
file_format: mystnb
kernelspec:
  name: python3
---

# Train a neural network

In [](fit-a-curve.md), you knew the formula and only had to find two numbers in it.
Often there is no formula. A neural network is a flexible one: it has many unknown
numbers, called weights, and can take almost any shape.

In this tutorial, you train a small network to tell whether a point lies inside a
circle, using nothing but examples.

## The data

Pick 200 random points in a square. The target is 1 for points inside the circle and
0 for points outside:

```{code-cell}
import random

import matplotlib.pyplot as plt

from sciax import argument, array, arrays, derivative, jit, mean, nn, tanh


def random_points(count):
    return [
        [random.uniform(-1, 1), random.uniform(-1, 1)] for _ in range(count)
    ]


def is_inside(point):
    return 1.0 if point[0] ** 2 + point[1] ** 2 < 0.49 else 0.0


random.seed(0)
points = random_points(200)

inputs = array(points)
targets = array([is_inside(point) for point in points])

plt.figure(figsize=(4, 4))
plt.scatter(*zip(*points), c=targets.value, cmap="coolwarm")
plt.show()
```

The network never sees the circle, only these points and their colors.

`array` stores the data in a form that sciax can use directly. Plain lists work too,
but they have to be converted again in every step of the training, which is slow.

## One point as the input

In the last tutorial, the input was a single number. Here it is a point with 2
numbers, so its shape is 2:

```{code-cell}
p = argument(shape=2)
```

You can use the whole point `p`, or its two numbers `p[0]` and `p[1]`.

## The network

A layer multiplies its input by a matrix of weights $w$ and adds a vector $b$. A
function such as $\tanh$ between the layers lets the network draw curves, and not
only straight lines:

$$
h = \tanh(p\,w_1 + b_1), \qquad m = \sigma(h\,w_2 + b_2)
$$

This is the same in sciax:

```{code-cell}
hidden = tanh(nn.linear(p, 16))
model = nn.sigmoid(nn.linear(hidden, shape=()))

nn.init(model, seed=0)
```

- `nn.linear(p, 16)` turns the 2 numbers of a point into 16 numbers.
- `nn.linear(hidden, shape=())` turns those into a single number. The empty shape
  means the same as in `argument`.
- `nn.sigmoid` squeezes the result between 0 and 1.
- `nn.init` gives the weights random starting values. Without it, they are all zero,
  and most of them would never change.

`model` is an ordinary function. It has not learned anything yet, so its answer for
the center of the circle is not close to 1:

```{code-cell}
print(model([0.0, 0.0]))
```

## The loss

This is the same loss as before. `X` and `Y` have no shape, because they stand for
the whole dataset:

```{code-cell}
X = argument(0)
Y = argument(1)

loss = mean((model(X) - Y) ** 2)
print(loss(inputs, targets))
```

## Training

You don't have to list the weights yourself. `arrays` finds all of them in the model
and joins them into one vector:

```{code-cell}
params = arrays(model)

print(params.value.shape)
```

These are 2 × 16 weights and 16 numbers $b$ for the first layer, and 16 weights and one
number $b$ for the second.

The rest is the same as when you fitted a curve:

```{code-cell}
grad = jit(derivative(loss, wrt=params))

for step in range(2001):
    if step % 500 == 0:
        print(f"Step {step:4d}: loss {loss(inputs, targets):.4f}")
    params.value -= 2.0 * grad(inputs, targets)
```

## The result

To see what the network has learned, evaluate it on a fine grid. The colors show the
output of the network, and the black line is where it changes its mind:

```{code-cell}
:tags: [keep-colors]

size = 101
axis = [-1 + 2 * i / (size - 1) for i in range(size)]
grid = [[a, b] for b in axis for a in axis]
output = model(grid).reshape(size, size)

fig, ax = plt.subplots(figsize=(5, 4))
colors = ax.contourf(axis, axis, output, levels=20, cmap="coolwarm")
ax.contour(axis, axis, output, levels=[0.5], colors="black")
ax.add_patch(plt.Circle((0, 0), 0.7, fill=False, linestyle="--"))
ax.set_aspect("equal")
fig.colorbar(colors)
plt.show()
```

The dashed line is the real circle. The network found it fairly well from 200 points.

A better test is to use points that it has never seen:

```{code-cell}
new_points = random_points(1000)
answers = model(new_points) > 0.5

correct = sum(
    bool(answer) == bool(is_inside(point))
    for answer, point in zip(answers, new_points)
)
print(f"{correct} of {len(new_points)} new points are correct")
```

**Try it yourself:** change `is_inside` to another shape, such as a ring or two
circles. If the network struggles, give it a second hidden layer or more training
points.

Next, [](heat-equation.md) uses a network where there is no data at all.
