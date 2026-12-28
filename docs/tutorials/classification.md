---
file_format: mystnb
kernelspec:
  name: python3
---

# Classification

This tutorial trains a neural network to assign points to one of two classes. A network in
sciax is a formula, like any other expression. It is written without classes, and its
weights are variables like the parameters in [](regression.md). The tutorial covers

- arguments with several components,
- layers and activation functions from `nn`,
- `nn.init`, which sets the initial weights,
- `arrays`, which collects all weights of a network.

## Example problem

The two classes are the points inside and outside a circle. The training data consists
of 200 random points in a square. The target is 1 inside the circle and 0 outside:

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

The circle itself is not part of the data. Only the points and their labels are.

`array` converts the data once. Plain lists are accepted as well, but they are converted
again in every training step.

## Arguments with several components

The shape of an argument is the shape of one input. Here it is a point in the plane:

```{code-cell}
p = argument(shape=2)
```

Expressions can use the whole point `p` or its components `p[0]` and `p[1]`. The number of
points is not part of the shape, because a function of one point can be called with any
number of them.

## Layers

A layer is a function applied to an expression, and the result is a new expression. A
network with one hidden layer of 16 units and a $\tanh$ activation is

$$
h = \tanh(p\,w_1 + b_1), \qquad m = \sigma(h\,w_2 + b_2)
$$

In sciax:

```{code-cell}
layer = nn.linear(p, 16)
hidden = tanh(layer)
model = nn.sigmoid(nn.linear(hidden, shape=()))
```

- `nn.linear(p, 16)` maps the point to 16 numbers.
- `nn.linear(hidden, shape=())` maps these to a single number. The empty shape has the
  same meaning as in `argument`.
- `nn.sigmoid` limits the output to the range from 0 to 1.

Every part of the network is a function of `p` and can be called separately. `hidden`, for
example, gives the 16 values of the hidden layer.

## Weights

Each layer stores its weights and biases as arrays, available as `w` and `b`:

```{code-cell}
print(layer.w.value.shape, layer.b.value.shape)
```

All weights are zero by default, and most of them would then have a gradient of zero.
`nn.init` sets random initial weights in the whole network:

```{code-cell}
nn.init(model, seed=0)

print(model([0.0, 0.0]))
```

The output at the center of the circle is still far from the target 1.

`arrays` collects all weights and biases of an expression in one vector, however many
layers it has:

```{code-cell}
params = arrays(model)

print(params.value.shape)
```

The first layer has 2 × 16 weights and 16 biases, and the second has 16 weights and one
bias.

## Training

The loss, its gradient, and the training loop have the same form as for a formula with two
parameters. Cross-entropy is the more common loss for classification, but the mean squared
error is sufficient for this example:

```{code-cell}
X = argument(0)
Y = argument(1)

loss = mean((model(X) - Y) ** 2)
grad = jit(derivative(loss, wrt=params))

for step in range(2001):
    if step % 500 == 0:
        print(f"Step {step:4d}: loss {loss(inputs, targets):.4f}")
    params.value -= 2.0 * grad(inputs, targets)
```

## Evaluation on many points

The trained network is evaluated on all points of a fine grid in one call. The black line
is the decision boundary, where the output is 0.5:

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

The dashed line is the true circle, which the network approximates well given only 200
points.

The accuracy on points that were not used for training is a better measure:

```{code-cell}
new_points = random_points(1000)
answers = model(new_points) > 0.5

correct = sum(
    bool(answer) == bool(is_inside(point))
    for answer, point in zip(answers, new_points)
)
print(f"{correct} of {len(new_points)} new points are correct")
```

**Exercise:** replace `is_inside` with another region, such as a ring or two circles.
More complex regions may need a second hidden layer or more training points.

[](pinns.md) differentiates a network with respect to its
inputs and trains it without data.
