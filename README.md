<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
  <img src="docs/_static/logo-light.svg" alt="The sciax logo: the name written as a function call, scia(x)" width="300">
</picture>

# sciax

**Scientific computing with JAX that reads like math.**

sciax is a small symbolic library built on [JAX](https://github.com/jax-ml/jax). It
expresses neural networks and differential equations in Python in a form close to their
mathematical notation.

```python
from math import pi

from sciax import argument, array, nn, sin, tanh
from sciax import derivative as D

# A small network that gives one number at each point (x, t)
p = argument(shape=2)
x, t = p
network = nn.linear(tanh(nn.linear(p, 16)), shape=())
nn.init(network, seed=0)

# The heat equation, with an unknown constant k
u = sin(pi * x) + t * x * (1 - x) * network
k = array(0.0)
residual = D(u, t) - k * D(D(u, x), x)
```

The last line is the residual of the heat equation, ∂u/∂t = k ∂²u/∂x². Its solution `u`
contains a neural network. Training minimizes the residual and fits `u` to measurements,
which determines the weights of the network and `k` together.

- Models, losses, and derivatives are functions that can be called, combined, and
  differentiated again.
- Networks need no classes, and there are no parameters to pass around. Every expression
  that contains a weight uses its current value.
- Functions, gradients, and training steps can be compiled with JAX.

> **Early version.** sciax is an experiment, and its API will change. It has one
> layer type and two optimizers, and it has only been tried on small problems on a CPU.

**[Read the documentation](https://abhasdeva.github.io/sciax/)** for tutorials and the
API reference.

## Installation

sciax requires Python 3.12 or newer.

```bash
pip install git+https://github.com/abhasdeva/sciax.git
```

## Functions and derivatives

The inputs of a function are created with `argument`, and expressions are built from them:

```python
from sciax import argument, derivative, sin

x = argument(0, shape=())       # the first input, a single number
t = argument(1, shape=())       # the second input
u = x * t + sin(x)

u(3.0, 5.0)                     # 15.14112
derivative(u, wrt=x)(3.0, 5.0)  # 4.0100074
u(x, 0.0)                       # a new function of x, with t = 0
u([1.0, 3.0], [2.0, 5.0])       # two points at once

# The slope at each point, because x and t have the shape of a single number
derivative(u, wrt=x)([1.0, 3.0], [2.0, 5.0])
```

## Training a network

```python
from sciax import argument, array, arrays, derivative, jit, mean, nn

# The model is a function of one input point with 2 numbers
x = argument(shape=2)
layer1 = nn.linear(x, 8)
layer2 = nn.linear(nn.relu(layer1), 1)
model = nn.sigmoid(layer2)
nn.init(model, seed=42)

# The loss is a function of a whole dataset, so its inputs have no shape.
# model(X) applies the model to every point in it
X = argument(0)
Y = argument(1)
loss = mean((model(X) - Y) ** 2)

params = arrays(model)  # all the weights, as one vector
grad = jit(derivative(loss, wrt=params))  # sciax's jit, since jax.jit keeps old weights

inputs = array([[0, 0], [0, 1], [1, 0], [1, 1]])
targets = array([[0], [1], [1], [0]])
for _ in range(1000):
    params.value -= 0.5 * grad(inputs, targets)

model([0.0, 1.0])               # close to 1
```

The loop above is plain gradient descent. Two optimizers are available, and both return
what to subtract from the parameters:

```python
from sciax import adam, ssbroyden

# For networks of any size
direction = adam(params)
params.value -= 0.01 * direction(grad(inputs, targets))

# For accurate solutions with small networks, without a learning rate
step = ssbroyden(loss, params)
params.value -= step(inputs, targets)
```

## Tutorials

- [Regression](https://abhasdeva.github.io/sciax/tutorials/regression.html): fitting the
  parameters of a formula
- [Classification](https://abhasdeva.github.io/sciax/tutorials/classification.html):
  training a neural network on labeled points
- [PINNs](https://abhasdeva.github.io/sciax/tutorials/pinns.html): solving the heat
  equation with a neural network
- [Inverse problems](https://abhasdeva.github.io/sciax/tutorials/inverse-problems.html):
  estimating an unknown constant of an equation from measurements
- [Nonlinear PDEs](https://abhasdeva.github.io/sciax/tutorials/nonlinear-pdes.html):
  solving Burgers' equation, whose solution has a steep front
- [Operator learning](https://abhasdeva.github.io/sciax/tutorials/operator-learning.html):
  training a DeepONet to integrate functions

## Examples

The examples are part of the repository and run with, for example,
`python examples/network.py`, once sciax is installed:

- [basics.py](examples/basics.py): functions, derivatives, and fitting a curve
- [network.py](examples/network.py): the network above
- [heat_equation.py](examples/heat_equation.py): finding `k` in a heat equation

## Roadmap

The goal is to write neural networks and simulations in the same language, and to
combine them. The following does not exist yet, and the order may change.

1. **Training:** more layers and optimizers
2. **Finite elements:** solve equations written in weak form, similar to
   [FEniCSx](https://fenicsproject.org)
3. **Finite volumes:** solve conservation laws on a mesh, similar to
   [FiPy](https://www.ctcms.nist.gov/fipy/)

## Development

```bash
pip install -e .
pip install --group dev         # pytest, Ruff, and Pyright, needs pip 25.1 or newer
pytest
ruff check .
pyright

pip install --group docs        # Sphinx and the tools for the documentation
sphinx-build -W docs docs/_build/html
```

## License

[BSD 3-Clause](LICENSE)
