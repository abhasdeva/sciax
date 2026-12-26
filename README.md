# sciax

Write neural networks and differential equations in Python the way you would
write them in maths. sciax is a small symbolic library built on
[JAX](https://github.com/jax-ml/jax).

```python
u = sin(pi * x) + t * x * (1 - x) * network
residual = derivative(u, wrt=t) - k * derivative(derivative(u, wrt=x), wrt=x)
```

These two lines, from [example_heat.py](example_heat.py), are a heat equation
whose solution contains a neural network. The unknown constant `k` is fitted to
measurements together with the network.

- Models, losses, and derivatives are all functions that you can call, combine,
  and differentiate again.
- Networks need no classes, and there are no parameters to pass around. When you
  update a weight, every expression that contains it uses the new value.
- Functions, gradients, and training steps can be compiled with JAX.

> **Early version.** sciax is an experiment, and its API will change. It has one
> layer type, no built-in optimizers, and no automated tests yet, and it has only
> been tried on small problems on a CPU.

## Installation

sciax needs Python 3.12 or newer.

```bash
pip install git+https://github.com/abhasdeva/sciax.git
```

## Functions and derivatives

Create the inputs of a function with `argument`, and build expressions from them:

```python
from sciax import argument, derivative, sin

x = argument(0, shape=())       # the first input, a single number
t = argument(1, shape=())       # the second input
u = x * t + sin(x)

u(3.0, 5.0)                     # 15.14112
derivative(u, wrt=x)(3.0, 5.0)  # 4.0100074
u(x, 0.0)                       # a new function of x, with t = 0
u([1.0, 3.0], [2.0, 5.0])       # two points at once
```

## Training a network

```python
from sciax import argument, array, arrays, derivative, jit, mean, nn

# The model is a function of one input point with 2 numbers
x = argument(0, shape=2)
layer1 = nn.linear(x, 8)
layer2 = nn.linear(nn.relu(layer1), 1)
model = nn.sigmoid(layer2)
nn.init(model, seed=42)

# The loss is a function of a whole dataset, so its inputs have no shape
X = argument(0)
Y = argument(1)
loss = mean((model(X) - Y) ** 2)

params = arrays(model)
grad = jit(derivative(loss, wrt=params))

inputs = array([[0, 0], [0, 1], [1, 0], [1, 1]])
targets = array([[0], [1], [1], [0]])
for _ in range(1000):
    for p, g in zip(params, grad(inputs, targets)):
        p -= 0.5 * g

model([0.0, 1.0])               # close to 1
```

## Good to know

- **With or without a shape:** an argument with a shape is one point, and extra
  leading axes are a batch of points. Derivatives are then taken at each point. An
  argument without a shape is a whole array, such as a dataset. Use `model(X)` in a
  loss, not `model`, so that each prediction is compared with its own target.
- **Compiling:** use `sciax.jit`, not `jax.jit`, which would keep using old weights.
- **Changing arrays:** `p -= 0.1` changes an array in place, and `p = p - 0.1` makes
  a new expression.

## Examples

Clone the repository to run them:

- [example.py](example.py): functions, derivatives, and fitting a curve
- [example_nn.py](example_nn.py): the network above
- [example_heat.py](example_heat.py): finding `k` in a heat equation

## Roadmap

The goal is to write neural networks and simulations in the same language, and to
combine them. None of this exists yet, and the order may change.

1. **Training:** optimizers such as Adam, more layers, and automated tests
2. **Finite elements:** solve equations written in weak form, similar to
   [FEniCSx](https://fenicsproject.org)
3. **Finite volumes:** solve conservation laws on a mesh, similar to
   [FiPy](https://www.ctcms.nist.gov/fipy/)

## Development

```bash
pip install -e .
pip install --group dev         # Ruff and Pyright, needs pip 25.1 or newer
ruff check .
pyright
```

## License

[BSD 3-Clause](LICENSE)
