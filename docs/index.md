# sciax

**Scientific computing with JAX that reads like math.**

sciax expresses neural networks and differential equations in Python in a form close to
their mathematical notation. The residual of the heat equation $u_t = k\,u_{xx}$, for
example, is

```python
residual = D(u, t) - k * D(D(u, x), x)
```

The solution `u` can contain a neural network, and `k` can be an unknown constant. Both
are fitted in the same way.

- [](getting-started.md) introduces functions and derivatives.
- The tutorials cover [regression](tutorials/regression.md),
  [classification](tutorials/classification.md),
  [physics-informed neural networks](tutorials/pinns.md),
  [inverse problems](tutorials/inverse-problems.md),
  [nonlinear PDEs](tutorials/nonlinear-pdes.md), and
  [operator learning](tutorials/operator-learning.md).
- [](common-mistakes.md) lists errors that lead to wrong results without a message.
- The [](api.md) describes all functions.

:::{note}
sciax is an early version, and its API will change. The code is on
[GitHub](https://github.com/abhasdeva/sciax).
:::

```{toctree}
:hidden:

getting-started
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/regression
tutorials/classification
PINNs <tutorials/pinns>
tutorials/inverse-problems
tutorials/nonlinear-pdes
tutorials/operator-learning
```

```{toctree}
:hidden:
:caption: Reference

common-mistakes
api
```
