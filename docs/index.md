# sciax

**Scientific computing with JAX that reads like math.**

Write neural networks and differential equations in Python the way you would write
them on paper. For example, this is the heat equation $u_t = k\,u_{xx}$ with
everything moved to one side:

```python
residual = D(u, t) - k * D(D(u, x), x)
```

The solution `u` can contain a neural network, and `k` can be an unknown constant.
Both are fitted in the same way.

- **New to sciax?** Read [](getting-started.md), which takes a few minutes.
- **Want to build something?** Follow the tutorials, starting with
  [](tutorials/fit-a-curve.md).
- **Getting strange results?** Check the [](common-mistakes.md).
- **Looking for a function?** See the [](api.md).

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

tutorials/fit-a-curve
tutorials/neural-network
tutorials/heat-equation
tutorials/unknown-constant
```

```{toctree}
:hidden:
:caption: Reference

common-mistakes
api
```
