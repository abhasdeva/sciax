# sciax.optim

Optimizers for training. Both return what to subtract from the parameters, and do not
change the parameters themselves:

| | `adam` | `ssbroyden` |
|---|---|---|
| Update | `params.value -= rate * direction(grad(data))` | `params.value -= step(data)` |
| Suits | networks of any size, changing data | small networks, accurate solutions |

[](../examples/nonlinear-pdes.md) uses both for the same problem.

```{eval-rst}
.. autofunction:: sciax.optim.adam
.. autofunction:: sciax.optim.ssbroyden
```
