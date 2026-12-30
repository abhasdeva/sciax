# API reference

An expression that contains arguments is a **function** and can be called. Any other
expression is an **array** and has a value. Arrays can be printed, iterated over, and
converted to a number with `float`. `.value` returns the value as a JAX array. It can be
set for arrays created with `array`, with `arrays`, or by a layer.

## [sciax](api/sciax.md)

| Name | Purpose |
|---|---|
| {py:func}`argument <sciax.argument>` | creates an input of a function |
| {py:func}`array <sciax.array>` | creates an array for data, constants, or values to fit |
| {py:func}`arrays <sciax.arrays>` | joins all arrays of an expression in one vector |
| {py:func}`derivative <sciax.derivative>` | differentiates an expression |
| {py:func}`jit <sciax.jit>` | compiles a function |
| {py:class}`Expr <sciax.Expr>` | defines an operation that sciax does not provide |
| [Math functions](api/sciax.md#math-functions) | `sin`, `exp`, `sqrt`, and others |
| {py:func}`sum <sciax.sum>`, {py:func}`mean <sciax.mean>` | combine the numbers of each point, or all points |

## [sciax.nn](api/nn.md)

| Name | Purpose |
|---|---|
| {py:func}`linear <sciax.nn.linear>` | applies a linear layer |
| {py:func}`init <sciax.nn.init>` | sets random initial weights |
| {py:func}`relu <sciax.nn.relu>`, {py:func}`sigmoid <sciax.nn.sigmoid>`, {py:func}`log_softmax <sciax.nn.log_softmax>` | activation functions |

## [sciax.optim](api/optim.md)

| Name | Purpose |
|---|---|
| {py:func}`adam <sciax.optim.adam>` | for networks of any size |
| {py:func}`ssbroyden <sciax.optim.ssbroyden>` | for accurate solutions with small networks |

```{toctree}
:hidden:

api/sciax
api/nn
api/optim
```
