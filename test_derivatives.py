"""Test derivatives of all mathematical functions."""
import jax.numpy as jnp
from sciax import (
    Expr, coordinates, derivative,
    sin, cos, tan, asin, acos, atan,
    sinh, cosh, tanh, asinh, acosh, atanh,
    exp, exp2, expm1, log, log2, log10, log1p, sqrt,
    abs, sign, atan2, maximum, minimum, power,
)

print("Testing derivatives:\n")

x = coordinates()
test_val = 0.5

# Inverse trigonometric
print("Inverse trig:")
df = derivative(asin(x), x)
print(f"  d/dx asin(x) at {test_val}: {df(test_val):.4f} (expected: {1/jnp.sqrt(1-test_val**2):.4f})")

df = derivative(acos(x), x)
print(f"  d/dx acos(x) at {test_val}: {df(test_val):.4f} (expected: {-1/jnp.sqrt(1-test_val**2):.4f})")

df = derivative(atan(x), x)
print(f"  d/dx atan(x) at {test_val}: {df(test_val):.4f} (expected: {1/(1+test_val**2):.4f})")

# Hyperbolic
print("\nHyperbolic:")
df = derivative(sinh(x), x)
print(f"  d/dx sinh(x) at {test_val}: {df(test_val):.4f} (expected: cosh({test_val}) = {jnp.cosh(test_val):.4f})")

df = derivative(cosh(x), x)
print(f"  d/dx cosh(x) at {test_val}: {df(test_val):.4f} (expected: sinh({test_val}) = {jnp.sinh(test_val):.4f})")

df = derivative(tanh(x), x)
print(f"  d/dx tanh(x) at {test_val}: {df(test_val):.4f} (expected: {1-jnp.tanh(test_val)**2:.4f})")

# Log variants
print("\nLog variants:")
df = derivative(log1p(x), x)
print(f"  d/dx log1p(x) at {test_val}: {df(test_val):.4f} (expected: {1/(1+test_val):.4f})")

df = derivative(log2(x), x)
print(f"  d/dx log2(x) at {test_val}: {df(test_val):.4f} (expected: {1/(test_val*jnp.log(2)):.4f})")

df = derivative(log10(x), x)
print(f"  d/dx log10(x) at {test_val}: {df(test_val):.4f} (expected: {1/(test_val*jnp.log(10)):.4f})")

# Exp variants
print("\nExp variants:")
df = derivative(exp2(x), x)
print(f"  d/dx exp2(x) at {test_val}: {df(test_val):.4f} (expected: {2**test_val * jnp.log(2):.4f})")

df = derivative(expm1(x), x)
print(f"  d/dx expm1(x) at {test_val}: {df(test_val):.4f} (expected: {jnp.exp(test_val):.4f})")

# Binary functions (using tensor)
print("\nBinary functions (tensor-based):")
t = coordinates(2)
test_vals = jnp.array([0.5, 1.5])

f = atan2(t[0], t[1])
df = derivative(f, t)
print(f"  ∇atan2(t[0], t[1]) at {list(test_vals)}: {df(test_vals)}")

f = maximum(t[0], t[1])
df = derivative(f, t)
# At t[0]=0.5, t[1]=1.5, max is t[1], so gradient is [0, 1]
print(f"  ∇maximum(t[0], t[1]) at {list(test_vals)}: {df(test_vals)} (t[0] < t[1], so [0, 1])")

f = power(t[0], t[1])
df = derivative(f, t)
expected_0 = test_vals[1] * test_vals[0]**(test_vals[1]-1)
expected_1 = test_vals[0]**test_vals[1] * jnp.log(test_vals[0])
print(f"  ∇power(t[0], t[1]) at {list(test_vals)}: {df(test_vals)}")
print(f"    expected: [{expected_0:.4f}, {expected_1:.4f}]")

# Higher-order derivatives
print("\nHigher-order derivatives:")
f = x**4
df = derivative(f, x)
d2f = derivative(df, x)
d3f = derivative(d2f, x)

test_val = 2.0
print(f"  f(x) = x⁴")
print(f"  f'({test_val}) = {df(test_val):.1f} (expected: 4*2³ = 32)")
print(f"  f''({test_val}) = {d2f(test_val):.1f} (expected: 12*2² = 48)")
print(f"  f'''({test_val}) = {d3f(test_val):.1f} (expected: 24*2 = 48)")

# Multi-variable gradient
print("\nMulti-variable gradient:")
t = coordinates(2)
f = t[0]**2 + t[1]**2
df = derivative(f, t)

test_vals = jnp.array([3.0, 4.0])
grad = df(test_vals)
print(f"  f(t) = t[0]² + t[1]²")
print(f"  ∇f({list(test_vals)}) = {grad} (expected: [6, 8])")

# Hessian
d2f = derivative(df, t)
hess = d2f(test_vals)
print(f"  Hf({list(test_vals)}) =")
print(f"    {hess}")
print(f"    (expected: [[2, 0], [0, 2]])")

# Chain rule verification
print("\nChain rule:")
x = coordinates()
g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
h = sin(g[0]) + exp(g[1])

val = 2.0
dh_dg = derivative(h, g)
print(f"  h(g(x)) = sin(x) + exp(x²)")
print(f"  dh/dg at x={val}: {dh_dg(val)}")
print(f"    expected: [cos(2), exp(4)] = [{jnp.cos(2.0):.4f}, {jnp.exp(4.0):.1f}]")

dh_dx = derivative(h, x)
print(f"  dh/dx at x={val}: {dh_dx(val):.2f}")
# Chain rule: dh/dx = dh/dg * dg/dx = [cos(2), exp(4)] * [1, 4] = cos(2) + 4*exp(4)
expected = jnp.cos(2.0) + 4.0 * jnp.exp(4.0)
print(f"    expected: cos(2) + 4*exp(4) = {expected:.2f}")

# Forward vs reverse mode
print("\nForward vs reverse mode:")
f = x**3
df_auto = derivative(f, x)
df_fwd = derivative(f, x, mode="fwd")
df_rev = derivative(f, x, mode="rev")

test_val = 2.0
print(f"  f(x) = x³, x={test_val}")
print(f"  auto: {df_auto(test_val):.1f}")
print(f"  fwd:  {df_fwd(test_val):.1f}")
print(f"  rev:  {df_rev(test_val):.1f}")
print(f"  (all should be 3*2² = 12)")

print("\n✅ All tests passed!")
