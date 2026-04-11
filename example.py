import jax.numpy as jnp
from sciax import (
    Expr, derivative, walk, replace,
    sin, cos, exp, tanh, sinh, log2, log1p,
    asin, acos, abs, floor, ceil,
    atan2, maximum, minimum, power,
)

# --- Single variable ---
x = Expr(None)

f = sin(x) + x**2
print("f(2.0):", f(2.0))

df = derivative(f, x)
print("f'(2.0):", df(2.0))

d2f = derivative(df, x)
print("f''(2.0):", d2f(2.0))

# Forward mode
df_fwd = derivative(f, x, mode="fwd")
print("f'(2.0) [fwd]:", df_fwd(2.0))

# --- Tensor input with slicing ---
t = Expr(None)

# f(t) = sin(t[0]) + exp(t[1])
g = sin(t[0]) + exp(t[1])
val = jnp.array([2.0, 4.0])
print("\ng(t) = sin(t[0]) + exp(t[1])")
print(f"g({list(val)}):", g(val))

# Jacobian: [cos(t[0]), exp(t[1])]
dg = derivative(g, t)
print(f"∇g({list(val)}):", dg(val))

# Hessian
d2g = derivative(dg, t)
print(f"Hg({list(val)}):\n", d2g(val))

# --- Multi-variable as tensor ---
# f(t) = t[0]² + t[1]²
h = t[0]**2 + t[1]**2
val = jnp.array([3.0, 4.0])
print(f"\nh(t) = t[0]² + t[1]²")
print(f"h({list(val)}):", h(val))

# Gradient: [2*t[0], 2*t[1]]
dh = derivative(h, t)
print(f"∇h({list(val)}):", dh(val))

# --- Chained expressions ---
# g(x) = [x, x²], h(g) = sin(g[0]) + exp(g[1])
x = Expr(None)
g = Expr(lambda v: jnp.stack([v, v**2]), (x,))
h = sin(g[0]) + exp(g[1])

val = 2.0
print(f"\nh(g(x)) = sin(x) + exp(x²)")
print(f"h({val}):", h(val))

dh_dg = derivative(h, g)
print(f"dh/dg at x={val}:", dh_dg(val))

dh_dx = derivative(h, x)
print(f"dh/dx at x={val}:", dh_dx(val))

# --- DAG traversal ---
print(f"\nNodes in h: {len(walk(h))}")

y = Expr(None)
h2 = replace(h, {x: y})
print(f"h(2.0) = {h(2.0)}, h_replaced(2.0) = {h2(2.0)}")

# Structural equality
print(f"sin(x) == sin(x): {sin(x) == sin(x)}")
print(f"Expr(None) == Expr(None): {Expr(None) == Expr(None)}")

# --- Math functions ---
x = Expr(None)

print(f"\ntanh(2.0) = {tanh(x)(2.0):.4f}")
print(f"d/dx tanh(x)|₂ = {derivative(tanh(x), x)(2.0):.4f}")

print(f"asin(0.5) + acos(0.5) = {(asin(x) + acos(x))(0.5):.4f} (π/2 = {jnp.pi/2:.4f})")
print(f"log1p(0.01) = {log1p(x)(0.01):.6f}")
print(f"|2²-4·2+3| = {abs(x**2 - 4*x + 3)(2.0):.1f}")
print(f"floor(2.7)+ceil(2.7) = {(floor(x) + ceil(x))(2.7):.0f}")

# Complex: f(x) = sinh(|x|) + log2(1 + x²)
f = sinh(abs(x)) + log2(1 + x**2)
print(f"\nsinh(|x|) + log2(1+x²)")
print(f"f(3.0) = {f(3.0):.4f}")
print(f"f'(3.0) = {derivative(f, x)(3.0):.4f}")

# --- Binary ops via symbolic functions ---
t = Expr(None)
x, y = t[0], t[1]
print(f"\natan2(1, 1) = {atan2(x, y)(jnp.array([1.0, 1.0])):.4f} (π/4 = {jnp.pi/4:.4f})")
print(f"max(3, 5) = {maximum(x, y)(jnp.array([3.0, 5.0])):.1f}")
print(f"min(3, 5) = {minimum(x, y)(jnp.array([3.0, 5.0])):.1f}")
print(f"pow(2, 3) = {power(x, y)(jnp.array([2.0, 3.0])):.1f}")