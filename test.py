"""Test derivatives of all mathematical functions."""
import jax.numpy as jnp
from sciax import (
    coordinates, derivative,
    sin
)

x = coordinates()
df = derivative(sin(x), x)
test_val = 0.5
print(f"d/dx sin(x) at {test_val}: {df(test_val):.4f} (expected: {jnp.cos(test_val):.4f})")

y = sin(x)**3
dy = derivative(y, sin(x))
print(f"d/d(sin(x)) sin^3(x) at {test_val}: {dy(test_val):.4f} (expected: {3*jnp.sin(test_val)**2: .4f})")

z = 2*sin(sin(x)**3)
dz = derivative(z, x)
print(f"d/dx 2*sin(sin(x)^3) at {test_val}: {dz(test_val):.4f} (expected: {2*jnp.cos(jnp.sin(test_val)**3)*3*jnp.sin(test_val)**2*jnp.cos(test_val):.4f})")