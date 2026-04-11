import jax.numpy as jnp


class Expr:
    def __init__(self, op, args=()):
        self.op = op
        self.args = args

    @property
    def _is_var(self):
        return self.op is None and not self.args

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, Expr):
            return NotImplemented
        if self._is_var or other._is_var:
            return False
        return self.op is other.op and self.args == other.args

    def __hash__(self):
        if self._is_var:
            return id(self)
        return hash((id(self.op), self.args))

    def __call__(self, t, cache=None):
        if cache is None:
            cache = {}
        if self in cache:
            return cache[self]

        if self.op is None:
            res = t
        else:
            ev_args = [a(t, cache) if isinstance(a, Expr) else a for a in self.args]
            res = self.op(*ev_args)

        cache[self] = res
        return res

    def __getitem__(self, idx):
        return Expr(lambda val: val[idx], (self,))

    def __add__(self, other): return Expr(jnp.add, (self, other))
    def __radd__(self, other): return Expr(jnp.add, (other, self))
    def __mul__(self, other): return Expr(jnp.multiply, (self, other))
    def __rmul__(self, other): return Expr(jnp.multiply, (other, self))
    def __sub__(self, other): return Expr(jnp.subtract, (self, other))
    def __rsub__(self, other): return Expr(jnp.subtract, (other, self))
    def __truediv__(self, other): return Expr(jnp.divide, (self, other))
    def __rtruediv__(self, other): return Expr(jnp.divide, (other, self))
    def __pow__(self, other): return Expr(jnp.power, (self, other))
    def __neg__(self): return Expr(jnp.negative, (self,))


__all__ = ["Expr"]