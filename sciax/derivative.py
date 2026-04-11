import jax
from .expr import Expr
from .traversal import replace, walk


def derivative(expr, wrt, mode=None):
    # If wrt is not the only variable, isolate it via replacement
    variables = [n for n in walk(expr) if n._is_var]
    if len(variables) == 1 and variables[0] is wrt:
        fn = expr
    else:
        z = Expr(None)
        fn = replace(expr, {wrt: z})

    if mode == "fwd":
        return Expr(jax.jacfwd(fn), (wrt,))
    elif mode == "rev":
        return Expr(jax.jacrev(fn), (wrt,))
    else:
        return Expr(jax.jacrev(fn), (wrt,))


__all__ = ["derivative"]