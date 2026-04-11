from .expr import Expr


def walk_bottom_up(expr):
    """Return all unique Expr nodes in topological order (leaves first)."""
    visited = set()
    order = []
    stack = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in visited:
            continue
        if expanded:
            visited.add(id(node))
            order.append(node)
            continue
        stack.append((node, True))
        for a in reversed(node.args):
            if isinstance(a, Expr) and id(a) not in visited:
                stack.append((a, False))
    return order


def walk_top_down(expr):
    """Return all unique Expr nodes in pre-order (parents first)."""
    visited = set()
    order = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        order.append(node)
        for a in reversed(node.args):
            if isinstance(a, Expr) and id(a) not in visited:
                stack.append(a)
    return order


def walk(expr, top_down=False):
    """Return all unique Expr nodes.
    
    If top_down is True, returns nodes parents-first.
    Otherwise, defaults to leaves-first topological order.
    """
    if top_down:
        return walk_top_down(expr)
    return walk_bottom_up(expr)


def replace(expr, mapping):
    """Return a new expression DAG with subexpressions substituted.

    mapping: dict of {old_expr: new_expr} matched by identity.
    Rebuilds only the parts of the graph that are affected.
    Uses bottom-up reconstruction with top-down early pruning.
    """
    cache = {}
    stack = [(expr, False)]
    
    while stack:
        node, expanded = stack.pop()
        
        if id(node) in cache:
            continue
            
        if node in mapping:
            cache[id(node)] = mapping[node]
            continue
            
        if expanded:
            new_args = tuple(
                cache[id(a)] if isinstance(a, Expr) else a
                for a in node.args
            )
            if all(new is old for new, old in zip(new_args, node.args)):
                cache[id(node)] = node
            else:
                cache[id(node)] = Expr(node.op, new_args)
        else:
            stack.append((node, True))
            for a in reversed(node.args):
                if isinstance(a, Expr) and id(a) not in cache:
                    stack.append((a, False))
                    
    return cache[id(expr)]


def map_nodes(expr, fn):
    """Apply fn to each node bottom-up, rebuilding the DAG.

    fn receives the already-rebuilt node. If fn returns the same object,
    no further rebuild is triggered.
    """
    cache = {}
    for node in walk(expr):
        nid = id(node)
        new_args = tuple(
            cache[id(a)] if isinstance(a, Expr) else a
            for a in node.args
        )
        if all(new is old for new, old in zip(new_args, node.args)):
            rebuilt = node
        else:
            rebuilt = Expr(node.op, new_args)
        cache[nid] = fn(rebuilt)
    return cache[id(expr)]


__all__ = ["walk", "walk_bottom_up", "walk_top_down", "replace", "map_nodes"]
