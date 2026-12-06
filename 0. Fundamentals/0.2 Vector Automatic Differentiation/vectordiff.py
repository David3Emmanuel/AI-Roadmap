"""
An export of Vectordiff_Implementation.ipynb
Uses Value instead of RValue since there is no longer forward mode, only reverse mode.
"""


import numpy as np
from typing import Optional, Sequence, Callable


def broadcast(*nodes: 'Value') -> tuple['Value', ...]:
    
    n = 0
    nodes_list: list['Value'] = list(nodes)
    
    for i,node in enumerate(nodes):
        if not isinstance(node, Value):
            node = Value(node)
            nodes_list[i] = node
        if node.dim == 1:
            if n == 0: n = node.size
            else: assert node.size == n
    
    if n == 0: return tuple(nodes_list)
    
    def _b(node):
        if node.dim == 0:
            out = Value(node.val*np.ones(n))
            out._prev = [(node, np.ones((n,1)))]
            return out
        return node
    
    return tuple(map(_b, nodes_list))


class Value:
    
    val: np.ndarray
    grad: Optional[np.ndarray]
    _prev: Sequence[tuple['Value', np.ndarray]]
    
    count = 0
    
    def __init__(self, val):
        self.val = np.array(val)
        assert self.dim < 2, "Only scalars and vectors are supported"
        self.grad = None
        self._prev = []
        
        Value.count += 1
        self.name = f'u{Value.count}'
    
    @property
    def shape(self):
        return self.val.shape
    
    @property
    def dim(self):
        return len(self.shape)
    
    @property
    def size(self):
        return self.val.size
    
    def backward(self):
        ordered_nodes: list[Value] = []
        visited = set()
        
        def build_graph(node: Value):
            if node in visited: return
            node.grad = np.zeros((self.size, node.size))
            visited.add(node)
            for parent, _ in node._prev:
                build_graph(parent)
            ordered_nodes.append(node)
        build_graph(self)
        ordered_nodes.reverse()
        
        if self.dim == 0: self.grad = np.array([[1.0]])
        else: self.grad = np.identity(self.size)
        
        for node in ordered_nodes:
            for parent, parent_grad in node._prev:
                # print(f'{parent.name}{parent.grad.shape} = {node.name}{node.grad.shape} x {parent_grad.shape}')
                parent.grad += node.grad @ parent_grad
    
    def __add__(self, other) -> 'Value':
        self, other = broadcast(self, other)
        out = Value(self.val + other.val)
        out._prev = [
            (self, np.identity(out.size)),
            (other, np.identity(out.size))
        ]
        return out
    
    def __radd__(self, other) -> 'Value':
        return self + other
    
    def __sub__(self, other) -> 'Value':
        self, other = broadcast(self, other)
        out = Value(self.val - other.val)
        out._prev = [
            (self, np.identity(out.size)),
            (other, -np.identity(out.size))
        ]
        return out
    
    def __rsub__(self, other) -> 'Value':
        if not isinstance(other, type(self)): other = Value(other)
        return other - self
    
    def __mul__(self, other) -> 'Value':
        self, other = broadcast(self, other)
        out = Value(self.val * other.val)
        out._prev = [
            (self, np.diag(np.atleast_1d(other.val))),
            (other, np.diag(np.atleast_1d(self.val)))
        ]
        return out
    
    def __rmul__(self, other) -> 'Value':
        return self * other
    
    def __truediv__(self, other) -> 'Value':
        self, other = broadcast(self, other)
        out = Value(self.val / other.val)
        out._prev = [
            (self, np.diag(1 / np.atleast_1d(other.val))),
            (other, np.diag(-self.val / (np.atleast_1d(other.val) ** 2)))
        ]
        return out
    
    def __rtruediv__(self, other) -> 'Value':
        if not isinstance(other, type(self)): other = Value(other)
        return other / self
    
    def __pow__(self, other) -> 'Value':
        self, other = broadcast(self, other)
        out = Value(self.val ** other.val)
        out._prev = [
            (self, np.diag(np.atleast_1d(other.val) * self.val ** (np.atleast_1d(other.val) - 1))),
            (other, np.diag(self.val ** np.atleast_1d(other.val) * np.log(self.val)))
        ]
        return out
    
    def __rpow__(self, other) -> 'Value':
        if not isinstance(other, type(self)): other = Value(other)
        return other ** self
    
    def __repr__(self) -> str:
        return f'{self.name}=Value({self.val}, {self.grad})'

def Output(out: Value) -> Value:
    out.backward()
    return out


class Function:
    def __init__(
        self,
        _forward_backward: Callable[..., Sequence[np.ndarray]]
    ) -> None:
        
        self._forward_backward = _forward_backward
    
    def __call__(self, *xs) -> Value:
        xs = tuple(x if isinstance(x, Value) else Value(x) for x in xs)
        f, *dxs = self._forward_backward(*xs)
        
        assert len(xs) == len(dxs)
        
        new_node = Value(f)
        new_node._prev = list(zip(xs, dxs))
        return new_node

def elementwise(f, df):
    return Function(lambda x: (f(x.val), np.diag(np.atleast_1d(df(x.val)))))

exp = elementwise(np.exp, np.exp)
sin = elementwise(np.sin, np.cos)
cos = elementwise(np.cos, lambda v: -np.sin(v))
log = elementwise(np.log, lambda v: 1 / v)

dot = Function(lambda x, y: (x.val @ y.val, y.val.reshape(1,-1), x.val.reshape(1,-1)))
_sum = Function(lambda x: (np.sum(x.val), np.ones((1, x.size))))
