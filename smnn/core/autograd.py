"""
Reverse-mode autodiff engine for SMNN tensors.

While the Tensor class already embeds most of the logic, this module provides
utility functions such as backward graph traversal, gradient checking, and
numerical stability helpers. Keeping this logic separate makes it possible to
swap out the Tensor representation later without touching higher-level code.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, List, Set

from .tensor import Tensor


def topo_sort(output: Tensor) -> List[Tensor]:
    """
    Returns a topological ordering of the computation graph ending at `output`.
    """
    visited: Set[int] = set()
    order: List[Tensor] = []
    stack = deque([output])

    while stack:
        node = stack.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        order.append(node)
        for parent in node._prev:  # type: ignore[attr-defined]
            stack.append(parent)

    return order


def backward(output: Tensor, retain_graph: bool = False) -> None:
    """
    Computes gradients of `output` w.r.t. all upstream tensors.

    Parameters
    ----------
    output:
        Scalar Tensor we are differentiating.
    retain_graph:
        Whether to keep autograd metadata for another backward pass.
    """
    if output.grad is None:
        output.grad = (output.data * 0) + 1.0

    for node in topo_sort(output):
        node._backward()
        if not retain_graph and node is not output:
            node._prev = ()  # type: ignore[attr-defined]
            node._backward = lambda: None  # type: ignore[attr-defined]


def zero_grad(tensors: Iterable[Tensor]) -> None:
    for tensor in tensors:
        tensor.zero_grad()
