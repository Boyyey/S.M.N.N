"""
Lightweight tensor and autograd utilities.

The SMNN project mostly works with neuron-level scalars, but we keep a tiny
Tensor wrapper so more advanced experiments (e.g., convolutional front-ends
or differentiable metrics) can reuse the same infrastructure without jumping
to PyTorch or JAX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, int, Sequence[float], np.ndarray]


def _ensure_array(data: ArrayLike) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data.astype(np.float64)
    return np.array(data, dtype=np.float64)


@dataclass
class Tensor:
    """
    Minimal differentiable tensor.

    Each Tensor keeps track of the op that created it and its parents so we can
    perform reverse-mode autodiff over arbitrary scalar / vector expressions.
    """

    data: np.ndarray
    requires_grad: bool = False
    name: Optional[str] = None

    def __post_init__(self) -> None:
        self.data = _ensure_array(self.data)
        self.grad: Optional[np.ndarray] = (
            np.zeros_like(self.data) if self.requires_grad else None
        )
        self._prev: Tuple[Tensor, ...] = ()
        self._op: str = ""
        self._backward: Callable[[], None] = lambda: None

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------
    def zero_grad(self) -> None:
        if self.requires_grad and self.grad is not None:
            self.grad[...] = 0.0

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False, name=self.name)

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError("Tensor.item() only works on scalars")
        return float(self.data)

    # ------------------------------------------------------------------
    # Autograd-enabled operations
    # ------------------------------------------------------------------
    def _create_output(
        self, data: np.ndarray, *parents: "Tensor", op: str = ""
    ) -> "Tensor":
        requires_grad = any(parent.requires_grad for parent in parents)
        out = Tensor(data, requires_grad=requires_grad)
        out._prev = parents
        out._op = op
        return out

    def _accumulate_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += grad

    # Binary ops -------------------------------------------------------
    def __add__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._create_output(self.data + other.data, self, other, op="add")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate_grad(out.grad)
            if other.requires_grad:
                other._accumulate_grad(out.grad)

        out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-other)

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return (-self) + other

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._create_output(self.data * other.data, self, other, op="mul")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate_grad(other.data * out.grad)
            if other.requires_grad:
                other._accumulate_grad(self.data * out.grad)

        out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._create_output(self.data / other.data, self, other, op="div")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate_grad(out.grad / other.data)
            if other.requires_grad:
                other._accumulate_grad(-self.data * out.grad / (other.data ** 2))

        out._backward = _backward
        return out

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return Tensor(other).__truediv__(self)

    def __matmul__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._create_output(self.data @ other.data, self, other, op="matmul")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate_grad(out.grad @ other.data.T)
            if other.requires_grad:
                other._accumulate_grad(self.data.T @ out.grad)

        out._backward = _backward
        return out

    # Unary ops --------------------------------------------------------
    def __neg__(self) -> "Tensor":
        out = self._create_output(-self.data, self, op="neg")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate_grad(-out.grad)

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        data = np.maximum(0.0, self.data)
        out = self._create_output(data, self, op="relu")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad * (self.data > 0).astype(np.float64)
                self._accumulate_grad(grad)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        data = np.tanh(self.data)
        out = self._create_output(data, self, op="tanh")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad * (1 - data**2)
                self._accumulate_grad(grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        data = 1 / (1 + np.exp(-self.data))
        out = self._create_output(data, self, op="sigmoid")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad * data * (1 - data)
                self._accumulate_grad(grad)

        out._backward = _backward
        return out

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> "Tensor":
        data = self.data.sum(axis=axis, keepdims=False)
        out = self._create_output(data, self, op="sum")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad
                while np.ndim(grad) < np.ndim(self.data):
                    grad = np.expand_dims(grad, axis=0)
                self._accumulate_grad(np.ones_like(self.data) * grad)

        out._backward = _backward
        return out

    def mean(self) -> "Tensor":
        data = self.data.mean()
        out = self._create_output(data, self, op="mean")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad * np.ones_like(self.data) / self.data.size
                self._accumulate_grad(grad)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # Representations
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"Tensor(name={self.name}, shape={self.data.shape}, "
            f"requires_grad={self.requires_grad})"
        )


# Convenience constructors --------------------------------------------------
def tensor(data: ArrayLike, requires_grad: bool = False, name: Optional[str] = None) -> Tensor:
    return Tensor(data, requires_grad=requires_grad, name=name)


def zeros(shape: Iterable[int], requires_grad: bool = False) -> Tensor:
    return Tensor(np.zeros(tuple(shape), dtype=np.float64), requires_grad=requires_grad)


def ones(shape: Iterable[int], requires_grad: bool = False) -> Tensor:
    return Tensor(np.ones(tuple(shape), dtype=np.float64), requires_grad=requires_grad)
