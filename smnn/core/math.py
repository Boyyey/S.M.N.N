"""
Numerical helpers and activation utilities shared across SMNN modules.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple


def relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def relu_prime(x: float) -> float:
    return 1.0 if x > 0 else 0.0


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_prime(x: float) -> float:
    s = sigmoid(x)
    return s * (1.0 - s)


def tanh(x: float) -> float:
    return math.tanh(x)


def tanh_prime(x: float) -> float:
    y = math.tanh(x)
    return 1.0 - y * y


ACTIVATIONS: dict[str, Tuple[Callable[[float], float], Callable[[float], float]]] = {
    "relu": (relu, relu_prime),
    "sigmoid": (sigmoid, sigmoid_prime),
    "tanh": (tanh, tanh_prime),
}
