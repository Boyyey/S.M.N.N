from __future__ import annotations

from typing import Dict, Iterable


def mse(outputs: Iterable[float], targets: Iterable[float]) -> float:
    total = 0.0
    count = 0
    for y, t in zip(outputs, targets):
        diff = y - t
        total += diff * diff
        count += 1
    return total / max(1, count)


def mse_grad(outputs: Dict[int, float], targets: Dict[int, float]) -> Dict[int, float]:
    grads: Dict[int, float] = {}
    for neuron_id, value in outputs.items():
        target = targets.get(neuron_id, 0.0)
        grads[neuron_id] = 2 * (value - target)
    return grads
