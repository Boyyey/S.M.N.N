from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Connection:
    """
    Directed weighted edge between two neurons.
    """

    src: "Neuron"
    dst: "Neuron"
    weight: float
    grad: float = 0.0
    frozen: bool = False
    metrics: Dict[str, float] = field(default_factory=dict)

    def zero_grad(self) -> None:
        self.grad = 0.0

    def update_metric(self, name: str, value: float, alpha: float = 0.1) -> None:
        prev = self.metrics.get(name, value)
        self.metrics[name] = (1 - alpha) * prev + alpha * value


from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .neuron import Neuron as Neuron
