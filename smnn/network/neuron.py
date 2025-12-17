from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Neuron:
    """
    Primitive computational unit in the SMNN graph.

    Neurons do not belong to layers; they only know about incoming/outgoing
    connections and carry activations, gradients, and structural metrics.
    """

    id: int
    name: str | None = None
    bias: float = 0.0
    activation: float = 0.0
    pre_activation: float = 0.0
    activation_grad: float = 0.0  # dL/dactivation
    delta: float = 0.0  # dL/dz
    bias_grad: float = 0.0
    incoming: List["Connection"] = field(default_factory=list)
    outgoing: List["Connection"] = field(default_factory=list)
    kind: str = "hidden"  # input, hidden, output

    # Structural metrics updated by the plasticity subsystem
    metrics: Dict[str, float] = field(default_factory=dict)

    def reset_state(self) -> None:
        self.activation = 0.0
        self.pre_activation = 0.0
        self.activation_grad = 0.0
        self.delta = 0.0
        self.bias_grad = 0.0

    def zero_grad(self) -> None:
        self.activation_grad = 0.0
        self.delta = 0.0
        self.bias_grad = 0.0

    def update_metric(self, name: str, value: float, alpha: float = 0.1) -> None:
        prev = self.metrics.get(name, value)
        self.metrics[name] = (1 - alpha) * prev + alpha * value


from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .connection import Connection as Connection
