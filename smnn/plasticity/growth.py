from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

from ..network.connection import Connection
from ..network.graph import Graph
from ..network.neuron import Neuron
from .metrics import StructuralSnapshot


@dataclass
class GrowthConfig:
    loss_plateau_window: int = 15
    improvement_threshold: float = 1e-3
    max_neurons: int = 512
    gradient_threshold: float = 0.05


class GrowthController:
    """
    Tracks loss history and gradient health to determine when the network needs
    to insert fresh neurons.
    """

    def __init__(self, graph: Graph, config: Optional[GrowthConfig] = None) -> None:
        self.graph = graph
        self.config = config or GrowthConfig()
        self.loss_history: Deque[float] = deque(maxlen=self.config.loss_plateau_window)

    # ------------------------------------------------------------------
    # Decision logic
    # ------------------------------------------------------------------
    def record_loss(self, loss: float) -> None:
        self.loss_history.append(loss)

    def _plateaued(self) -> bool:
        if len(self.loss_history) < self.config.loss_plateau_window:
            return False
        first = self.loss_history[0]
        last = self.loss_history[-1]
        improvement = (first - last) / max(1e-8, abs(first))
        return improvement < self.config.improvement_threshold

    def should_grow(self, snapshot: StructuralSnapshot) -> bool:
        if self.graph.neuron_count() >= self.config.max_neurons:
            return False
        if not self._plateaued():
            return False
        high_grad_neurons = [
            metrics
            for metrics in snapshot.neuron_metrics.values()
            if metrics.get("delta_mag", 0.0) > self.config.gradient_threshold
        ]
        return len(high_grad_neurons) > 0

    # ------------------------------------------------------------------
    # Growth mechanics
    # ------------------------------------------------------------------
    def select_connection(self, snapshot: StructuralSnapshot) -> Optional[Connection]:
        candidate: Optional[Connection] = None
        candidate_score = -float("inf")
        for neuron in self.graph.neurons.values():
            for edge in neuron.outgoing:
                stats = snapshot.connection_metrics.get((edge.src.id, edge.dst.id), {})
                score = stats.get("grad_mag", 0.0) + stats.get("weight_mag", 0.0)
                if score > candidate_score:
                    candidate = edge
                    candidate_score = score
        return candidate

    def grow_from_snapshot(self, snapshot: StructuralSnapshot) -> Optional[Neuron]:
        edge = self.select_connection(snapshot)
        if edge is None:
            return None
        new_neuron = self.graph.split_connection(edge, bias=0.0)
        return new_neuron
