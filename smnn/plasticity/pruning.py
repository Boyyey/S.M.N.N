from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..network.graph import Graph
from ..network.neuron import Neuron
from .metrics import StructuralSnapshot


@dataclass
class PruningConfig:
    utility_threshold: float = 1e-3
    patience: int = 20
    min_neurons: int = 6
    rewire: bool = True


class Pruner:
    def __init__(self, graph: Graph, config: Optional[PruningConfig] = None) -> None:
        self.graph = graph
        self.config = config or PruningConfig()
        self._cooldowns: dict[int, int] = {}

    def register_activity(self) -> None:
        for neuron in self.graph.neurons.values():
            self._cooldowns.setdefault(neuron.id, 0)

    def tick(self) -> None:
        for nid in list(self._cooldowns.keys()):
            self._cooldowns[nid] = max(0, self._cooldowns[nid] - 1)

    def should_prune(self, snapshot: StructuralSnapshot) -> Optional[Neuron]:
        if self.graph.neuron_count() <= self.config.min_neurons:
            return None

        candidate: Optional[Neuron] = None
        lowest_util = float("inf")

        for neuron_id, metrics in snapshot.neuron_metrics.items():
            neuron = self.graph.neurons.get(neuron_id)
            if neuron is None or neuron.kind in {"input", "output"}:
                continue
            utility = metrics.get("delta_mag", 0.0)
            inactivity = metrics.get("avg_activation", 0.0)
            combined = utility + 0.1 * inactivity
            if combined < lowest_util and self._cooldowns.get(neuron_id, 0) == 0:
                lowest_util = combined
                candidate = neuron

        if candidate is None:
            return None
        if lowest_util > self.config.utility_threshold:
            return None
        return candidate

    def prune(self, neuron: Neuron) -> None:
        self.graph.prune_neuron(neuron, rewire=self.config.rewire)
        self._cooldowns.pop(neuron.id, None)
