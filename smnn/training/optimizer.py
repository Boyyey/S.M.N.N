from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..network.graph import Graph
from ..network.connection import Connection
from ..network.neuron import Neuron


@dataclass
class SGDConfig:
    lr: float = 0.05
    weight_decay: float = 0.0


class SGDOptimizer:
    """
    Lightweight optimizer that updates connection weights and neuron biases
    using gradients computed by Graph.backward.
    """

    def __init__(self, graph: Graph, config: Optional[SGDConfig] = None) -> None:
        self.graph = graph
        self.config = config or SGDConfig()

    def step(self) -> None:
        lr = self.config.lr
        wd = self.config.weight_decay
        for neuron in self.graph.neurons.values():
            grad = neuron.bias_grad + wd * neuron.bias
            neuron.bias -= lr * grad
        for neuron in self.graph.neurons.values():
            for edge in neuron.outgoing:
                if edge.frozen:
                    continue
                grad = edge.grad + wd * edge.weight
                edge.weight -= lr * grad
