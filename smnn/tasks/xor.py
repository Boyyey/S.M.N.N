from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from ..network.graph import Graph
from ..network.neuron import Neuron

Dataset = List[Tuple[Sequence[float], Sequence[float]]]


def build_graph(seed: int | None = None) -> Graph:
    if seed is not None:
        random.seed(seed)

    graph = Graph(activation="relu")
    x1 = graph.add_neuron(kind="input", name="x1")
    x2 = graph.add_neuron(kind="input", name="x2")
    y = graph.add_neuron(kind="output", name="xor_out")

    def rand_weight() -> float:
        return random.uniform(-0.2, 0.2)

    graph.add_connection(x1, y, weight=rand_weight())
    graph.add_connection(x2, y, weight=rand_weight())
    return graph


def dataset(repetitions: int = 64, noise: float = 0.0, seed: int | None = None) -> Dataset:
    if seed is not None:
        random.seed(seed + 1)

    base = [
        ((0.0, 0.0), (0.0,)),
        ((0.0, 1.0), (1.0,)),
        ((1.0, 0.0), (1.0,)),
        ((1.0, 1.0), (0.0,)),
    ]
    data: Dataset = []
    for _ in range(repetitions):
        for inputs, targets in base:
            noisy_inputs = tuple(value + random.uniform(-noise, noise) for value in inputs)
            data.append((noisy_inputs, targets))
    return data
