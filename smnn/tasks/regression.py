from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

from ..network.graph import Graph

Dataset = List[Tuple[Sequence[float], Sequence[float]]]


def build_graph(seed: int | None = None) -> Graph:
    if seed is not None:
        random.seed(seed + 10)

    graph = Graph(activation="tanh")
    x = graph.add_neuron(kind="input", name="x")
    y = graph.add_neuron(kind="output", name="y")

    def rand_weight() -> float:
        return random.uniform(-0.5, 0.5)

    graph.add_connection(x, y, weight=rand_weight())
    return graph


def dataset(samples: int = 256, noise: float = 0.02, seed: int | None = None) -> Dataset:
    if seed is not None:
        random.seed(seed + 20)

    data: Dataset = []
    for _ in range(samples):
        x = random.uniform(-1.0, 1.0)
        target = math.sin(3 * x) + 0.3 * x
        noisy_target = target + random.uniform(-noise, noise)
        data.append(((x,), (noisy_target,)))
    return data
