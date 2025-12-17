from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

from ..network.graph import Graph
from ..network.neuron import Neuron
from ..network.connection import Connection


@dataclass
class StructuralSnapshot:
    neuron_metrics: Dict[int, Dict[str, float]]
    connection_metrics: Dict[Tuple[int, int], Dict[str, float]]


def update_neuron_usage(neuron: Neuron, decay: float = 0.1) -> None:
    neuron.update_metric("avg_activation", abs(neuron.activation), alpha=decay)
    neuron.update_metric("activation_var", neuron.activation ** 2, alpha=decay)
    neuron.update_metric("delta_mag", abs(neuron.delta), alpha=decay)
    neuron.update_metric("bias_grad", abs(neuron.bias_grad), alpha=decay)


def update_connection_usage(edge: Connection, decay: float = 0.1) -> None:
    edge.update_metric("weight_mag", abs(edge.weight), alpha=decay)
    edge.update_metric("grad_mag", abs(edge.grad), alpha=decay)


def collect_metrics(graph: Graph) -> StructuralSnapshot:
    neuron_metrics = {nid: dict(neuron.metrics) for nid, neuron in graph.neurons.items()}
    connection_metrics = {}
    for neuron in graph.neurons.values():
        for edge in neuron.outgoing:
            connection_metrics[(edge.src.id, edge.dst.id)] = dict(edge.metrics)
    return StructuralSnapshot(neuron_metrics=neuron_metrics, connection_metrics=connection_metrics)


def refresh_metrics(graph: Graph) -> StructuralSnapshot:
    for neuron in graph.neurons.values():
        update_neuron_usage(neuron)
        for edge in neuron.outgoing:
            update_connection_usage(edge)
    return collect_metrics(graph)
