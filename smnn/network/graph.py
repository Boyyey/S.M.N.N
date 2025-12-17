from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

from ..core import math as core_math
from .connection import Connection
from .neuron import Neuron


ActivationFn = Callable[[float], float]
ActivationDeriv = Callable[[float], float]


@dataclass
class Graph:
    """
    Directed acyclic network of neurons and connections.

    The graph maintains input/output neuron sets, supports forward propagation
    via topological order, and computes gradients that the training loop and
    plasticity modules can leverage. Structural mutations (growth, pruning,
    rewiring) also operate through this class.
    """

    activation: str = "relu"
    neurons: Dict[int, Neuron] = field(default_factory=dict)
    inputs: List[int] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)
    next_neuron_id: int = 0

    def activation_pair(self) -> tuple[ActivationFn, ActivationDeriv]:
        if self.activation not in core_math.ACTIVATIONS:
            raise ValueError(f"Unknown activation '{self.activation}'")
        return core_math.ACTIVATIONS[self.activation]

    def add_neuron(
        self, *, kind: str = "hidden", bias: float = 0.0, name: str | None = None
    ) -> Neuron:
        neuron = Neuron(id=self.next_neuron_id, name=name, bias=bias, kind=kind)
        self.neurons[neuron.id] = neuron
        self.next_neuron_id += 1
        if kind == "input":
            self.inputs.append(neuron.id)
        elif kind == "output":
            self.outputs.append(neuron.id)
        return neuron

    def add_connection(self, src: Neuron, dst: Neuron, weight: float, frozen: bool = False) -> Connection:
        connection = Connection(src=src, dst=dst, weight=weight, frozen=frozen)
        src.outgoing.append(connection)
        dst.incoming.append(connection)
        return connection

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------
    def topological_order(self) -> List[Neuron]:
        indegree: Dict[int, int] = {nid: len(neuron.incoming) for nid, neuron in self.neurons.items()}
        queue: List[int] = [nid for nid, deg in indegree.items() if deg == 0]
        order: List[Neuron] = []

        while queue:
            nid = queue.pop(0)
            neuron = self.neurons[nid]
            order.append(neuron)
            for edge in neuron.outgoing:
                indegree[edge.dst.id] -= 1
                if indegree[edge.dst.id] == 0:
                    queue.append(edge.dst.id)

        if len(order) != len(self.neurons):
            raise RuntimeError("Graph contains cycles; SMNN requires a DAG.")
        return order

    def forward(self, inputs: Dict[int, float]) -> None:
        fn, _ = self.activation_pair()
        for neuron in self.neurons.values():
            neuron.reset_state()

        for neuron_id, value in inputs.items():
            neuron = self.neurons[neuron_id]
            neuron.activation = value

        topo = self.topological_order()
        for neuron in topo:
            if neuron.kind == "input":
                continue
            total = neuron.bias
            for edge in neuron.incoming:
                total += edge.weight * edge.src.activation
            neuron.pre_activation = total
            neuron.activation = fn(total)

    def backward(self, loss_gradients: Dict[int, float]) -> None:
        _, dfn = self.activation_pair()
        for neuron in self.neurons.values():
            neuron.zero_grad()
            for edge in neuron.incoming:
                edge.zero_grad()

        for neuron_id, grad in loss_gradients.items():
            self.neurons[neuron_id].activation_grad = grad

        topo = self.topological_order()[::-1]
        for neuron in topo:
            if neuron.kind == "output":
                neuron.delta = neuron.activation_grad * dfn(neuron.pre_activation)
            else:
                downstream = sum(edge.weight * edge.dst.delta for edge in neuron.outgoing)
                neuron.delta = downstream * dfn(neuron.pre_activation)
            neuron.bias_grad += neuron.delta
            for edge in neuron.incoming:
                edge.grad += edge.src.activation * neuron.delta

    # ------------------------------------------------------------------
    # Mutation helpers (growth/pruning will use these)
    # ------------------------------------------------------------------
    def split_connection(self, edge: Connection, *, bias: float = 0.0) -> Neuron:
        """
        Inserts a neuron between edge.src and edge.dst, preserving function.
        """
        new_neuron = self.add_neuron(kind="hidden", bias=bias)
        weight_in, weight_out = 1.0, edge.weight

        # Remove old edge references
        edge.src.outgoing.remove(edge)
        edge.dst.incoming.remove(edge)

        self.add_connection(edge.src, new_neuron, weight=weight_in)
        self.add_connection(new_neuron, edge.dst, weight=weight_out)
        return new_neuron

    def prune_neuron(self, neuron: Neuron, *, rewire: bool = False) -> None:
        if neuron.kind in {"input", "output"}:
            raise ValueError("Cannot prune input/output neurons directly")

        parents = [edge.src for edge in neuron.incoming]
        children = [edge.dst for edge in neuron.outgoing]

        for edge in neuron.incoming:
            edge.src.outgoing.remove(edge)
        for edge in neuron.outgoing:
            edge.dst.incoming.remove(edge)

        if rewire:
            for parent in parents:
                for child in children:
                    self.add_connection(parent, child, weight=0.0)

        del self.neurons[neuron.id]

    def remove_connection(self, edge: Connection) -> None:
        edge.src.outgoing.remove(edge)
        edge.dst.incoming.remove(edge)

    def add_connection_if_absent(self, src: Neuron, dst: Neuron, weight: float = 0.0) -> Connection:
        for edge in src.outgoing:
            if edge.dst is dst:
                return edge
        return self.add_connection(src, dst, weight)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def assign_inputs(self, values: Sequence[float]) -> Dict[int, float]:
        if len(values) != len(self.inputs):
            raise ValueError("Input vector size mismatch")
        return {neuron_id: value for neuron_id, value in zip(self.inputs, values)}

    def collect_outputs(self) -> Dict[int, float]:
        return {nid: self.neurons[nid].activation for nid in self.outputs}

    def neuron_count(self) -> int:
        return len(self.neurons)

    def connection_count(self) -> int:
        return sum(len(neuron.outgoing) for neuron in self.neurons.values())

    def summary(self) -> str:
        return (
            f"Graph(neurons={self.neuron_count()}, connections={self.connection_count()}, "
            f"inputs={len(self.inputs)}, outputs={len(self.outputs)})"
        )
