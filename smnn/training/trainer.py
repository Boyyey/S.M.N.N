from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..network.graph import Graph
from ..plasticity.growth import GrowthController
from ..plasticity.metrics import StructuralSnapshot, refresh_metrics
from ..plasticity.pruning import Pruner
from ..viz.topology_viewer import TopologyLogger, NullTopologyLogger

LossFn = Callable[[Sequence[float], Sequence[float]], float]
LossGradFn = Callable[[Dict[int, float], Dict[int, float]], Dict[int, float]]
Dataset = Sequence[Tuple[Sequence[float], Sequence[float]]]


@dataclass
class TrainerConfig:
    epochs: int = 200
    shuffle_each_epoch: bool = True
    report_interval: int = 10
    growth_check_interval: int = 5
    prune_check_interval: int = 5


@dataclass
class TrainStats:
    losses: List[float] = field(default_factory=list)


class Trainer:
    def __init__(
        self,
        graph: Graph,
        optimizer,
        loss_fn: LossFn,
        loss_grad_fn: LossGradFn,
        *,
        config: Optional[TrainerConfig] = None,
        growth_controller: Optional[GrowthController] = None,
        pruner: Optional[Pruner] = None,
        visualizer: Optional[TopologyLogger] = None,
    ) -> None:
        self.graph = graph
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loss_grad_fn = loss_grad_fn
        self.config = config or TrainerConfig()
        self.growth_controller = growth_controller
        self.pruner = pruner
        self.visualizer = visualizer or NullTopologyLogger()
        self.iteration = 0

        if self.pruner:
            self.pruner.register_activity()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self, dataset: Dataset) -> TrainStats:
        data = list(dataset)
        stats = TrainStats()

        for epoch in range(1, self.config.epochs + 1):
            if self.config.shuffle_each_epoch:
                random.shuffle(data)

            epoch_loss = 0.0
            for inputs, targets in data:
                loss = self._train_step(inputs, targets)
                epoch_loss += loss
                stats.losses.append(loss)
            epoch_loss /= max(1, len(data))

            if epoch % self.config.report_interval == 0 or epoch == 1:
                self.visualizer.log_epoch(epoch, epoch_loss, self.graph)

        return stats

    def _train_step(self, inputs: Sequence[float], targets: Sequence[float]) -> float:
        self.iteration += 1
        input_map = self.graph.assign_inputs(inputs)
        self.graph.forward(input_map)

        output_values = [self.graph.neurons[nid].activation for nid in self.graph.outputs]
        target_values = list(targets)
        loss = self.loss_fn(output_values, target_values)

        target_map = {nid: target for nid, target in zip(self.graph.outputs, target_values)}
        output_map = {nid: self.graph.neurons[nid].activation for nid in self.graph.outputs}
        gradients = self.loss_grad_fn(output_map, target_map)
        self.graph.backward(gradients)
        self.optimizer.step()

        if self.growth_controller:
            self.growth_controller.record_loss(loss)

        snapshot = refresh_metrics(self.graph)
        self._maybe_grow(snapshot)
        self._maybe_prune(snapshot)

        return loss

    def _maybe_grow(self, snapshot: StructuralSnapshot) -> None:
        if not self.growth_controller:
            return
        if self.iteration % self.config.growth_check_interval != 0:
            return
        if self.growth_controller.should_grow(snapshot):
            new_neuron = self.growth_controller.grow_from_snapshot(snapshot)
            if new_neuron:
                self.visualizer.log_event("growth", self.graph, detail=f"neuron#{new_neuron.id}")
                if self.pruner:
                    self.pruner.register_activity()

    def _maybe_prune(self, snapshot: StructuralSnapshot) -> None:
        if not self.pruner:
            return
        self.pruner.tick()
        if self.iteration % self.config.prune_check_interval != 0:
            return
        candidate = self.pruner.should_prune(snapshot)
        if candidate:
            self.pruner.prune(candidate)
            self.visualizer.log_event("prune", self.graph, detail=f"neuron#{candidate.id}")
