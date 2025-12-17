from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Protocol

from ..network.graph import Graph


class TopologyLogger(Protocol):
    def log_epoch(self, epoch: int, loss: float, graph: Graph) -> None: ...

    def log_event(self, event: str, graph: Graph, detail: str | None = None) -> None: ...


@dataclass
class NullTopologyLogger:
    def log_epoch(self, epoch: int, loss: float, graph: Graph) -> None:
        pass

    def log_event(self, event: str, graph: Graph, detail: str | None = None) -> None:
        pass


@dataclass
class ConsoleTopologyLogger:
    history_limit: int = 5
    recent_losses: List[float] = None

    def __post_init__(self) -> None:
        if self.recent_losses is None:
            self.recent_losses = []

    def log_epoch(self, epoch: int, loss: float, graph: Graph) -> None:
        self.recent_losses.append(loss)
        if len(self.recent_losses) > self.history_limit:
            self.recent_losses.pop(0)
        summary = {
            "epoch": epoch,
            "loss": round(loss, 4),
            "neurons": graph.neuron_count(),
            "connections": graph.connection_count(),
        }
        print(f"[epoch] {json.dumps(summary)}")

    def log_event(self, event: str, graph: Graph, detail: str | None = None) -> None:
        payload = {
            "event": event,
            "detail": detail,
            "neurons": graph.neuron_count(),
            "connections": graph.connection_count(),
        }
        print(f"[event] {json.dumps(payload)}")
