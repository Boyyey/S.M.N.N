from __future__ import annotations

import argparse
import statistics
from typing import Callable, Sequence, Tuple

from smnn.network.graph import Graph
from smnn.plasticity.growth import GrowthController, GrowthConfig
from smnn.plasticity.pruning import Pruner, PruningConfig
from smnn.tasks import xor, regression
from smnn.training.loss import mse, mse_grad
from smnn.training.optimizer import SGDConfig, SGDOptimizer
from smnn.training.trainer import Trainer, TrainerConfig
from smnn.viz.topology_viewer import ConsoleTopologyLogger


TaskFactory = Callable[[argparse.Namespace], Tuple[Graph, Sequence[Tuple[Sequence[float], Sequence[float]]]]]


def xor_factory(args: argparse.Namespace):
    graph = xor.build_graph(seed=args.seed)
    data = xor.dataset(repetitions=args.repetitions, noise=args.noise, seed=args.seed)
    return graph, data


def regression_factory(args: argparse.Namespace):
    graph = regression.build_graph(seed=args.seed)
    data = regression.dataset(samples=args.samples, noise=args.noise, seed=args.seed)
    return graph, data


TASKS: dict[str, TaskFactory] = {
    "xor": xor_factory,
    "regression": regression_factory,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SMNN self-modifying neural network demo")
    parser.add_argument("--task", choices=TASKS.keys(), default="xor")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--repetitions", type=int, default=64, help="samples per XOR quadrant")
    parser.add_argument("--samples", type=int, default=256, help="samples for regression")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--report-interval", type=int, default=10)
    parser.add_argument("--growth-interval", type=int, default=5)
    parser.add_argument("--prune-interval", type=int, default=5)
    parser.add_argument("--max-neurons", type=int, default=128)
    parser.add_argument("--min-neurons", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph, dataset = TASKS[args.task](args)

    optimizer = SGDOptimizer(graph, SGDConfig(lr=args.lr))
    trainer = Trainer(
        graph,
        optimizer,
        mse,
        mse_grad,
        config=TrainerConfig(
            epochs=args.epochs,
            report_interval=args.report_interval,
            growth_check_interval=args.growth_interval,
            prune_check_interval=args.prune_interval,
        ),
        growth_controller=GrowthController(
            graph,
            GrowthConfig(max_neurons=args.max_neurons),
        ),
        pruner=Pruner(
            graph,
            PruningConfig(min_neurons=args.min_neurons),
        ),
        visualizer=ConsoleTopologyLogger(),
    )

    stats = trainer.train(dataset)
    print("\n=== Training complete ===")
    print(graph.summary())
    if stats.losses:
        trailing = stats.losses[-10:]
        print(f"Final loss: {stats.losses[-1]:.4f}")
        print(f"Avg last-10 loss: {statistics.mean(trailing):.4f}")


if __name__ == "__main__":
    main()
