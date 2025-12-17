# SMNN — Self-Modifying Neural Network

SMNN is a frontier-level exploration of neural networks whose *structure* is a learnable state.  
Neurons appear, disappear, and rewire based on internal health metrics, blending ideas from
backpropagation, evolutionary pressure, and homeostasis.

- **Graph-native engine**: forward/backward passes operate on DAGs of individual neurons.
- **Plasticity loop**: growth, pruning, and rewiring decisions are triggered by live metrics.
- **Visualization hooks**: every structural mutation is streamed to the console (or a future UI).

---

## Why it matters

Traditional networks freeze their architecture and only adapt weights. SMNN treats topology as a
first-class citizen:

1. **Neurons can split hot connections** to relieve representational stress.
2. **Dead or redundant units are pruned** to avoid runaway complexity.
3. **Rewiring hooks (coming next)** allow emergent subcircuits when correlated neurons need shortcuts.

The result is a continuously adapting organism whose “body” reshapes itself while it learns.

---

## Repository layout

```
smnn/
  core/        tensor + autograd backbone
  network/     neuron + connection primitives, graph traversal
  plasticity/  growth, pruning, rewiring policies + metrics
  training/    loss functions, optimizers, trainer loop
  tasks/       showcase datasets (XOR, regression, more to come)
  viz/         live topology logger / future viewer
main.py        CLI entrypoint
```

---

## Getting started

### 1. Environment

SMNN is pure Python (3.11+ recommended) and currently only requires NumPy:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install numpy
```

### 2. Run a demo

```bash
python main.py --task xor
```

You’ll see log streams such as:

```
[event] {"event": "growth", "detail": "neuron#47", "neurons": 45, "connections": 44}
[event] {"event": "prune", "detail": "neuron#47", "neurons": 44, "connections": 43}
[epoch] {"epoch": 50, "loss": 0.4217, "neurons": 44, "connections": 43}
```

- `growth` events insert neurons by splitting high-stress connections.
- `prune` events remove low-utility neurons and optionally rewire parents → children.
- `epoch` entries summarize loss and topology size, giving a pulse on structural health.

Try additional tasks:

```bash
python main.py --task regression --epochs 200 --noise 0.02
```

---

## CLI cheatsheet

| Flag | Description | Default |
|------|-------------|---------|
| `--task {xor,regression}` | Selects dataset + starter graph | `xor` |
| `--epochs N` | Training epochs | `150` |
| `--lr LR` | SGD learning rate | `0.05` |
| `--growth-interval N` | Steps between growth checks | `5` |
| `--prune-interval N` | Steps between pruning checks | `5` |
| `--max-neurons` / `--min-neurons` | Structural bounds | `128` / `8` |

More flags (noise level, repetitions, samples) are documented via `python main.py --help`.

---

## Roadmap

1. **Core graph engine ✅** — tensor primitives, DAG execution, gradients.
2. **Plasticity layer ✅** — growth and pruning orchestrated by live metrics.
3. **Training stack ✅** — optimizers, trainer, XOR + regression demos.
4. **Visualization 🚧** — richer topology viewer (NetworkX + VisPy) and rewiring policies.
5. **Task escalations 🚧** — MNIST subset, continual-learning benchmarks, curriculum tooling.

---

## License

MIT License © 2025 AmirHosseinRasti
