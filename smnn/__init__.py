"""
SMNN package initialization.

This module exposes high-level entry points so consumers can access the
core graph engine, plasticity routines, and training helpers without digging
through internal folders.
"""

from . import core, network, plasticity, training, tasks, viz

__all__ = ["core", "network", "plasticity", "training", "tasks", "viz"]
