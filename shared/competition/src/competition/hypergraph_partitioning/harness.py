"""CLI entry point for the hypergraph partitioning competition."""

from ..openkit.harness import main
from .challenge import HypergraphPartitioning, stronger_solver

if __name__ == "__main__":
    main(HypergraphPartitioning(), stronger_solver=stronger_solver)
