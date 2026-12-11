"""CLI entry point for the graph colouring competition."""

from ..openkit.harness import main
from .challenge import GraphColouring, stronger_solver

if __name__ == "__main__":
    main(GraphColouring(), stronger_solver=stronger_solver)
