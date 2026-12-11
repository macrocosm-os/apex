"""CLI entry point for the Keller-graph competition."""

from ..openkit.harness import main
from .challenge import KellerGraph, stronger_solver

if __name__ == "__main__":
    main(KellerGraph(), stronger_solver=stronger_solver)
