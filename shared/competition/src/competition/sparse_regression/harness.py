"""CLI entry point for the sparse regression competition."""

from ..openkit.harness import main
from .challenge import SparseRegression, stronger_solver

if __name__ == "__main__":
    main(SparseRegression(), stronger_solver=stronger_solver)
