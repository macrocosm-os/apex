"""CLI entry point for the fast matrix multiplication competition."""

from ..openkit.harness import main
from .challenge import FastMatrixMultiplication, stronger_solver

if __name__ == "__main__":
    main(FastMatrixMultiplication(), stronger_solver=stronger_solver)
