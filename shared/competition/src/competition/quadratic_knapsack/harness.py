"""CLI entry point for the quadratic knapsack competition."""

from ..openkit.harness import main
from .challenge import QuadraticKnapsack, stronger_solver

if __name__ == "__main__":
    main(QuadraticKnapsack(), stronger_solver=stronger_solver)
