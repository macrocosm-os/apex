"""CLI entry point for the maximum satisfiability competition."""

from ..openkit.harness import main
from .challenge import MaximumSatisfiability, stronger_solver

if __name__ == "__main__":
    main(MaximumSatisfiability(), stronger_solver=stronger_solver)
