"""CLI entry point for the max-cut competition."""

from ..openkit.harness import main
from .challenge import MaxCut, stronger_solver

if __name__ == "__main__":
    main(MaxCut(), stronger_solver=stronger_solver)
