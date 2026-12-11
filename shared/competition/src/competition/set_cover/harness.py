"""CLI entry point for the minimum weight set cover competition."""

from ..openkit.harness import main
from .challenge import SetCover, stronger_solver

if __name__ == "__main__":
    main(SetCover(), stronger_solver=stronger_solver)
