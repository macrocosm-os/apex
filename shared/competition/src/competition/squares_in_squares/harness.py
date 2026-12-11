"""CLI entry point for the squares-in-squares competition."""

from ..openkit.harness import main
from .challenge import SquaresInSquares, stronger_solver

if __name__ == "__main__":
    main(SquaresInSquares(), stronger_solver=stronger_solver)
