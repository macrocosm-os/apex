"""CLI entry point for the vector search competition."""

from ..openkit.harness import main
from .challenge import VectorSearch, stronger_solver

if __name__ == "__main__":
    main(VectorSearch(), stronger_solver=stronger_solver)
