"""CLI entry point for the circle-packing competition."""

from ..openkit.harness import main
from .challenge import CirclePacking, stronger_solver

if __name__ == "__main__":
    main(CirclePacking(), stronger_solver=stronger_solver)
