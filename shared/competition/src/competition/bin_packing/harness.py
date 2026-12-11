"""CLI entry point for the bin packing with conflicts competition."""

from ..openkit.harness import main
from .challenge import BinPacking, stronger_solver

if __name__ == "__main__":
    main(BinPacking(), stronger_solver=stronger_solver)
