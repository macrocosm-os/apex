"""CLI entry point for the lattice reduction competition."""

from ..openkit.harness import main
from .challenge import LatticeReduction, stronger_solver

if __name__ == "__main__":
    main(LatticeReduction(), stronger_solver=stronger_solver)
