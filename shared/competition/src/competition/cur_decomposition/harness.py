"""CLI entry point for the CUR decomposition competition."""

from ..openkit.harness import main
from .challenge import CURDecomposition, stronger_solver

if __name__ == "__main__":
    main(CURDecomposition(), stronger_solver=stronger_solver)
