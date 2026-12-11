"""CLI entry point for the quantum circuit compilation competition."""

from ..openkit.harness import main
from .challenge import QuantumCircuitCompilation, stronger_solver

if __name__ == "__main__":
    main(QuantumCircuitCompilation(), stronger_solver=stronger_solver)
