"""CLI entry point for the capacitated vehicle routing competition."""

from ..openkit.harness import main
from .challenge import CapacitatedVehicleRouting, stronger_solver

if __name__ == "__main__":
    main(CapacitatedVehicleRouting(), stronger_solver=stronger_solver)
