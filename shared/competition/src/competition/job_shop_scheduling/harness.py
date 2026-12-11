"""CLI entry point for the flexible job shop scheduling competition."""

from ..openkit.harness import main
from .challenge import JobShopScheduling, stronger_solver

if __name__ == "__main__":
    main(JobShopScheduling(), stronger_solver=stronger_solver)
