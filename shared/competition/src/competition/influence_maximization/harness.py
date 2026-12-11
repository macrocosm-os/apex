"""CLI entry point for the influence maximisation competition."""

from ..openkit.harness import main
from .challenge import InfluenceMaximization, stronger_solver

if __name__ == "__main__":
    main(InfluenceMaximization(), stronger_solver=stronger_solver)
