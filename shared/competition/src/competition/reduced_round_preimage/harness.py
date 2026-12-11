"""CLI entry point for the reduced-round preimage competition."""

from ..openkit.harness import main
from .challenge import ReducedRoundPreimage, stronger_solver

if __name__ == "__main__":
    main(ReducedRoundPreimage(), stronger_solver=stronger_solver)
