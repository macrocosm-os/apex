"""CLI entry point for the error-correcting codes competition."""

from ..openkit.harness import main
from .challenge import ErrorCorrectingCodes, stronger_solver

if __name__ == "__main__":
    main(ErrorCorrectingCodes(), stronger_solver=stronger_solver)
