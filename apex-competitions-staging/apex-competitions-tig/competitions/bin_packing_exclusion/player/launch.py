"""bin_packing_exclusion gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, behind the gym_v1 HTTP API, and the referee drives it.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - This server exposes /health, /reset and /act. The referee calls /act once per task with
    the instance as the observation; the action is a list of bin indices, one per item.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from gym_v1.player import Player, serve

SUBMISSION_PATH = Path("/app/submission.py")


def _load_submission():
    spec = importlib.util.spec_from_file_location("submission", SUBMISSION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class BinPackingPlayer(Player):
    def __init__(self) -> None:
        self._solve = getattr(_load_submission(), "solve", None)
        if not callable(self._solve):
            raise RuntimeError("submission.py must define a callable `solve(observation)`")

    def reset(self, observation: Any = None, config: Any = None) -> None:
        return None

    def act(self, observation: Any) -> Any:
        result = self._solve(observation)
        # Normalise numpy output so the response is JSON-serialisable without the
        # submission needing to know that.
        if hasattr(result, "tolist"):
            result = result.tolist()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(BinPackingPlayer(), port=args.port)
