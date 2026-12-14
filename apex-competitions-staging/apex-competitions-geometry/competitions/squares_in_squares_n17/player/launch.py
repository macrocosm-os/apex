"""squares_in_squares_n17 gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, isolated behind the gym_v1 HTTP API; the referee sandbox
drives and scores it. The submission never shares a process, a sandbox or a filesystem
with the scorer, so the only thing it ever sees about the problem is the observation it
was handed.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - This server exposes /health, /reset and /act. The referee calls /act once per task
    with the problem's parameters as the observation; the action is the solution.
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


class SubmissionPlayer(Player):
    def __init__(self) -> None:
        self._solve = getattr(_load_submission(), "solve", None)
        if not callable(self._solve):
            raise RuntimeError("submission.py must define a callable `solve(observation)`")

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
        # Nothing to carry between tasks: every /act is self-contained. The signature
        # matches gym_v1.player's /reset handler exactly, so a platform that does call
        # /reset gets a 204 rather than a 500.
        return None

    def act(self, observation: Any, deadline_ms: int) -> Any:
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
    serve(SubmissionPlayer(), port=args.port)
