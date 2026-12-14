"""job_shop_scheduling gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, isolated behind the gym_v1 HTTP API; the referee sandbox
drives and scores it. The submission never shares a sandbox with the scorer: the instance
handed to it in the observation is the only thing it ever sees of the round.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - This server exposes /health, /reset and /act. The referee calls /act once per task with
    the instance as the observation; the action is one [machine, start_time] pair per operation, in operation order.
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


class SchedulingPlayer(Player):
    def __init__(self) -> None:
        self._solve = getattr(_load_submission(), "solve", None)
        if not callable(self._solve):
            raise RuntimeError("submission.py must define a callable `solve(observation)`")

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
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
    serve(SchedulingPlayer(), port=args.port)
