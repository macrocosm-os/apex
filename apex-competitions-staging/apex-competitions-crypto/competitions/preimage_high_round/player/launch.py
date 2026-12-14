"""preimage_high_round gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, isolated behind the gym_v1 HTTP API; the referee sandbox
drives and scores it. The submission never shares a sandbox with the scorer, so the only
thing it ever sees about a task is the observation it was handed.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - This server exposes /health, /reset and /act. The referee calls /act once per task with
    the public instance as the observation; the action is the list of candidate messages,
    one per target.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from gym_v1.player import Player, serve

DEFAULT_SUBMISSION_PATH = Path("/app/submission.py")


def _load_submission(path: Path = DEFAULT_SUBMISSION_PATH):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class PreimagePlayer(Player):
    def __init__(self, submission_path: Path = DEFAULT_SUBMISSION_PATH) -> None:
        self._solve = getattr(_load_submission(submission_path), "solve", None)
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
    # Only the local two-process harness passes this; the platform always writes the
    # submission to target_path and the default is what the spec's command uses.
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION_PATH)
    args = parser.parse_args()
    serve(PreimagePlayer(args.submission), port=args.port)
