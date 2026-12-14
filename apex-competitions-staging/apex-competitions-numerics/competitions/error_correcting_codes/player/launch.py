"""error_correcting_codes gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, behind the gym_v1 HTTP API; the referee sandbox drives and
scores it over the per-job network.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - This server exposes /health, /reset and /act. The referee calls /act once per task
    with the instance as the observation; the action is a mapping of the generator matrix and the distance claimed for it.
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


def _jsonable(value: Any) -> Any:
    """Make a submission's return value JSON-serialisable without it having to care.

    numpy arrays and scalars are converted, mappings and sequences are walked. Anything
    else is handed back untouched: the referee validates the shape it gets and rejects
    what it cannot read, so this never has to decide what is legal.
    """
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class SubmissionPlayer(Player):
    def __init__(self) -> None:
        self._solve = getattr(_load_submission(), "solve", None)
        if not callable(self._solve):
            raise RuntimeError("submission.py must define a callable `solve(observation)`")

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
        return None

    def act(self, observation: Any, deadline_ms: int) -> Any:
        return _jsonable(self._solve(observation))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(SubmissionPlayer(), port=args.port)
