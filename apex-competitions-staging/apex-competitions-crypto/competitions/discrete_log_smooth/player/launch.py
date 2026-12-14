"""discrete_log_smooth gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner submission runs here, isolated behind the gym_v1 HTTP API; the referee sandbox
owns the group and drives the submission. The submission never shares a sandbox with the
oracle, so the only thing it ever learns about a group is the handles the referee sent back.

Contract:
  - The platform writes the submission to target_path (/app/submission.py).
  - The submission defines `act(observation, memory) -> dict`.
      * `observation` is the referee's step payload (see submission.py for the fields).
      * `memory` is a plain dict this server carries across the steps of ONE task and
        clears whenever `observation["step"] == 0`. Keep your tables and walk state there.
      * The returned dict may carry `"ops"` (a batch of oracle operations) and/or
        `"answer"` (the claimed logarithm). Returning an answer ends the task.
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


def _plain(value: Any) -> Any:
    """Make numpy scalars and arrays JSON-serialisable without the submission caring."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class DiscreteLogPlayer(Player):
    def __init__(self, submission_path: Path = DEFAULT_SUBMISSION_PATH) -> None:
        self._act = getattr(_load_submission(submission_path), "act", None)
        if not callable(self._act):
            raise RuntimeError("submission.py must define a callable `act(observation, memory)`")
        self._memory: dict[str, Any] = {}

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
        self._memory = {}

    def act(self, observation: Any, deadline_ms: int) -> Any:
        if isinstance(observation, dict) and observation.get("step") == 0:
            self._memory = {}
        return _plain(self._act(observation, self._memory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    # Only the local two-process harness passes this; the platform always writes the
    # submission to target_path and the default is what the spec's command uses.
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION_PATH)
    args = parser.parse_args()
    serve(DiscreteLogPlayer(args.submission), port=args.port)
