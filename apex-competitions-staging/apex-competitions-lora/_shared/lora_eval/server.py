"""The gym_v1 player server every LoRA competition in this repo runs.

Two operations, both driven by the referee:

    {"op": "status"}
        -> {"accepted": bool, "reason": str, "facts": {...}|null, "applied_modules": int}

    {"op": "generate", "mode": "adapter"|"base", "prompts": [[{role, content}, ...], ...],
     "max_new_tokens": int}
        -> {"completions": ["...", ...]}   one per prompt, in order

The server answers `/health` with `ready: false` until the base model is loaded and the
adapter has been inspected, so the referee does not start a round against a half-loaded
model and read the result as a bad adapter.

A rejected adapter does not stop the server. It serves the base model and says so in
`status`; the referee turns that into a scored zero with the rejection reason attached.
Refusing to start would be indistinguishable to the referee from a platform fault, and
the difference decides who the failure is charged to.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any

from gym_v1.player import Player, serve

from .runtime import AdapterRuntime


class LoraPlayer(Player):
    def __init__(self, max_new_tokens_cap: int = 512) -> None:
        self.runtime = AdapterRuntime(max_new_tokens_cap=max_new_tokens_cap)
        self._load_error: str | None = None
        self._loaded = threading.Event()
        # Load off the request thread so the readiness probe answers immediately with
        # ready: false rather than hanging the first HTTP connection for several minutes.
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            self.runtime.load()
        except Exception:  # noqa: BLE001
            self._load_error = traceback.format_exc(limit=3)
        finally:
            self._loaded.set()

    def is_ready(self) -> bool:
        return self._loaded.is_set() and self._load_error is None

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
        # Stateless between items: there is nothing to reset. The seed is deliberately
        # ignored — the player is never told anything about how the round was drawn.
        return None

    def act(self, observation: Any, deadline_ms: int) -> Any:
        if not isinstance(observation, dict):
            return {"completions": []}
        op = observation.get("op")

        if op == "status":
            if self._load_error is not None:
                return {"accepted": False, "reason": "base model failed to load", "facts": None}
            report = self.runtime.report
            return {
                "accepted": report.accepted,
                "reason": report.reason,
                "facts": report.facts,
                "applied_modules": report.applied_modules,
            }

        if op != "generate":
            return {"completions": []}

        prompts = observation.get("prompts")
        if not isinstance(prompts, list):
            return {"completions": []}
        clean: list[list[dict[str, str]]] = []
        for messages in prompts:
            if not isinstance(messages, list):
                clean.append([{"role": "user", "content": ""}])
                continue
            clean.append(
                [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in messages
                    if isinstance(m, dict)
                ]
                or [{"role": "user", "content": ""}]
            )

        try:
            max_new_tokens = int(observation.get("max_new_tokens", 128))
        except (TypeError, ValueError):
            max_new_tokens = 128

        try:
            completions = self.runtime.generate(
                clean,
                max_new_tokens=max_new_tokens,
                with_adapter=observation.get("mode") != "base",
            )
        except Exception:  # noqa: BLE001
            # A decode that blows up (OOM, a numerically ruined adapter producing a
            # device-side assert) returns empty completions rather than a 500. The
            # referee grades those as wrong, which is the honest outcome for an adapter
            # that cannot produce text.
            completions = [""] * len(clean)

        return {"completions": completions}


def run(port: int, max_new_tokens_cap: int = 512) -> None:
    serve(LoraPlayer(max_new_tokens_cap=max_new_tokens_cap), port=port)
