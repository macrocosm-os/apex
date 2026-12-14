"""A scripted stand-in for the player sandbox, so the referee can be tested on CPU.

There is no GPU here and there is no way to run a real 4B model, so nothing in this file
measures model behaviour and no number produced with it says anything about how well a
real adapter would do. What it does test, for real, is everything between the player's
reply and the score: the batching, the failure containment, the per-family aggregation,
the minimum-across-families rule, the retention gate, the Pareto gate, and the fact that
no malformed reply can crash the referee.

The scripted player is told, per family and per mode, what fraction of items to answer
correctly. It looks the correct answer up from the generators, which is only possible
inside the referee image and only in this test.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from lora_referee.retention import _BANK  # test-only: the control set the gate uses


def _user_text(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


class ScriptedPlayer:
    """Answers /act the way a player sandbox would, on a script.

    `rates` maps (family or "retention") -> {"adapter": float, "base": float}: the
    fraction of that family's items answered correctly in that mode. Items are answered
    correctly deterministically by position, so a run is reproducible.
    """

    def __init__(
        self,
        answers: dict[str, str],
        rates: dict[str, dict[str, float]],
        family_of: dict[str, str],
        status: dict[str, Any] | None = None,
        misbehave: str | None = None,
    ) -> None:
        self.answers = answers
        self.rates = rates
        self.family_of = family_of
        self.status_payload = status or {
            "accepted": True,
            "reason": "accepted",
            "facts": {
                "base_model": "Qwen/Qwen3-4B",
                "rank": 32,
                "num_layers_touched": 36,
                "target_modules": ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"],
                "total_parameters": 66_060_288,
                "size_bytes": 132_120_576,
            },
            "applied_modules": 252,
        }
        self.misbehave = misbehave
        self._seen: dict[tuple[str, str], int] = {}

    def act(self, observation: Any, deadline_ms: int) -> Any:
        if self.misbehave == "raise":
            raise RuntimeError("boom")
        if observation.get("op") == "status":
            if self.misbehave == "status_raise":
                raise RuntimeError("status boom")
            return self.status_payload

        prompts = observation.get("prompts", [])
        mode = observation.get("mode", "adapter")

        if self.misbehave == "malformed_dict":
            return {"not_completions": ["x"] * len(prompts)}
        if self.misbehave == "string":
            return "a single string, not a list"
        if self.misbehave == "short_list":
            return {"completions": ["{}"]}
        if self.misbehave == "non_strings":
            return {"completions": [None, 3.5, float("nan")] * len(prompts)}
        if self.misbehave == "empty":
            return {"completions": [""] * len(prompts)}
        if self.misbehave == "garbage":
            return {"completions": ["I'm sorry, I can't help with that." for _ in prompts]}

        out = []
        for messages in prompts:
            key = _user_text(messages)
            family = self.family_of.get(key, "retention")
            index = self._seen.get((family, mode), 0)
            self._seen[(family, mode)] = index + 1
            rate = self.rates.get(family, {}).get(mode, 0.0)
            # Deterministic interleave rather than a coin flip, and exact rather than
            # modular: item i is answered correctly iff it crosses the next 1/rate
            # boundary, which makes exactly round(n * rate) of n items correct however
            # few items the family has.
            correct = int((index + 1) * rate) > int(index * rate)
            out.append(self.answers.get(key, "") if correct else "no idea")
        return {"completions": out}


def tool_call_answer(name: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def retention_answers() -> dict[str, str]:
    """question -> an accepted answer, for the scripted player."""
    return {question: accepted[0] for question, accepted in _BANK}


def rates(
    families: list[str],
    adapter: float,
    base: float,
    overrides: dict[str, tuple[float, float]] | None = None,
    retention: tuple[float, float] = (0.9, 0.9),
) -> dict[str, dict[str, float]]:
    table = {f: {"adapter": adapter, "base": base} for f in families}
    for family, (a, b) in (overrides or {}).items():
        table[family] = {"adapter": a, "base": b}
    table["retention"] = {"adapter": retention[0], "base": retention[1]}
    return table


def run(referee_factory: Callable[[], Any], ctx: Any, player: ScriptedPlayer) -> Any:
    """Run one scripted evaluation, converting a referee crash into a visible failure."""
    return referee_factory().play_game(ctx, [player])
