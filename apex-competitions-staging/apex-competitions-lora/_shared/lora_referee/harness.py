"""The referee-side driver shared by all three LoRA competitions.

One driver, three competitions, because the loop is identical and the only thing that
differs is what an item is and how it is graded. Keeping it in one place means the hard
contract rules — every item counts in the denominator, a player fault is a scored zero
and never a referee crash, nothing scored is measured in wall-clock time — are
implemented once and are true for all three by construction rather than by three
separate acts of care.

The player is asked for two completions of every prompt: one with the adapter applied,
one with it disabled. Both come from the same process and the same frozen weights in the
same run, so the baseline a miner is measured against is contemporaneous rather than a
number recorded on some other machine. That doubles the generation cost of a round and
is worth it: without it, a driver upgrade or a different GPU silently moves everyone's
score.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

HISTORY_DIR = Path("/data/history")

#: How many prompts go in one /act call. The player batches them into a single decode,
#: so this trades per-call latency against how much is lost to one failed call.
BATCH_SIZE = 10

#: Per-call wall clock the player gets. A boundary, not a quantity: it decides whether a
#: response counted at all, never how much it was worth. Nothing in the score is measured
#: in wall-clock time, so a throttled host changes the result not at all.
DEADLINE_MS = 240_000


@dataclass
class Item:
    """One gradable unit of work."""

    item_id: str
    family: str
    messages: list[dict[str, str]]
    max_new_tokens: int
    check: Callable[[str], bool]
    #: Conditions only — what kind of problem this is. Never the seed, never the answer.
    conditions: dict[str, Any] = field(default_factory=dict)

    def grade(self, response: Any) -> bool:
        """Grade one response. Never raises: an ungradable response is simply wrong."""
        if not isinstance(response, str):
            return False
        try:
            return bool(self.check(response))
        except Exception:  # noqa: BLE001 - a grader bug must not become a referee crash
            return False


@dataclass
class FamilyOutcome:
    name: str
    adapter_correct: int
    base_correct: int
    total: int
    faults: int

    @property
    def adapter_rate(self) -> float:
        return self.adapter_correct / self.total if self.total else 0.0

    @property
    def base_rate(self) -> float:
        return self.base_correct / self.total if self.total else 0.0


class PlayerBridge:
    """Every call to the player, wrapped so that nothing it does can crash the referee."""

    def __init__(self, player: Any, batch_size: int = BATCH_SIZE, deadline_ms: int = DEADLINE_MS) -> None:
        self.player = player
        self.batch_size = batch_size
        self.deadline_ms = deadline_ms
        self.faults: list[str] = []

    def status(self) -> dict[str, Any]:
        """Ask the player what happened when it loaded the adapter."""
        try:
            reply = self.player.act(observation={"op": "status"}, deadline_ms=60_000)
        except Exception as exc:  # noqa: BLE001
            self.faults.append(f"status: {type(exc).__name__}")
            return {"accepted": False, "reason": f"player fault: {type(exc).__name__}"}
        if not isinstance(reply, dict):
            return {"accepted": False, "reason": "player returned a malformed status"}
        return reply

    def complete(self, items: Sequence[Item], mode: str) -> list[str]:
        """Return one completion per item, in order. A failed batch yields empty strings.

        An empty string grades as wrong, which is the point: a player that raises, stalls
        past the deadline, disconnects or returns garbage scores zero on those items. It
        does not escape as an exception, because a referee crash is charged to the
        competition rather than to the submission, and that would make crashing the
        scorer pay better than answering badly.
        """
        if not items:
            return []
        return self.complete_prompts(
            [item.messages for item in items],
            mode=mode,
            max_new_tokens=max(item.max_new_tokens for item in items),
            label=items[0].item_id,
        )

    def complete_prompts(
        self,
        prompts: Sequence[list[dict[str, str]]],
        mode: str,
        max_new_tokens: int,
        label: str = "",
    ) -> list[str]:
        """The same containment for callers that drive prompts directly (episode loops)."""
        out: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            chunk = list(prompts[start : start + self.batch_size])
            observation = {
                "op": "generate",
                "mode": mode,
                "max_new_tokens": max_new_tokens,
                "prompts": chunk,
            }
            try:
                reply = self.player.act(observation=observation, deadline_ms=self.deadline_ms)
            except Exception as exc:  # noqa: BLE001 - PlayerError and anything the transport raises
                self.faults.append(f"{mode}/{label}+{start}: {type(exc).__name__}")
                out.extend([""] * len(chunk))
                continue
            out.extend(_normalise_completions(reply, len(chunk)))
        return out


def _normalise_completions(reply: Any, expected: int) -> list[str]:
    """Turn whatever the player returned into exactly `expected` strings.

    The reply is attacker-adjacent input: the miner does not write the player image, but
    a damaged model can emit anything and a wedged server can return anything at all.
    Nothing here raises; a reply that cannot be read becomes empty strings, which grade
    as wrong.
    """
    if isinstance(reply, dict):
        reply = reply.get("completions")
    if isinstance(reply, str) or not isinstance(reply, (list, tuple)):
        return [""] * expected
    out = [item if isinstance(item, str) else "" for item in reply[:expected]]
    out.extend([""] * (expected - len(out)))
    return out


def run_items(bridge: PlayerBridge, items: Sequence[Item]) -> tuple[list[bool], list[bool]]:
    """Grade every item under the adapter and under the base model. Returns (adapter, base)."""
    if not items:
        return [], []
    adapter_text = bridge.complete(items, "adapter")
    base_text = bridge.complete(items, "base")
    adapter = [item.grade(text) for item, text in zip(items, adapter_text)]
    base = [item.grade(text) for item, text in zip(items, base_text)]
    return adapter, base


def write_record(name: str, record: dict[str, Any]) -> None:
    """Persist one record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"{name}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for {name}: {exc}", file=sys.stderr)


def evaluate_families(
    bridge: PlayerBridge,
    families: dict[str, list[Item]],
) -> tuple[list[FamilyOutcome], list[dict[str, Any]]]:
    """Run every family and return its outcome plus a per-item record list.

    Every item in every family counts. An item whose completion never arrived is graded
    wrong and stays in the denominator; a family that produced nothing scores 0.0 and
    stays in the aggregate.
    """
    outcomes: list[FamilyOutcome] = []
    records: list[dict[str, Any]] = []
    for name, items in families.items():
        faults_before = len(bridge.faults)
        adapter, base = run_items(bridge, items)
        outcome = FamilyOutcome(
            name=name,
            adapter_correct=sum(adapter),
            base_correct=sum(base),
            total=len(items),
            faults=len(bridge.faults) - faults_before,
        )
        outcomes.append(outcome)
        for item, got_adapter, got_base in zip(items, adapter, base):
            records.append(
                {
                    "item": item.item_id,
                    "family": name,
                    "conditions": item.conditions,
                    "adapter_correct": bool(got_adapter),
                    "base_correct": bool(got_base),
                }
            )
        write_record(
            f"family-{name}",
            {
                "family": name,
                "items": outcome.total,
                "adapter_correct": outcome.adapter_correct,
                "base_correct": outcome.base_correct,
                "faults": outcome.faults,
            },
        )
    return outcomes, records


def run_retention(bridge: PlayerBridge, seed: int) -> tuple[float, float, int]:
    """Measure general capability with and without the adapter. Returns (adapter, base, n)."""
    from .retention import MAX_NEW_TOKENS, draw_probes

    probes = draw_probes(seed)
    items = [
        Item(
            item_id=probe.probe_id,
            family="retention",
            messages=probe.messages,
            max_new_tokens=MAX_NEW_TOKENS,
            check=probe.grade,
            conditions={"kind": "general-capability control"},
        )
        for probe in probes
    ]
    adapter, base = run_items(bridge, items)
    n = len(items)
    return (sum(adapter) / n if n else 0.0), (sum(base) / n if n else 0.0), n


class Clock:
    """Elapsed time, reported and never scored."""

    def __init__(self) -> None:
        self.started = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.started
