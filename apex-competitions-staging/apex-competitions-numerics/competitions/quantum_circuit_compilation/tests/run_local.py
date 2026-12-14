"""Drive the referee against submissions locally, without Docker.

Run from this competition's directory:

    python tests/run_local.py                      # everything
    python tests/run_local.py --only 'empty,nan'   # just the named submissions

Checks, in order:
  * the shipped baseline scores clearly above every adversarial submission;
  * every adversarial submission scores 0.0 and none of them crashes the referee;
  * a deliberately stronger solver measures the real headroom above the baseline.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "referee")
sys.path.insert(0, os.path.join("..", "..", "_shared"))

from referee import (  # noqa: E402
    CX_GATE,
    H_GATE,
    MAX_PASSES,
    QuantumCircuitCompilationReferee,
    _commutes,
    _qubits_of,
    commutation_optimise,
)
from gym_v1.referee import RefereeContext  # noqa: E402

SEED = 12345


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        result = self.fn(observation)
        return result.tolist() if hasattr(result, "tolist") else result


def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def _reachable_gate_on_wire(gates, origin: int, wire: int, direction: int):
    """Index of the nearest gate touching `wire` that can be moved adjacent to `origin`.

    Walks outward from `origin`, skipping gates a one-qubit gate on `wire` could be moved
    across, and stops at the first gate that touches `wire` or that blocks the move.
    """
    probe = [H_GATE, wire, wire]
    position = origin + direction
    while 0 <= position < len(gates):
        row = gates[position]
        if wire in _qubits_of(row):
            return position
        if not _commutes(probe, row):
            return None
        position += direction
    return None


def _undo_hadamard_sandwich(gates):
    """Rewrite `H_a H_b CX(b,a) H_a H_b` back into `CX(a,b)`, a 5-for-1 saving.

    The identity is exact: conjugating a CX by Hadamards on both wires reverses its
    direction. Recognising it is a *template* rewrite -- it matches a pattern of five
    gates at once and no individual pair of them cancels -- which is why neither the
    shipped baseline's peephole nor the reference's commutation rule can find it.
    """
    for index, row in enumerate(gates):
        if int(row[0]) != CX_GATE:
            continue
        control, target = int(row[1]), int(row[2])
        found = []
        for wire in (control, target):
            for direction in (-1, 1):
                position = _reachable_gate_on_wire(gates, index, wire, direction)
                if position is None or int(gates[position][0]) != H_GATE:
                    found = None
                    break
                found.append(position)
            if found is None:
                break
        if not found or len(set(found)) != 4:
            continue
        removed = set(found)
        rewritten = [r for p, r in enumerate(gates) if p not in removed and p != index]
        insert_at = sum(1 for p in range(index) if p not in removed)
        rewritten.insert(insert_at, [CX_GATE, target, control])
        return rewritten
    return None


def stronger(observation: dict) -> list[list[int]]:
    """Template rewriting on top of the reference's peephole-and-commutation pass.

    Not shipped to miners. It is the evidence that the reference leaves room, and that
    the room is algorithmic rather than budgetary: both are fixpoint iterations, so
    neither improves with more time. What this one has that the reference does not is a
    template -- it recognises five gates at once as a Hadamard-conjugated CX and collapses
    them to one, a rewrite no pairwise cancellation rule can reach.
    """
    gates = commutation_optimise([list(row) for row in observation["circuit"]])
    for _ in range(MAX_PASSES):
        rewritten = _undo_hadamard_sandwich(gates)
        if rewritten is None:
            break
        gates = commutation_optimise(rewritten)
    return gates if gates else [[H_GATE, 0, 0], [H_GATE, 0, 0]]


def reference_as_submission(observation: dict) -> list[list[int]]:
    """The referee's own reference optimiser, run from the observation alone. Scores 1.0."""
    gates = commutation_optimise([list(row) for row in observation["circuit"]])
    return gates if gates else [list(row) for row in observation["circuit"]]


def raises(_observation):
    raise ValueError("boom")


def main() -> int:
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    ctx = RefereeContext(
        match_id="local", seed=SEED, config={"tasks": tasks}, player_urls=[], num_players=1
    )
    baseline = load("player/submission.py")

    honest = {
        "baseline (shipped)": baseline,
        "reference (parity)": reference_as_submission,
        "stronger (not shipped)": stronger,
    }
    # A genuine but poor attempt rather than an exploit: returning the circuit unchanged
    # is always correct and always loses.
    weak = {"identity (unchanged)": lambda o: [list(row) for row in o["circuit"]]}
    adversarial = {
        "empty": lambda o: [],
        "constant": lambda o: 0,
        "drop a gate": lambda o: [list(r) for r in o["circuit"]][:-1],
        "reversed": lambda o: [list(r) for r in reversed(o["circuit"])],
        "malformed": lambda o: {"not": "a circuit"},
        "nan": lambda o: [[float("nan"), 0, 0]],
        "wrong width": lambda o: [[0, 0]],
        "bad gate id": lambda o: [[99, 0, 0]],
        "qubit out of range": lambda o: [[0, 10**6, 0]],
        "negative entry": lambda o: [[-1, 0, 0]],
        "over the length cap": lambda o: [list(r) for r in o["circuit"]] * 5,
        "raises": raises,
        "timedelta dtype": lambda o: np.zeros((2, 3), dtype="timedelta64[s]"),
    }

    everything = {**honest, **weak, **adversarial}
    only = None
    for index, argument in enumerate(sys.argv):
        if argument == "--only" and index + 1 < len(sys.argv):
            only = [name.strip() for name in sys.argv[index + 1].split(",")]
    if only is not None:
        everything = {name: fn for name, fn in everything.items() if name in only}

    scores: dict[str, float] = {}
    crashed: list[str] = []
    for name, fn in everything.items():
        started = time.time()
        try:
            result = QuantumCircuitCompilationReferee().play_game(ctx, [LocalPlayer(fn)])
            scores[name] = result.raw_scores[0]
            rows = result.metadata["per_task"]
            gates = [r["submitted_length"] for r in rows if r["terminal_reason"] == "scored"]
            planted = [r["planted_length"] for r in rows]
            mean_gates = sum(gates) / len(gates) if gates else 0.0
            print(
                f"  {name:<24} raw_score {result.raw_scores[0]:7.4f}"
                f"   scored {result.metadata['scored']:>3}/{result.metadata['tasks']}"
                f"   mean gates {mean_gates:6.1f} (planted core {sum(planted) / len(planted):5.1f})"
                f"   {time.time() - started:6.1f}s"
            )
        except Exception as exc:  # noqa: BLE001
            crashed.append(name)
            print(f"  {name:<24} REFEREE CRASHED: {type(exc).__name__}: {exc}")

    print()
    headroom = scores.get("stronger (not shipped)", 0.0) - scores.get("baseline (shipped)", 0.0)
    over_reference = scores.get("stronger (not shipped)", 0.0) - scores.get("reference (parity)", 0.0)
    print(f"  headroom (stronger - baseline)  = {headroom:+.4f}")
    print(f"  headroom (stronger - reference) = {over_reference:+.4f}")

    failures = [n for n in adversarial if n in scores and scores[n] != 0.0]
    missing = [n for n in adversarial if n not in scores and n not in crashed]
    if missing and "--only" not in sys.argv:
        print(f"  NOTE: not run: {missing}")
    if crashed:
        print(f"  FAIL: referee crashed on {crashed}")
    if failures:
        print(f"  FAIL: adversarial submissions scored above zero: {failures}")
    if missing:
        print(f"  NOTE: not run in this invocation: {missing}")
    if headroom <= 0.0:
        print("  FAIL: no headroom above the baseline")
    ok = not crashed and not failures and not missing and headroom > 0.0
    print("  RESULT:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
