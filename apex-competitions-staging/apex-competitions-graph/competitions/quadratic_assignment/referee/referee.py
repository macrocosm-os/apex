"""quadratic_assignment gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: place n facilities on n locations, one each, minimising the sum over facility pairs
of flow(i, j) * distance(location of i, location of j). Flows are clustered — facilities fall
into groups that talk heavily inside the group and rarely outside it — and distances come from
a physical grid. The interaction of those two structures is what makes the problem hard: a
placement is only as good as the whole layout it implies, so the cost of a single facility
cannot be read off on its own.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "quadratic_assignment/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2500

#: Hard cap on reference local-search sweeps. The search converges well below this on every
#: instance family in the fixture; the cap only bounds the worst case.
MAX_SWEEPS = 200


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep one part of the instance stable when another part's sampling changes.
    """
    payload = f"apex-qap-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions.

    Distances are Manhattan distances on a square grid of locations — a real metric, not a
    random matrix. Flows are clustered: facilities are assigned to groups, within-group flow
    is heavy and between-group flow is sparse and light.
    """
    n = int(conditions["n"])
    cluster_count = int(conditions["cluster_count"])
    inter_density = float(conditions["inter_density"])

    side = int(np.ceil(np.sqrt(n)))
    coords = np.array([(i // side, i % side) for i in range(n)], dtype=np.int64)
    distance = np.abs(coords[:, None, :] - coords[None, :, :]).sum(axis=2).astype(np.int64)

    rng = _task_rng(seed, index, "flow")
    labels = rng.integers(0, cluster_count, size=n)
    same = labels[:, None] == labels[None, :]
    intra = rng.integers(20, 101, size=(n, n), dtype=np.int64)
    inter = rng.integers(1, 11, size=(n, n), dtype=np.int64) * (rng.random((n, n)) < inter_density)
    flow = np.where(same, intra, inter)
    flow = np.triu(flow, 1)
    flow = flow + flow.T

    return {"flow": flow, "distance": distance, "n": n}


def cost(instance: dict[str, Any], perm: np.ndarray) -> int:
    """Total cost of an assignment: sum over facility pairs of flow * placed distance."""
    distance = instance["distance"]
    return int((instance["flow"] * distance[np.ix_(perm, perm)]).sum())


def rank_assignment(instance: dict[str, Any]) -> np.ndarray:
    """Busiest facility onto the most central location. The construction step."""
    flow, distance = instance["flow"], instance["distance"]
    facility_order = np.argsort(-flow.sum(axis=1), kind="stable")
    location_order = np.argsort(distance.sum(axis=1), kind="stable")
    perm = np.empty(instance["n"], dtype=np.int64)
    perm[facility_order] = location_order
    return perm


def _row_deltas(instance: dict[str, Any], perm: np.ndarray, i: int) -> np.ndarray:
    """Cost change for swapping facility i's location with each facility j's, vectorised.

    For symmetric flow and distance with zero diagonals,
        delta(i, j) = 2 * sum_{k != i, j} (F[i,k] - F[j,k]) * (D'[j,k] - D'[i,k])
    where D' = distance[perm][:, perm]. Summing over ALL k overcounts by exactly
    -2 * F[i,j] * D'[i,j], which is added back below.
    """
    flow = instance["flow"]
    placed = instance["distance"][np.ix_(perm, perm)]
    diff_flow = flow[i][None, :] - flow            # (n, n): row j is F[i,:] - F[j,:]
    diff_dist = placed - placed[i][None, :]        # (n, n): row j is D'[j,:] - D'[i,:]
    total = (diff_flow * diff_dist).sum(axis=1)
    return 2 * (total + 2 * flow[i] * placed[i])


def reference_assignment(instance: dict[str, Any]) -> np.ndarray:
    """Rank construction followed by pairwise exchange run to CONVERGENCE.

    This is the yardstick every task is scored against, not a bar to clear. It is run to a
    local optimum deliberately: a reference that stops early would be beatable by simply
    giving the same algorithm more time, and the leaderboard would then measure the miner's
    CPU rather than the miner's method. Converged, extra compute buys the reference nothing,
    so everything above it has to come from a better search.
    """
    n = instance["n"]
    perm = rank_assignment(instance)
    for _ in range(MAX_SWEEPS):
        improved = False
        for i in range(n):
            deltas = _row_deltas(instance, perm, i)
            deltas[i] = 0
            j = int(np.argmin(deltas))
            if deltas[j] < 0:
                perm[i], perm[j] = perm[j], perm[i]
                improved = True
        if not improved:
            break
    return perm


def normalise_permutation(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a permutation of locations, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size != n:
        return f"action must have exactly {n} entries, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "assignment must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid index.
    if array.min() < 0 or array.max() >= n:
        return f"location index outside [0, {n})"
    perm = array.astype(np.int64)
    if np.unique(perm).size != n:
        return "assignment is not a permutation (repeated location)"
    return perm


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The instance, and nothing else about the round."""
    return {
        "n": instance["n"],
        "flow": instance["flow"].tolist(),
        "distance": instance["distance"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class QuadraticAssignmentReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "cluster_count", "inter_density")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = cost(instance, reference_assignment(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection, a
                # decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_permutation(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0, 0.0
            else:
                value = cost(instance, outcome)
                if value <= 0:
                    # A zero-cost layout would divide by zero. It is unreachable on a
                    # generated instance (every instance has positive flow on a positive
                    # distance), so treat it as a rejected task rather than as a jackpot.
                    reason, ratio = "degenerate zero-cost layout", 0.0
                else:
                    reason = "scored"
                    # Lower cost is better, so the ratio inverts. Bounded above so one task
                    # cannot carry the mean, and every task is required: a rejected task
                    # contributes 0.0 rather than dropping out of the denominator.
                    ratio = min(5.0, reference / value) if reference > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_cost": reference,
                "submitted_cost": value,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    QuadraticAssignmentReferee().run()
