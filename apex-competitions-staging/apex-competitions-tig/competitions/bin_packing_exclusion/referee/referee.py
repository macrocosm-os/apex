"""bin_packing_exclusion gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Pack every item into as few bins as possible, where items are partitioned into classes
and no bin may hold two items of the same class. A bin's three items must come from three
different classes, so most of the perfect triples the sizes allow are forbidden.

Holds everything the submission must not see: instance generation, the reference solver
and the scoring rule. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

Sizes follow Falkenauer's triplet scheme (Falkenauer, "A hybrid grouping genetic
algorithm for bin packing", Journal of Heuristics 2(1), 1996): items are drawn in groups
of three that fill a bin of 1000 exactly, so a perfect packing of n/3 bins exists and
first-fit-decreasing systematically fails to find it. Bin packing itself is Garey &
Johnson 1979 (SR1); the conflict variant is Jansen & Ohring 1997. Instances are generated
to the published scheme, not copied from the published instance files.

Lower bins is better, so the per-task ratio is reference_bins / submitted_bins: higher is
better for the miner, and `lower_is_better` stays false in the spec.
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
RECORD_FORMAT = "bin_packing_exclusion/1"

#: Bin capacity for every task. Falkenauer's triplet scheme is defined against 1000.
CAPACITY = 1000

#: How many bin-elimination passes the reference solver runs after its FFD construction.
#: Bounded on purpose: an unbounded reference solver is the main way a scoring run hangs.
REFERENCE_ELIMINATION_PASSES = 2

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 4000

CONDITION_KEYS = ("n", "num_classes")


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform-injected SEED and the task index, so the round
    regenerates identically wherever the referee runs. Separate labels keep the sizes
    stable when the conflict sampling changes.
    """
    payload = f"apex-bp-exclusion-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _triplet_sizes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Falkenauer triplets: groups of three that fill a bin of 1000 exactly.

    The large item is drawn in [380, 490]; the second is drawn so that the third, which
    takes whatever is left, also lands in the admissible band. Every item ends up in
    [250, 490] and the optimal packing is exactly n/3 bins with no slack anywhere — which
    is precisely the structure first-fit-decreasing cannot find, because it fills each
    large item's bin with the largest partner that fits and strands the third.
    """
    groups = n // 3
    out = np.empty(groups * 3, dtype=np.int64)
    for g in range(groups):
        a = int(rng.integers(380, 491))
        rest = CAPACITY - a
        low = max(250, rest - 500)
        high = rest // 2  # keeps b >= c, so c never exceeds b
        b = int(rng.integers(low, high + 1))
        out[3 * g : 3 * g + 3] = (a, b, rest - b)
    return out


def _conflict_csr(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = matrix.shape[0]
    degrees = matrix.sum(axis=1).astype(np.int64)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(degrees, out=ptr[1:])
    nodes = np.concatenate([np.flatnonzero(matrix[i]) for i in range(n)]) if n else np.array([])
    return ptr, nodes.astype(np.int64)


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    n = int(conditions["n"]) // 3 * 3

    sizes = _triplet_sizes(_task_rng(seed, index, "sizes"), n)
    # Shuffle, so the item index carries no information about which triplet an item came
    # from. Without this the planted perfect packing is readable straight off the index
    # and the competition is a formatting exercise.
    sizes = sizes[_task_rng(seed, index, "order").permutation(sizes.size)]

    conflict_rng = _task_rng(seed, index, "conflicts")
    matrix = np.zeros((n, n), dtype=bool)
    # Clustered exclusion: every pair inside a class conflicts, nothing across classes.
    num_classes = int(conditions["num_classes"])
    classes = conflict_rng.integers(0, num_classes, size=n)
    same = classes[:, None] == classes[None, :]
    upper = np.triu(same, k=1)
    matrix = upper | upper.T
    np.fill_diagonal(matrix, False)

    ptr, nodes = _conflict_csr(matrix)
    return {
        "sizes": sizes.astype(np.int64),
        "capacity": CAPACITY,
        "conflicts": matrix,
        "conflict_ptr": ptr,
        "conflict_nodes": nodes,
        "n": n,
    }


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the instance, and nothing else about the round.

    The conflict graph goes over as an undirected edge list rather than an n x n matrix —
    same information, a fraction of the payload. No reference packing, no bin count, no
    seed, nothing derived from the round.
    """
    matrix = instance["conflicts"]
    us, vs = np.nonzero(np.triu(matrix, k=1))
    return {
        "sizes": instance["sizes"].tolist(),
        "capacity": int(instance["capacity"]),
        "num_items": int(instance["n"]),
        "conflicts": [[int(u), int(v)] for u, v in zip(us, vs)],
    }


def normalise_assignment(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into an (n,) int64 array of bin indices, or a reason string.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a sequence, got {type(action).__name__}"
    if isinstance(action, (dict, set, frozenset)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged or exotic input
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size != n:
        return f"action must give a bin for each of the {n} items, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "bin indices must be whole numbers"
    # Range-checked before the cast: a uint64 near its maximum wraps silently into a
    # plausible int64 bin index if it is cast first.
    if array.min() < 0 or array.max() >= n:
        return f"bin index outside [0, {n})"
    return array.astype(np.int64)


def infeasibility(instance: dict[str, Any], assignment: np.ndarray) -> str:
    """Empty string if the packing is legal, otherwise the reason it is not."""
    n = instance["n"]
    loads = np.bincount(assignment, weights=instance["sizes"], minlength=n)
    over = np.flatnonzero(loads > instance["capacity"])
    if over.size:
        b = int(over[0])
        return f"bin {b} holds {int(loads[b])} > capacity {instance['capacity']}"

    # Conflicts walked over the sparse edge list rather than the dense matrix: the matrix
    # is O(n^2) and the edge list is what a hostile submission can actually make expensive.
    ptr, nodes = instance["conflict_ptr"], instance["conflict_nodes"]
    for item in range(n):
        lo, hi = int(ptr[item]), int(ptr[item + 1])
        if lo == hi:
            continue
        neighbours = nodes[lo:hi]
        clash = neighbours[assignment[neighbours] == assignment[item]]
        if clash.size:
            return (
                f"items {item} and {int(clash[0])} conflict but share bin "
                f"{int(assignment[item])}"
            )
    return ""


def bins_used(assignment: np.ndarray) -> int:
    return int(np.unique(assignment).size)


class _Bins:
    """Open bins, with the bookkeeping every packing move needs kept incremental.

    `blocked[b]` is the union of the conflict rows of bin b's members, so asking whether
    an item may join a bin is one array lookup rather than a scan over its contents.
    """

    def __init__(self, instance: dict[str, Any]) -> None:
        self.instance = instance
        self.n = instance["n"]
        self.items: list[list[int]] = []
        self.load: list[int] = []
        self.blocked: list[np.ndarray] = []

    def open_bin(self) -> int:
        self.items.append([])
        self.load.append(0)
        self.blocked.append(np.zeros(self.n, dtype=bool))
        return len(self.items) - 1

    def fits(self, item: int, b: int) -> bool:
        return (
            self.load[b] + int(self.instance["sizes"][item]) <= self.instance["capacity"]
            and not self.blocked[b][item]
        )

    def place(self, item: int, b: int) -> None:
        self.items[b].append(item)
        self.load[b] += int(self.instance["sizes"][item])
        self.blocked[b] |= self.instance["conflicts"][item]

    def remove(self, item: int, b: int) -> None:
        self.items[b].remove(item)
        self.load[b] -= int(self.instance["sizes"][item])
        # The blocked mask is a union and cannot be undone incrementally, so it is rebuilt
        # for this bin alone — O(members), and only on a removal.
        mask = np.zeros(self.n, dtype=bool)
        for other in self.items[b]:
            mask |= self.instance["conflicts"][other]
        self.blocked[b] = mask

    def drop_empty(self) -> None:
        keep = [b for b in range(len(self.items)) if self.items[b]]
        self.items = [self.items[b] for b in keep]
        self.load = [self.load[b] for b in keep]
        self.blocked = [self.blocked[b] for b in keep]


def _first_fit_decreasing(instance: dict[str, Any]) -> _Bins:
    """Largest item first, into the first bin that has room and no conflict."""
    bins = _Bins(instance)
    for item in np.argsort(-instance["sizes"], kind="stable"):
        item = int(item)
        for b in range(len(bins.items)):
            if bins.fits(item, b):
                bins.place(item, b)
                break
        else:
            bins.place(item, bins.open_bin())
    return bins


def _eliminate_emptiest(instance: dict[str, Any], bins: _Bins) -> bool:
    """Try to empty the least-full bin by rehoming its items into the others.

    All-or-nothing: if even one item has nowhere to go, every move is undone, because a
    half-emptied bin is strictly worse than the one it came from.
    """
    if len(bins.items) < 2:
        return False
    target = min(range(len(bins.items)), key=lambda b: bins.load[b])
    moved: list[tuple[int, int]] = []
    for item in sorted(list(bins.items[target]), key=lambda i: -int(instance["sizes"][i])):
        bins.remove(item, target)
        for b in range(len(bins.items)):
            if b != target and bins.fits(item, b):
                bins.place(item, b)
                moved.append((item, b))
                break
        else:
            bins.place(item, target)
            for done_item, done_bin in moved:
                bins.remove(done_item, done_bin)
                bins.place(done_item, target)
            return False
    bins.drop_empty()
    return True


def _to_assignment(instance: dict[str, Any], bins: _Bins) -> np.ndarray:
    assignment = np.zeros(instance["n"], dtype=np.int64)
    for b, members in enumerate(bins.items):
        for item in members:
            assignment[item] = b
    return assignment


def reference_assignment(instance: dict[str, Any]) -> np.ndarray:
    """Conflict-aware first-fit-decreasing, then a bounded bin-elimination polish.

    This is the yardstick every task is scored against, not a bar to clear. FFD is an
    11/9-approximation on the unconstrained problem, so it is a real algorithm rather than
    a straw man; the elimination pass afterwards is the cheapest honest improvement there
    is. What it cannot do is ask whether a bin can be *closed exactly*, and on triplet
    instances that is where the remaining bins are.
    """
    bins = _first_fit_decreasing(instance)
    for _ in range(REFERENCE_ELIMINATION_PASSES):
        if not _eliminate_emptiest(instance, bins):
            break
    bins.drop_empty()
    return _to_assignment(instance, bins)


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class BinPackingExclusionReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        tasks = (ctx.config or {}).get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            reference = bins_used(reference_assignment(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection,
                # a decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition
                # rather than to the submission, which would make crashing the scorer pay
                # better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_assignment(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, used, ratio = (fault or outcome), 0, 0.0
            else:
                bad = infeasibility(instance, outcome)
                if bad:
                    reason, used, ratio = bad, 0, 0.0
                else:
                    reason = "scored"
                    used = bins_used(outcome)
                    # Fewer bins is better, so the ratio inverts: reference over submitted.
                    # Clamped above so one task cannot carry the mean, and every task is
                    # required — a rejected task contributes 0.0 rather than dropping out
                    # of the denominator.
                    ratio = min(5.0, reference / used) if used > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            total = int(instance["sizes"].sum())
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_bins": reference,
                "submitted_bins": used,
                # The volume bound: no packing can use fewer bins than this, whatever the
                # conflicts do. Diagnostic context, not part of the score.
                "lower_bound_bins": int(-(-total // instance["capacity"])),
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
    BinPackingExclusionReferee().run()
