"""squares_in_squares_n10 gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the separating-axis feasibility rule, the
bounding-square measurement and the reference construction. Drives the player over the
per-job network and writes /data/result.json plus one record per task.

The task: place 10 unit squares at free rotations so that no two overlap and the
smallest axis-aligned square containing them all is as small as possible. Lower is
better, so the score is the reference side over the submitted side.

Scoring on the axis-aligned bounding square loses nothing: a packing and its rotation are
the same packing, so a layout whose natural container sits at an angle can simply be
rotated before it is returned.

The submission never states its own side. The referee measures it from the placements.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "squares_in_squares_n10/1"

#: The one instance this competition is about.
NUM_SQUARES = 10

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: nothing in
#: raw_score is measured in wall-clock time.
DEADLINE_MS = 2000

#: Permitted interpenetration between two squares, in units of a square's side.
#:
#: Dense packings are full of exact contacts — in the reference construction a tilted
#: square touches four neighbours with zero clearance — and those contacts are computed
#: through sines and cosines, so they land a few ulps either side of zero. Rejecting at
#: exactly zero would reject every good packing.
#:
#: Accepting slack is not the same as paying for it: see `feasible_side`, which spreads
#: any overlapping layout apart before measuring it.
OVERLAP_EPS = 1e-9

#: Centres beyond this are rejected before any arithmetic that could lose precision. A
#: legitimate packing lives inside [0, ~sqrt(n)+1].
MAX_COORD = 1e6

#: Angles beyond this are rejected, and accepted angles are wrapped into [0, 2*pi) before
#: anything trigonometric touches them. `cos(1e6)` has already lost ten significant
#: figures, and a feasibility rule evaluated at that precision is not a feasibility rule.
MAX_ANGLE = 1e4


def task_nonce(seed: int, index: int) -> int:
    """A per-task 63-bit nonce derived from the platform-injected round seed.

    The instance is fixed and public, so this is the only thing that varies from task to
    task: a legitimate, round-specific source of randomness for a submission that
    restarts a search. Nothing about the reference can be recovered from it.
    """
    payload = f"squares_in_squares_n10-v1|{seed}|{index}|nonce".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def _edge_directions(placements: np.ndarray) -> np.ndarray:
    """Each square's two unit edge directions, shape (k, 2, 2)."""
    cos = np.cos(placements[:, 2])
    sin = np.sin(placements[:, 2])
    u = np.stack([cos, sin], axis=1)
    v = np.stack([-sin, cos], axis=1)
    return np.stack([u, v], axis=1)


def separation_report(placements: np.ndarray) -> tuple[float, float]:
    """Return `(worst_penetration, required_scale)` over every pair of squares.

    Two convex polygons are disjoint exactly when some axis separates their projections.
    For two squares only four axes can ever be the separating one — the two edge normals
    of each — and a square's half-width along an axis `a` is `0.5 * (|a.u| + |a.v|)` for
    its own edge directions `u`, `v`.

    `worst_penetration` is `max over pairs of min over axes (half_i + half_j - |d.a|)`:
    positive means that pair interpenetrates by that depth.

    `required_scale` is the smallest factor by which the *centres* must be spread for
    every pair to be separated at exact arithmetic — `max over pairs of min over axes
    ((half_i + half_j) / |d.a|)`, floored at 1.0. Scaling centres leaves the squares unit
    sized and the angles untouched, so it is a pure measurement correction.
    """
    n = placements.shape[0]
    if n < 2:
        return -math.inf, 1.0
    i, j = np.triu_indices(n, 1)
    edges = _edge_directions(placements)
    delta = placements[i, :2] - placements[j, :2]

    depth = None
    needed = None
    for owner, which in ((i, 0), (i, 1), (j, 0), (j, 1)):
        axis = edges[owner, which]
        half_i = 0.5 * (
            np.abs(np.einsum("pk,pk->p", axis, edges[i, 0]))
            + np.abs(np.einsum("pk,pk->p", axis, edges[i, 1]))
        )
        half_j = 0.5 * (
            np.abs(np.einsum("pk,pk->p", axis, edges[j, 0]))
            + np.abs(np.einsum("pk,pk->p", axis, edges[j, 1]))
        )
        projection = np.abs(np.einsum("pk,pk->p", delta, axis))
        overlap = half_i + half_j - projection
        ratio = (half_i + half_j) / np.maximum(projection, 1e-12)
        depth = overlap if depth is None else np.minimum(depth, overlap)
        needed = ratio if needed is None else np.minimum(needed, ratio)
    return float(depth.max()), max(1.0, float(needed.max()))


def bounding_side(placements: np.ndarray) -> float:
    """Side of the smallest axis-aligned square containing every placed square."""
    half = 0.5 * (np.abs(np.cos(placements[:, 2])) + np.abs(np.sin(placements[:, 2])))
    width = float((placements[:, 0] + half).max() - (placements[:, 0] - half).min())
    height = float((placements[:, 1] + half).max() - (placements[:, 1] - half).min())
    return max(width, height)


def normalise_placements(action: Any) -> np.ndarray | str:
    """Turn a player response into an (n, 3) float array of (x, y, theta), or a reason.

    A geometry verifier is the usual place hostile input turns into a crash — NaN,
    infinities, complex numbers, object arrays, ragged lists, 0-d arrays, timedelta64 —
    so every one of those leaves here as a reason string, never as an exception.
    """
    n = NUM_SQUARES
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be an ({n}, 3) array, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - attacker-controlled input
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the first float operation.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 2:
        return f"action must be 2-D, got shape {array.shape}"
    if array.shape != (n, 3):
        return f"action must have shape ({n}, 3), got {array.shape}"

    placements = array.astype(np.float64)
    if not np.all(np.isfinite(placements)):
        return "action contains NaN or infinity"
    # Range-checked before anything trigonometric or any bounding-box arithmetic.
    if np.any(np.abs(placements[:, :2]) > MAX_COORD):
        return f"coordinates must lie within +/-{MAX_COORD:g}"
    if np.any(np.abs(placements[:, 2]) > MAX_ANGLE):
        return f"angles must lie within +/-{MAX_ANGLE:g} radians"
    placements[:, 2] = np.mod(placements[:, 2], 2.0 * math.pi)
    return placements


def feasible_side(placements: np.ndarray) -> tuple[float, float] | str:
    """Measure the bounding side of a layout made feasible at exact arithmetic.

    Returns `(side, applied_scale)` or a rejection reason.

    The tolerance question, settled by construction rather than by choosing a number: a
    layout with any interpenetration left in has its centres spread by the factor that
    separates every pair, and is measured after that. Overlap therefore costs exactly
    what it bought, so there is no epsilon to farm. OVERLAP_EPS stays only as the
    outright rejection threshold, so a layout that is wrong rather than merely ulp-noisy
    is thrown out rather than silently rescaled into a bad score.
    """
    penetration, scale = separation_report(placements)
    if penetration > OVERLAP_EPS:
        return (
            f"two squares overlap by {penetration:.3e}, above the "
            f"{OVERLAP_EPS:.0e} rejection threshold"
        )
    if scale > 1.0:
        placements = placements.copy()
        placements[:, :2] *= scale
    return bounding_side(placements), scale


def observation_for(nonce: int, restart: int) -> dict[str, Any]:
    """What the player is given: the size of the problem, and a nonce. Nothing else.

    No reference layout, no reference side, no record. Ground truth stays referee-side.
    """
    return {
        "num_squares": NUM_SQUARES,
        "overlap_tolerance": OVERLAP_EPS,
        "max_coord": MAX_COORD,
        "max_angle": MAX_ANGLE,
        "restart": restart,
        "nonce": nonce,
    }


# --------------------------------------------------------------------------------------
# Baseline and reference. Referee-only; the baseline is ALSO shipped to miners as
# player/submission.py, the reference construction is not.
# --------------------------------------------------------------------------------------


def grid_baseline(n: int) -> np.ndarray:
    """The optimal axis-aligned packing: a ceil(sqrt(n)) grid.

    Not a straw man — provably the best that can be done without tilting a single square,
    which is why the survey literature quotes `ceil(sqrt(n))` as the number any new
    record has to beat. Everything a submission can gain comes from rotation.
    """
    side = int(math.ceil(math.sqrt(n)))
    idx = np.arange(n)
    return np.column_stack(
        [
            (idx % side).astype(np.float64) + 0.5,
            (idx // side).astype(np.float64) + 0.5,
            np.zeros(n, dtype=np.float64),
        ]
    )


def _cross_gap_construction(m: int) -> np.ndarray:
    """The packing of m^2 + 1 unit squares into a square of side m + 1/sqrt(2).

    Take the m-by-m grid and cut it with one horizontal and one vertical gap of width
    1/sqrt(2), splitting it into four blocks. The four blocks still hold m^2 squares. The
    cross-shaped gap left behind is exactly wide enough for one more square turned 45
    degrees: its four corners run out along the arms of the cross, and it meets each of
    the four nearest grid squares edge-to-edge with zero clearance.
    """
    gap = 1.0 / math.sqrt(2.0)
    split = m // 2
    cols = np.arange(m, dtype=np.float64) + np.where(np.arange(m) >= split, gap, 0.0)
    rows = np.arange(m, dtype=np.float64) + np.where(np.arange(m) >= split, gap, 0.0)
    xs, ys = np.meshgrid(cols + 0.5, rows + 0.5, indexing="xy")
    grid = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(m * m)])
    tilted = np.array([[split + gap / 2.0, split + gap / 2.0, math.pi / 4.0]])
    return np.vstack([grid, tilted])


@functools.lru_cache(maxsize=1)
def reference_placements(n: int) -> np.ndarray:
    """Reference solver: a construction, not a search.

    Deliberately constructive. A search-based reference would prove only that more CPU
    beats less CPU, and the first thing to ask of a packing competition is whether its
    headroom survives giving the baseline more time. Here the baseline is a closed-form
    grid with no search budget at all and this is a closed-form construction, so the
    margin between them is geometric and cannot be bought.

    Checked by this referee's own feasibility rule before use; if it ever failed we would
    rather score against the grid than against an illegal packing.
    """
    m = int(round(math.sqrt(n - 1)))
    if m >= 2 and m * m + 1 == n:
        placements = _cross_gap_construction(m)
        if not isinstance(feasible_side(placements), str):
            return placements
    return grid_baseline(n)  # pragma: no cover - every track here is m^2 + 1


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class SquaresInSquaresReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        measured = feasible_side(reference_placements(NUM_SQUARES).copy())
        reference_side = measured[0] if not isinstance(measured, str) else math.inf

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("num_squares", "restart") if k in task}
            nonce = task_nonce(ctx.seed, index)

            try:
                action = player.act(
                    observation=observation_for(nonce, int(task.get("restart", index))),
                    deadline_ms=DEADLINE_MS,
                )
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Any transport failure resolves to a scored zero for this task. An
                # exception escaping here would be a referee failure charged to the
                # competition rather than to the submission.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_placements(action) if not fault else fault
            if isinstance(outcome, str):
                reason, side, scale, ratio = (fault or outcome), 0.0, 0.0, 0.0
            else:
                measured_task = feasible_side(outcome)
                if isinstance(measured_task, str):
                    reason, side, scale, ratio = measured_task, 0.0, 0.0, 0.0
                else:
                    side, scale = measured_task
                    reason = "scored"
                    # Lower is better, so the ratio is reference/submitted. Bounded above
                    # so one task cannot carry the mean; every task is required, and a
                    # rejected task contributes 0.0 rather than leaving the denominator.
                    ratio = min(5.0, reference_side / side) if side > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_side": reference_side,
                "submitted_side": side,
                "feasibility_rescale": scale,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        scored_sides = [r["submitted_side"] for r in summary if r["submitted_side"] > 0]
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "num_squares": NUM_SQUARES,
                "tasks": len(tasks),
                "scored": solved,
                "reference_side": reference_side,
                "best_submitted_side": min(scored_sides, default=0.0),
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    SquaresInSquaresReferee().run()
