"""circle_packing_n21 gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the feasibility rule, the exact enclosing
circle, the reference solver and its packing. Drives the player over the per-job network
and writes /data/result.json plus one record per task.

The task: place the centres of 21 unit circles so that no two overlap and the smallest
circle containing all of them is as small as possible. Lower is better, so the score is
the reference radius over the submitted radius.

The submission never states its own radius. The referee measures it, from the centres,
with an exact smallest-enclosing-circle construction — there is no claim to falsify.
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
RECORD_FORMAT = "circle_packing_n21/1"

#: The one instance this competition is about.
NUM_CIRCLES = 21

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: nothing in
#: raw_score is measured in wall-clock time, so a throttled host changes the result not
#: at all.
DEADLINE_MS = 2000

#: Permitted interpenetration between two unit circles, measured on the centre distance:
#: a pair is accepted when `|c_i - c_j| >= 2 - CONTACT_EPS`.
#:
#: A dense packing is held together by exact contacts, and those contacts come out of a
#: square root, so they land a few ulps either side of 2. Rejecting at exactly 2 would
#: reject every packing worth submitting.
#:
#: Accepting slack is not the same as paying for it: see `feasible_radius` below, which
#: rescales any packing whose closest pair is under 2 before measuring it.
CONTACT_EPS = 1e-9

#: Coordinates beyond this are rejected before any arithmetic that could lose precision.
MAX_COORD = 1e6

#: Hard caps on the reference solver, as iteration counts rather than wall clocks, so its
#: result is a fixed number per round rather than a function of machine load.
REFERENCE_RESTARTS = 320
REFERENCE_SWEEPS = 900
REFERENCE_CHAIN = 70

#: The reference solver's RNG seed is a fixed label, not the round seed. The instance is
#: the same every round, so drawing the reference's randomness from the round seed would
#: add variance to the denominator without adding information, and would make the same
#: submission score differently from round to round for reasons it cannot see.
#:
#: Which fixed stream it is matters more than it should: see HANDOFF.md section 5.
REFERENCE_SEED_LABEL = "circle-packing-reference"

#: Candidate lattice offsets the hexagonal baseline scans, per axis.
BASELINE_OFFSETS = 7


def task_nonce(seed: int, index: int) -> int:
    """A per-task 63-bit nonce derived from the platform-injected round seed.

    The instance is fixed and public, so this is the only thing that varies from task to
    task: a legitimate, round-specific source of randomness for a submission that
    restarts a search. Nothing about the instance or the reference can be recovered
    from it.
    """
    payload = f"circle_packing_n21-v1|{seed}|{index}|nonce".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def minimum_enclosing_radius(points: np.ndarray) -> float:
    """Exact smallest enclosing circle of a point set, by incremental construction.

    Welzl's algorithm without the random shuffle. The shuffle only buys expected linear
    time; correctness holds for any insertion order, and dropping it removes a source of
    randomness from a function that has to be a pure, reproducible part of scoring.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n <= 1:
        return 0.0

    def from_two(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
        centre = (a + b) / 2.0
        return centre, float(np.hypot(*(a - centre)))

    def from_three(a, b, c):  # noqa: ANN001
        det = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(det) < 1e-14:
            # Collinear: the circle through the farthest pair contains the third.
            best = None
            for x, y in ((a, b), (a, c), (b, c)):
                centre, radius = from_two(x, y)
                if best is None or radius > best[1]:
                    best = (centre, radius)
            return best
        aa, bb, cc = a @ a, b @ b, c @ c
        ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / det
        uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / det
        centre = np.array([ux, uy])
        return centre, float(np.hypot(*(a - centre)))

    eps = 1e-12
    centre, radius = pts[0].copy(), 0.0
    for i in range(n):
        if float(np.hypot(*(pts[i] - centre))) <= radius + eps:
            continue
        centre, radius = pts[i].copy(), 0.0
        for j in range(i):
            if float(np.hypot(*(pts[j] - centre))) <= radius + eps:
                continue
            centre, radius = from_two(pts[i], pts[j])
            for k in range(j):
                if float(np.hypot(*(pts[k] - centre))) <= radius + eps:
                    continue
                centre, radius = from_three(pts[i], pts[j], pts[k])
    return radius


def normalise_centres(action: Any) -> np.ndarray | str:
    """Turn a player response into an (n, 2) float array, or return a rejection reason.

    A geometry verifier is the usual place hostile input turns into a crash — NaN,
    infinities, complex numbers, object arrays, ragged lists, 0-d arrays, timedelta64 —
    so every one of those leaves here as a reason string, never as an exception.
    """
    n = NUM_CIRCLES
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be an ({n}, 2) array, got {type(action).__name__}"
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
    if array.shape != (n, 2):
        return f"action must have shape ({n}, 2), got {array.shape}"

    centres = array.astype(np.float64)
    if not np.all(np.isfinite(centres)):
        return "action contains NaN or infinity"
    # Range-checked before any arithmetic that could lose precision or overflow.
    if np.any(np.abs(centres) > MAX_COORD):
        return f"coordinates must lie within +/-{MAX_COORD:g}"
    return centres


def closest_pair_distance(centres: np.ndarray) -> float:
    """Smallest centre-to-centre distance in the layout."""
    if centres.shape[0] < 2:
        return math.inf
    i, j = np.triu_indices(centres.shape[0], 1)
    delta = centres[i] - centres[j]
    return float(np.sqrt(np.einsum("pk,pk->p", delta, delta)).min())


def feasible_radius(centres: np.ndarray) -> tuple[float, float] | str:
    """Measure the enclosing radius of a packing that is feasible at exact arithmetic.

    Returns `(radius, applied_scale)` or a rejection reason.

    The tolerance question, settled by construction rather than by choosing a number: a
    layout whose closest pair is `d < 2` is *scaled up* by `2 / d` before it is measured.
    Any interpenetration a submission leaves in therefore costs it exactly what the
    interpenetration bought, so there is no epsilon to farm. CONTACT_EPS stays only as
    the outright rejection threshold, so a packing that is wrong rather than merely
    ulp-noisy is thrown out rather than silently rescaled into a bad score.
    """
    closest = closest_pair_distance(centres)
    if closest < 2.0 - CONTACT_EPS:
        return (
            f"closest pair is {closest:.12f} apart, below the {2.0 - CONTACT_EPS:.12f} "
            "rejection threshold"
        )
    scale = 1.0 if closest >= 2.0 or not math.isfinite(closest) else 2.0 / closest
    return minimum_enclosing_radius(centres * scale) + 1.0, scale


def observation_for(nonce: int, restart: int) -> dict[str, Any]:
    """What the player is given: the size of the problem, and a nonce. Nothing else.

    No reference packing, no reference radius, no record. Ground truth stays referee-side.
    """
    return {
        "num_circles": NUM_CIRCLES,
        "contact_tolerance": CONTACT_EPS,
        "max_coord": MAX_COORD,
        "restart": restart,
        "nonce": nonce,
    }


# --------------------------------------------------------------------------------------
# Baseline and reference solvers. Referee-only; the baseline is ALSO shipped to miners as
# player/submission.py, the reference is not.
# --------------------------------------------------------------------------------------


def _hex_lattice(n: int) -> np.ndarray:
    """Hexagonal lattice points with nearest-neighbour spacing 2, big enough for n."""
    reach = int(math.ceil(math.sqrt(n))) + 3
    i = np.arange(-reach, reach + 1)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    return np.column_stack([(2.0 * ii + jj).ravel(), (math.sqrt(3.0) * jj).ravel()])


def hexagonal_baseline(n: int) -> np.ndarray:
    """Best hexagonal-lattice packing, over a scan of lattice offsets.

    Hexagonal is the densest packing of equal circles in the plane, so this is a
    competent answer rather than a straw man. It is also the reason this competition has
    a ceiling: what a submission can win is exactly the boundary effect the lattice
    cannot see.
    """
    lattice = _hex_lattice(n)
    best_radius, best_points = math.inf, lattice[:n]
    for ox in np.linspace(-1.0, 1.0, BASELINE_OFFSETS):
        for oy in np.linspace(-math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 2.0, BASELINE_OFFSETS):
            delta = lattice - np.array([ox, oy])
            order = np.argsort(np.einsum("pk,pk->p", delta, delta), kind="stable")
            chosen = lattice[order[:n]]
            radius = minimum_enclosing_radius(chosen)
            if radius < best_radius - 1e-12:
                best_radius, best_points = radius, chosen
    return np.array(best_points, dtype=np.float64)


def _relax(points: np.ndarray, i: np.ndarray, j: np.ndarray, radius: float, sweeps: int) -> bool:
    """Push overlapping pairs apart inside a disc of the given radius.

    The classical separation sweep: every overlapping pair moves apart along the line
    between its centres by half the overlap each, then anything outside the container is
    projected back onto its boundary. Returns True when no pair overlaps.
    """
    n = points.shape[0]
    tol = 1e-12
    for _ in range(sweeps):
        delta = points[i] - points[j]
        distance = np.maximum(np.sqrt(np.einsum("pk,pk->p", delta, delta)), 1e-12)
        overlap = 2.0 - distance
        active = overlap > tol
        if not active.any():
            return True
        push = (overlap[active] * 0.5 / distance[active])[:, None] * delta[active]
        move = np.zeros((n, 2))
        np.add.at(move, i[active], push)
        np.add.at(move, j[active], -push)
        points += move * 0.95
        norms = np.sqrt(np.einsum("pk,pk->p", points, points))
        outside = norms > radius - 1.0
        if outside.any():
            points[outside] *= ((radius - 1.0) / norms[outside])[:, None]
    delta = points[i] - points[j]
    return bool((2.0 - np.sqrt(np.einsum("pk,pk->p", delta, delta))).max() <= tol)


@functools.lru_cache(maxsize=1)
def reference_packing(n: int) -> np.ndarray:
    """Reference solver: multi-start separation with a shrink continuation.

    Not shipped to miners. Its job is to be the denominator: a competent, published-class
    local search, so that a ratio of 1.000 means "as good as a good solver" rather than
    "better than a straw man". The layout it returns is checked by this referee's own
    feasibility rule before it is used, so the denominator is a certificate and not a
    claim.

    Every bound is an iteration count, never a wall clock. Run once per round and cached.
    """
    entropy = int.from_bytes(
        hashlib.blake2b(f"{REFERENCE_SEED_LABEL}|{n}".encode(), digest_size=32).digest(),
        "little",
    )
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    i, j = np.triu_indices(n, 1)
    best_points = hexagonal_baseline(n)
    best_points = best_points - best_points.mean(axis=0)
    best_radius = minimum_enclosing_radius(best_points) + 1.0

    for restart in range(REFERENCE_RESTARTS):
        if restart == 0:
            points, radius = best_points.copy(), best_radius
        elif rng.random() < 0.5:
            radius = best_radius * (1.0 - rng.uniform(0.001, 0.01))
            points = best_points.copy()
            scale = max(float(np.sqrt(np.einsum("pk,pk->p", points, points)).max()), 1e-9)
            points *= (radius - 1.0) / scale
            points += rng.normal(0.0, 0.05, (n, 2))
        else:
            radius = best_radius * (1.0 - rng.uniform(0.0, 0.03))
            angle = rng.uniform(0.0, 2.0 * math.pi, n)
            reach = (radius - 1.0) * np.sqrt(rng.random(n))
            points = np.column_stack([reach * np.cos(angle), reach * np.sin(angle)])

        if not _relax(points, i, j, radius, REFERENCE_SWEEPS):
            continue

        # Continuation: once a feasible layout exists, squeeze it rather than throw it
        # away. Each step shrinks the container and re-relaxes; failures halve the step.
        step = 0.01
        for _ in range(REFERENCE_CHAIN):
            achieved = minimum_enclosing_radius(points) + 1.0
            if achieved < best_radius - 1e-12:
                best_radius, best_points = achieved, points.copy()
            target = min(radius, achieved) * (1.0 - step)
            trial = points.copy()
            scale = max(float(np.sqrt(np.einsum("pk,pk->p", trial, trial)).max()), 1e-9)
            trial *= (target - 1.0) / scale
            if _relax(trial, i, j, target, REFERENCE_SWEEPS):
                points, radius = trial, target
            else:
                step *= 0.5
                if step < 1e-4:
                    break

    measured = feasible_radius(best_points)
    if isinstance(measured, str):  # pragma: no cover - belt and braces
        return hexagonal_baseline(n)
    return best_points


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class CirclePackingReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        # One instance, one reference, computed once. Every task is a restart against the
        # same problem — see HANDOFF.md section 4.
        measured = feasible_radius(reference_packing(NUM_CIRCLES).copy())
        reference_radius = measured[0] if not isinstance(measured, str) else math.inf

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("num_circles", "restart") if k in task}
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
                # competition rather than to the submission, which would make crashing
                # the scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_centres(action) if not fault else fault
            if isinstance(outcome, str):
                reason, radius, scale, ratio = (fault or outcome), 0.0, 0.0, 0.0
            else:
                measured_task = feasible_radius(outcome)
                if isinstance(measured_task, str):
                    reason, radius, scale, ratio = measured_task, 0.0, 0.0, 0.0
                else:
                    radius, scale = measured_task
                    reason = "scored"
                    # Lower is better, so the ratio is reference/submitted. Bounded above
                    # so one task cannot carry the mean; every task is required, and a
                    # rejected task contributes 0.0 rather than leaving the denominator.
                    ratio = min(5.0, reference_radius / radius) if radius > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_radius": reference_radius,
                "submitted_radius": radius,
                "feasibility_rescale": scale,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        scored_radii = [r["submitted_radius"] for r in summary if r["submitted_radius"] > 0]
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "num_circles": NUM_CIRCLES,
                "tasks": len(tasks),
                "scored": solved,
                "reference_radius": reference_radius,
                "best_submitted_radius": min(scored_radii, default=0.0),
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    CirclePackingReferee().run()
