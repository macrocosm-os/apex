"""set_cover_staircase gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the instance generator and the traps it
plants, the reference solver and the scoring rule. Drives the player over the per-job
network and writes /data/result.json plus one record per task.

The task is minimum-weight set cover: given a universe of elements and a collection of
weighted sets, pick a sub-collection whose union is the whole universe and whose total
weight is as small as possible. Lower weight is better.

The reason this is a competition and not a solved problem is that the textbook greedy rule
— repeatedly take the set with the best weight-per-newly-covered-element — is a ln(n)
approximation, and these instances are built so that factor is visible rather than
theoretical. Greedy commits to a set because it is a bargain *now*; the elements it leaves
behind can then only be mopped up by sets priced for a job they are no longer doing.

Instance family for this competition: the staircase family: a cascade of flat-priced trap sets, each a bargain at the moment greedy weighs it and a rip-off one step later. This is the classical tight example for the ln(n) bound, randomised. Escaping it means abandoning a whole chain of commitments at once — undoing one link leaves a scatter that costs more to patch than the link did.

Provenance: minimum weight set cover is classical (Karp 1972). The greedy rule is Chvatal,
"A Greedy Heuristic for the Set-Covering Problem", Math. of OR 4(3), 1979. The instance
families are ours — a randomised near-miss ("shadow") construction and a randomised version
of the classical ln(n)-tight ("staircase") example — not a reproduction of any published
benchmark.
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
RECORD_FORMAT = "set_cover_staircase/1"

#: Which traps this competition's generator plants. One of the three families; the other
#: two are separate competitions, because the repair move that escapes one does not escape
#: the other.
FAMILY = "staircase"

#: Cost charged per element by a "fair price" set. Everything else is priced off it.
UNIT = 100

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2000

#: Hard caps on the reference solver's search. An unbounded reference solver is the main way
#: a scoring run hangs; these are the numbers the timeout arithmetic was measured against.
REFERENCE_MAX_PASSES = 6
REFERENCE_MAX_REMOVALS_PER_PASS = 120

#: Density exponents the reference's construction phase tries: `weight / new_count ** alpha`
#: at alpha = 1 is plain Chvatal greedy, and the neighbours are the cheapest honest way to
#: give it more than one shot.
REFERENCE_ALPHAS = (1.0, 0.9, 1.15)


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the round
    regenerates identically in the referee wherever it runs, and a miner who cannot see the
    seed cannot precompute the draw. Separate labels keep the element partition stable when
    the trap sampling changes.
    """
    payload = f"apex-setcover-staircase-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _csr(sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.array([s.size for s in sets], dtype=np.int64)
    ptr = np.zeros(sizes.size + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    flat = np.concatenate(sets) if sets else np.array([], dtype=np.int64)
    return ptr, flat.astype(np.int64)


def _block_sizes(rng: np.random.Generator, total: int, count: int, minimum: int = 4) -> np.ndarray:
    """Split `total` into `count` positive block sizes, jittered but never degenerate."""
    raw = rng.random(count) + 0.6
    sizes = np.maximum(minimum, np.floor(raw / raw.sum() * total).astype(np.int64))
    # Reconcile the rounding drift against the first blocks, keeping every size >= minimum.
    drift = total - int(sizes.sum())
    i = 0
    while drift != 0:
        step = 1 if drift > 0 else -1
        if step < 0 and sizes[i % count] <= minimum:
            i += 1
            continue
        sizes[i % count] += step
        drift -= step
        i += 1
    return sizes


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one set-cover instance from the round seed and the task's conditions."""
    m = int(conditions["num_elements"])
    num_blocks = int(conditions["num_blocks"])
    noise_sets = int(conditions["noise_sets"])
    trap_rounds = int(conditions.get("trap_rounds", 5))

    perm_rng = _task_rng(seed, index, "permutation")
    struct_rng = _task_rng(seed, index, "structure")
    noise_rng = _task_rng(seed, index, "noise")

    order = perm_rng.permutation(m).astype(np.int64)
    sizes = _block_sizes(perm_rng, m, num_blocks)
    bounds = np.zeros(num_blocks + 1, dtype=np.int64)
    np.cumsum(sizes, out=bounds[1:])
    blocks = [np.sort(order[bounds[b] : bounds[b + 1]]) for b in range(num_blocks)]

    sets: list[np.ndarray] = []
    weights: list[int] = []

    def add(members: np.ndarray, weight: float) -> None:
        sets.append(np.unique(np.asarray(members).astype(np.int64)))
        weights.append(max(1, int(round(weight))))

    # The honest cover: one fairly priced set per block. Every element is covered by exactly
    # one of these, so a feasible solution always exists and its cost is the reference point
    # every trap below is priced against. Rate-jittered, so the planted cover is not
    # uniformly priced — without the jitter it is the unmistakable optimum of every instance
    # and the board tops out the day someone finds it.
    for block in blocks:
        add(block, UNIT * block.size * float(struct_rng.uniform(0.95, 1.10)))

    _add_fragments(struct_rng, blocks, add)
    if FAMILY in ("shadow", "mixed"):
        _add_shadow_traps(struct_rng, blocks, add)
    if FAMILY in ("staircase", "mixed"):
        _add_staircase_traps(struct_rng, blocks, trap_rounds, add)

    # Decoy noise. Priced above the fair rate so it never forms a cheap cover on its own,
    # but cheap enough per-element while plenty is uncovered that a repair guided only by
    # density will pick it up.
    all_elements = np.arange(m, dtype=np.int64)
    for _ in range(noise_sets):
        size = int(noise_rng.integers(max(3, m // 120), max(6, m // 25)))
        members = noise_rng.choice(all_elements, size=size, replace=False)
        add(members, UNIT * size * float(noise_rng.uniform(1.02, 1.6)))

    ptr, flat = _csr(sets)
    return {
        "num_elements": m,
        "num_sets": len(sets),
        "weights": np.array(weights, dtype=np.int64),
        "sets_ptr": ptr,
        "sets_elems": flat,
    }


def _add_fragments(rng: np.random.Generator, blocks: list[np.ndarray], add) -> None:
    """Two cheap part-covers per block, which may or may not be worth combining.

    Priced so that two fragments together can undercut the block's own set — but only when
    their overlap happens to be small and the block's set happens to be dear. Which blocks
    those are is drawn per instance, so the planted per-block cover is not the obvious
    optimum of every instance.
    """
    for block in blocks:
        if block.size < 10 or rng.random() > 0.7:
            continue
        share = float(rng.uniform(0.55, 0.70))
        size = int(block.size * share)
        first = rng.choice(block, size=size, replace=False)
        second = rng.choice(block, size=size, replace=False)
        rate = float(rng.uniform(0.62, 0.80))
        add(first, UNIT * first.size * rate)
        add(second, UNIT * second.size * rate)


def _add_shadow_traps(rng: np.random.Generator, blocks: list[np.ndarray], add) -> None:
    """A near-miss set per block, plus the overpriced patch its orphans need.

    The shadow beats the block's honest set on density, so greedy takes it; the one or two
    elements it skipped are then only reachable through a patch priced for a much bigger
    job. Paying both costs more than having paid once for the block.
    """
    for block in blocks:
        if block.size < 6 or rng.random() > 0.8:
            continue
        orphan_count = 1 if rng.random() < 0.65 else 2
        orphans = rng.choice(block, size=orphan_count, replace=False)
        shadow = np.setdiff1d(block, orphans)
        add(shadow, UNIT * shadow.size * float(rng.uniform(0.74, 0.84)))
        for orphan in orphans:
            # The patch carries the orphan and a handful of its own block-mates, so it is
            # worthless once the shadow has been taken and still the cheapest route to the
            # orphan at that point.
            companions = rng.choice(shadow, size=min(shadow.size, 3), replace=False)
            add(
                np.concatenate([[orphan], companions]),
                UNIT * block.size * float(rng.uniform(0.34, 0.48)),
            )


def _add_staircase_traps(rng: np.random.Generator, blocks: list[np.ndarray], rounds: int, add) -> None:
    """A chain of flat-priced sets, each a bargain exactly once.

    Every trap in the chain carries the same weight regardless of how much it covers. The
    first is genuinely good value; each later one covers a fraction of what is left at the
    same price, which still beats the honest sets' density at that moment because their
    coverage has been eaten too. Greedy walks the whole chain and pays for it.

    `span` is the brake on this family. A trap that scatters across every block leaves a
    survivor in all of them, so greedy ends up buying nearly every honest set anyway on top
    of the chain — the full ln(n) blow-up, which is more headroom than a competition wants.
    Restricting each link to a subset of the blocks leaves the untouched ones efficient.
    """
    span = float(rng.uniform(0.45, 0.62))
    rho = float(rng.uniform(0.45, 0.60))
    touched = rng.permutation(len(blocks))[: max(2, int(len(blocks) * span))]
    pool = np.sort(np.concatenate([blocks[int(b)] for b in touched]))

    # Flat price: every link costs the same however little it covers. Priced just under the
    # honest rate for what the FIRST link covers, so the chain starts.
    flat = float(rng.uniform(0.70, 0.90)) * UNIT * pool.size * rho

    remaining = pool.copy()
    for _ in range(rounds):
        if remaining.size < 12:
            break
        take = max(6, int(remaining.size * rho))
        chosen = rng.choice(remaining, size=min(take, remaining.size), replace=False)
        add(chosen, flat)
        remaining = np.setdiff1d(remaining, chosen)


def members(instance: dict[str, Any], index: int) -> np.ndarray:
    """Elements of set `index`, as an int64 array."""
    lo, hi = int(instance["sets_ptr"][index]), int(instance["sets_ptr"][index + 1])
    return instance["sets_elems"][lo:hi]


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the instance, and nothing else about the round.

    Built field by field rather than by handing over the instance object, so no ground truth
    — which sets are traps, which are the planted honest cover, the reference solver's
    answer, the seed — can ride along by accident. The sets arrive in generator order, which
    the miner must treat as meaningless: it is not a ranking.
    """
    return {
        "num_elements": instance["num_elements"],
        "weights": instance["weights"].tolist(),
        "sets": [members(instance, i).tolist() for i in range(instance["num_sets"])],
    }


def normalise_selection(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into sorted unique set indices, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit. Both a list of indices and a 0/1 indicator over all sets are
    accepted: rejecting a correct answer over its spelling wastes a submission fee.
    """
    n = instance["num_sets"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex, dict, set, frozenset)):
        return f"solution must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001
        return "solution could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"solution must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"solution must be 1-D, got shape {array.shape}"
    if array.size == 0:
        return "empty selection covers no elements"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "solution contains NaN or infinity"

    unique = np.unique(array)
    if array.size == n and np.all(np.isin(unique, (0, 1))):
        picked = np.flatnonzero(array.astype(np.int64)).astype(np.int64)
        return picked if picked.size else "empty selection covers no elements"

    if not np.all(array == np.floor(array)):
        return "set index list must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid index.
    if array.min() < 0 or array.max() >= n:
        return f"set index outside [0, {n})"
    indices = array.astype(np.int64)
    if indices.size != np.unique(indices).size:
        return "set index list contains duplicates"
    return np.sort(indices)


def check_covered(instance: dict[str, Any], chosen: np.ndarray) -> str:
    """Return "" if the selection covers the universe, else a reason."""
    covered = np.zeros(instance["num_elements"], dtype=bool)
    for index in chosen:
        covered[members(instance, int(index))] = True
    missing = int(instance["num_elements"] - int(covered.sum()))
    if missing:
        first = int(np.flatnonzero(~covered)[0])
        return f"{missing} element(s) uncovered, first is element {first}"
    return ""


def cover_weight(instance: dict[str, Any], chosen: np.ndarray) -> float:
    return float(instance["weights"][chosen].sum())


# --------------------------------------------------------------------------- solvers


def _new_counts(instance: dict[str, Any], covered: np.ndarray) -> np.ndarray:
    """How many still-uncovered elements each set would bring in, for every set at once."""
    uncovered = (~covered[instance["sets_elems"]]).astype(np.int64)
    ptr = instance["sets_ptr"]
    counts = np.add.reduceat(uncovered, ptr[:-1])
    # reduceat folds a zero-length run into the next one; no set here is empty, but a
    # generator change must not silently corrupt the greedy rule.
    counts[np.diff(ptr) == 0] = 0
    return counts


def greedy_cover(
    instance: dict[str, Any],
    alpha: float = 1.0,
    forbidden: np.ndarray | None = None,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Chvatal greedy: repeatedly take the best weight-per-new-element set.

    `alpha` tilts the density rule to `weight / new_count ** alpha`; `forbidden` masks sets
    out of consideration, which is what makes the repair move below possible.
    """
    covered = np.zeros(instance["num_elements"], dtype=bool)
    chosen: list[int] = []
    if start is not None:
        for index in start:
            covered[members(instance, int(index))] = True
            chosen.append(int(index))

    available = np.ones(instance["num_sets"], dtype=bool)
    if forbidden is not None and len(forbidden):
        available[forbidden] = False
    if chosen:
        available[np.array(chosen, dtype=np.int64)] = False

    weights = instance["weights"].astype(np.float64)
    while not covered.all():
        counts = _new_counts(instance, covered)
        usable = available & (counts > 0)
        if not usable.any():
            # No remaining set helps. The honest per-block sets make this impossible unless
            # the caller forbade them, and the caller copes.
            break
        safe = np.where(usable, counts, 1).astype(np.float64)
        ratio = weights / (safe**alpha)
        ratio[~usable] = np.inf
        pick = int(np.argmin(ratio))
        chosen.append(pick)
        available[pick] = False
        covered[members(instance, pick)] = True
    return np.sort(np.array(chosen, dtype=np.int64))


def prune_redundant(instance: dict[str, Any], cover: np.ndarray) -> np.ndarray:
    """Drop sets the rest of the cover already makes unnecessary, dearest first."""
    if cover.size == 0:
        return cover
    counts = np.zeros(instance["num_elements"], dtype=np.int64)
    for index in cover:
        counts[members(instance, int(index))] += 1

    keep = [int(i) for i in cover]
    for index in sorted(keep, key=lambda i: -int(instance["weights"][i])):
        mem = members(instance, index)
        if np.all(counts[mem] > 1):
            counts[mem] -= 1
            keep.remove(index)
    return np.sort(np.array(keep, dtype=np.int64))


def reference_cover(instance: dict[str, Any]) -> np.ndarray:
    """Greedy at three density exponents, then remove-and-repair.

    This is the yardstick every task is scored against, and it is deliberately a real
    algorithm. The move plain greedy lacks is destructive: take a chosen set out, forbid it,
    re-cover what that exposed, and prune. On the shadow family that swaps a shadow-plus-
    patch pair back for the block's honest set; on the staircase family it unwinds a link of
    the chain — which cannot be done one link at a time, so the second candidate rebuilds
    from scratch with the link banned.

    Work is capped by REFERENCE_MAX_PASSES and REFERENCE_MAX_REMOVALS_PER_PASS. Every
    candidate is scored from the CSR layout with vectorised counts rather than by
    re-simulating coverage set by set; that is what keeps a 200-task round in the low
    minutes instead of hours.
    """
    best: np.ndarray | None = None
    best_weight = float("inf")
    for alpha in REFERENCE_ALPHAS:
        cover = prune_redundant(instance, greedy_cover(instance, alpha=alpha))
        weight = cover_weight(instance, cover)
        if weight < best_weight:
            best, best_weight = cover, weight
    assert best is not None
    cover = best

    banned: list[int] = []
    for _ in range(REFERENCE_MAX_PASSES):
        improved = False
        # Dearest first: the expensive commitments are where a trap's cost sits.
        order = sorted((int(i) for i in cover), key=lambda i: -int(instance["weights"][i]))
        live = {int(i) for i in cover}

        for victim in order[:REFERENCE_MAX_REMOVALS_PER_PASS]:
            if victim not in live:
                continue
            forbid = np.array(banned + [victim], dtype=np.int64)
            kept = np.array([int(i) for i in cover if int(i) != victim], dtype=np.int64)
            candidates = [
                # Move 1 — local repair: keep everything else, re-cover only what the
                # removal exposed. This is what unpicks a shadow-plus-patch pair.
                prune_redundant(instance, greedy_cover(instance, 1.0, forbid, kept)),
                # Move 2 — ban and rebuild from nothing. A staircase chain cannot be unpicked
                # one link at a time; banning the link flips the whole walk onto the honest
                # sets at once.
                prune_redundant(instance, greedy_cover(instance, 1.0, forbid, None)),
            ]
            for candidate in candidates:
                weight = cover_weight(instance, candidate)
                if weight < best_weight - 1e-9 and not check_covered(instance, candidate):
                    cover, best_weight = candidate, weight
                    live = {int(i) for i in cover}
                    improved = True
                    if victim not in live:
                        # The ban paid off, so keep it: re-admitting the set next pass just
                        # walks back into the same trap.
                        banned.append(victim)
                    break
        if not improved:
            break
    return cover


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class StaircaseSetCoverReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ('num_elements', 'num_blocks', 'trap_rounds', 'noise_sets')}
            instance = build_instance(ctx.seed, index, conditions)
            reference = cover_weight(instance, reference_cover(instance))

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

            outcome = normalise_selection(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0.0, 0.0
            else:
                uncovered = check_covered(instance, outcome)
                if uncovered:
                    reason, value, ratio = uncovered, 0.0, 0.0
                else:
                    value = cover_weight(instance, outcome)
                    if value <= 0.0:
                        reason, ratio = "cover has zero weight", 0.0
                    else:
                        reason = "scored"
                        # Lower weight is better, so the ratio is reference/submission: a
                        # cover cheaper than the reference scores above 1. Bounded above so
                        # one task cannot carry the mean, and every task is required — a
                        # rejected task contributes 0.0 rather than leaving the denominator.
                        ratio = min(5.0, reference / value)
                        solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_weight": reference,
                "submitted_weight": value,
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
    StaircaseSetCoverReferee().run()
