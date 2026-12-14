"""influence_max_preferential gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Pick k seed nodes whose cascade reaches the most people, on a scale-free graph grown
by preferential attachment with a uniform edge probability. Hubs genuinely are the
right answer here — the whole game is the overlap between hubs that share their
neighbourhoods.

Under the Independent Cascade model an activated node gets one chance to activate each of
its out-neighbours, succeeding on edge (u, v) with probability p(u, v). Expected spread is
monotone and submodular, so greedy is within (1 - 1/e) of optimal — which is exactly why
this works as a competition: greedy is a known, strong, *slow* target, and the work is in
getting near it without paying for it.

Determinism, and why it is not optional
---------------------------------------
Expected spread has no closed form, so it is estimated. Fresh Monte Carlo at scoring time
would make the same submission score differently on every run: the leaderboard would
reshuffle on its own and the incumbent would be re-scored against a different objective
each round.

So the randomness is pinned to the task. The referee draws a fixed set of **live-edge graphs**
from the task RNG, which is itself derived from the platform-injected SEED and the task
index: each edge is kept independently with its own probability, and a seed set's spread in
one sample is the number of nodes reachable from it. The score is the mean over those fixed
samples. This is the standard live-edge (reachability) formulation of Independent Cascade
from Kempe, Kleinberg & Tardos section 4.1 — the same objective with its expectation
replaced by a fixed empirical average.

Two consequences, both deliberate:
  - **Common random numbers.** Every submission in a round is scored against the *same*
    draws for a given task, so two submissions differ only by their seed sets, never by
    luck. The comparison is paired.
  - **The samples stay referee-side.** The player is handed the graph and its edge
    probabilities and nothing else; it must form its own estimate of spread. Publishing the
    scored samples would turn this into a deterministic max-coverage problem whose answer
    the reference solver already computes.

Provenance: Kempe, Kleinberg & Tardos, "Maximizing the Spread of Influence through a Social
Network", KDD 2003; featured as TIG challenge c008 (tig-foundation/tig-monorepo, MIT). The
scoring is the standard live-edge formulation over a fixed, seed-derived sample set, not a
reproduction of TIG's scoring or instance generator.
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
RECORD_FORMAT = "influence_max_preferential/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 10000

CONDITION_KEYS = ("n", "attach", "edge_prob", "k", "samples")


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform-injected SEED and the task index, so the round
    regenerates identically wherever the referee runs — and every submission in the round
    meets the same graph and the same live-edge draws. Separate labels keep the graph
    stable when the diffusion sampling changes.
    """
    payload = f"apex-im-pa-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _dedup_directed(pairs: np.ndarray, n: int) -> np.ndarray:
    pairs = pairs.astype(np.int64)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if pairs.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    packed = np.unique(pairs[:, 0] * n + pairs[:, 1])
    return np.stack([packed // n, packed % n], axis=1).astype(np.int64)


def _adjacency(n: int, edges: np.ndarray, probs: np.ndarray) -> tuple[tuple, tuple]:
    """Out-adjacency of the full graph as sorted per-node arrays."""
    if edges.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return tuple(empty_i for _ in range(n)), tuple(empty_f for _ in range(n))
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    tails, heads, ps = edges[order, 0], edges[order, 1], probs[order]
    bounds = np.concatenate([[0], np.cumsum(np.bincount(tails, minlength=n))])
    nbrs = tuple(heads[bounds[v] : bounds[v + 1]].copy() for v in range(n))
    pr = tuple(ps[bounds[v] : bounds[v + 1]].copy() for v in range(n))
    return nbrs, pr


def _live_edge_sample(n: int, edges: np.ndarray, live: np.ndarray) -> tuple:
    """One live-edge graph as a tuple of per-node tuples of heads.

    Plain Python tuples rather than numpy slices: every spread evaluation walks this
    structure node by node, and traversing small tuples is several times faster than
    slicing arrays. Tuples also mean nothing downstream can mutate a sample and move a score.
    """
    kept = edges[live]
    if kept.size == 0:
        return tuple(() for _ in range(n))
    order = np.lexsort((kept[:, 1], kept[:, 0]))
    kept = kept[order]
    bounds = np.concatenate([[0], np.cumsum(np.bincount(kept[:, 0], minlength=n))])
    heads = kept[:, 1].tolist()
    return tuple(tuple(heads[bounds[v] : bounds[v + 1]]) for v in range(n))


def _reachable_count(adjacency: tuple, seeds, n: int) -> int:
    """Number of nodes reachable from `seeds` in one live-edge graph."""
    seen = bytearray(n)
    stack = []
    for s in seeds:
        if not seen[s]:
            seen[s] = 1
            stack.append(s)
    count = len(stack)
    while stack:
        u = stack.pop()
        for w in adjacency[u]:
            if not seen[w]:
                seen[w] = 1
                count += 1
                stack.append(w)
    return count


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance — graph, edge probabilities and the fixed live-edge samples."""
    n = int(conditions["n"])
    k = int(conditions["k"])
    num_samples = int(conditions["samples"])

    # Barabasi-Albert growth, then orient every link both ways. Both directions because
    # influence flows out of hubs: an undirected scale-free graph with one-way edges
    # from the newcomer would give hubs no out-degree at all and quietly turn this into
    # a different problem.
    attach = int(conditions["attach"])
    grng = _task_rng(seed, index, "preferential")
    # `repeated` is the standard BA trick: a multiset where a node appears once per
    # incident edge, so drawing uniformly from it draws proportional to degree.
    repeated = list(range(attach))
    pairs: list[tuple[int, int]] = []
    for v in range(attach, n):
        targets: set[int] = set()
        while len(targets) < attach:
            targets.add(int(repeated[int(grng.integers(len(repeated)))]))
        for t in targets:
            pairs.append((v, t))
            pairs.append((t, v))
            repeated.append(v)
            repeated.append(t)
    edges = _dedup_directed(np.array(pairs, dtype=np.int64), n)
    probs = np.full(edges.shape[0], float(conditions["edge_prob"]), dtype=np.float64)

    out_neighbours, out_probs = _adjacency(n, edges, probs)

    # The fixed live-edge graphs. Drawn once, from the task RNG, and never resampled: this
    # is what makes the score deterministic given SEED and what gives every submission in
    # the round the same draws.
    draws = _task_rng(seed, index, "live-edges").random((num_samples, edges.shape[0]))
    samples = tuple(_live_edge_sample(n, edges, draws[r] < probs) for r in range(num_samples))

    return {
        "n": n,
        "k": k,
        "edges": edges,
        "probs": probs,
        "out_neighbours": out_neighbours,
        "out_probs": out_probs,
        "samples": samples,
    }


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the graph, its edge probabilities, and the seed budget.

    NOT the live-edge samples, not the reference seed set, not the round seed. The player
    must estimate spread itself; the scored draws exist only in this sandbox.
    """
    return {
        "num_nodes": int(instance["n"]),
        "k": int(instance["k"]),
        "edges": instance["edges"].tolist(),
        "probs": instance["probs"].tolist(),
    }


def normalise_seed_set(instance: dict[str, Any], action: Any) -> list[int] | str:
    """Turn a player response into a list of distinct in-range node indices, or a reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n, k = instance["n"], instance["k"]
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

    if array.ndim == 1 and array.shape[0] == 0:
        return []
    if array.ndim != 1:
        return f"action must be a 1-D list of node indices, got shape {array.shape}"
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below. This is the bug the legacy verifier
    # had and the fix is carried forward here deliberately.
    if array.dtype.kind not in "biuf":
        return f"action must be real numeric, got dtype {array.dtype}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "node indices must be whole numbers"
    if array.size > k:
        return f"at most {k} seeds allowed, got {array.size}"
    # Range-checked before the cast: a uint64 near its maximum wraps silently into a
    # plausible int64 node index if it is cast first.
    if array.min() < 0 or array.max() >= n:
        return f"node index outside [0, {n})"
    indices = array.astype(np.int64)
    if np.unique(indices).size != indices.size:
        return "seed set contains duplicate nodes"
    return [int(i) for i in indices]


def spread(instance: dict[str, Any], seeds: list[int]) -> float:
    """Mean reachability of `seeds` over the task's fixed live-edge samples."""
    if not seeds:
        return 0.0
    n = instance["n"]
    total = 0
    for adjacency in instance["samples"]:
        total += _reachable_count(adjacency, seeds, n)
    return total / float(len(instance["samples"]))


def reference_seeds(instance: dict[str, Any]) -> list[int]:
    """DegreeDiscount (Chen, Wang & Yang, KDD 2009).

    The yardstick every task is scored against, and a real published heuristic rather than
    a straw man. Plain top-degree selection is the straw man: it piles every seed into one
    neighbourhood. DegreeDiscount subtracts the part of a node's degree already covered by
    chosen seeds, which closes much of the gap to greedy at a tiny fraction of the cost.
    What it cannot do is look past one hop — the rest of the gap is what a miner is paid for.
    """
    n, k = instance["n"], instance["k"]
    out_degree = np.array([nb.size for nb in instance["out_neighbours"]], dtype=np.float64)
    # DegreeDiscount is stated for a single uniform p; per-node mean outgoing probability
    # is the natural reading when probabilities vary by edge.
    mean_p = np.array(
        [float(pr.mean()) if pr.size else 0.0 for pr in instance["out_probs"]], dtype=np.float64
    )

    discounted = out_degree.copy()
    covered = np.zeros(n, dtype=np.float64)  # chosen in-neighbours of each node
    chosen: list[int] = []
    taken = np.zeros(n, dtype=bool)

    for _ in range(min(k, n)):
        discounted[taken] = -np.inf
        v = int(np.argmax(discounted))
        if not np.isfinite(discounted[v]):
            break
        chosen.append(v)
        taken[v] = True
        for w in instance["out_neighbours"][v].tolist():
            if taken[w]:
                continue
            covered[w] += 1.0
            d, t, p = out_degree[w], covered[w], mean_p[w]
            discounted[w] = d - 2.0 * t - (d - t) * t * p

    return sorted(chosen)


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class InfluencePreferentialReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        tasks = (ctx.config or {}).get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {key: task[key] for key in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            reference = spread(instance, reference_seeds(instance))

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

            outcome = normalise_seed_set(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0.0, 0.0
            elif not outcome:
                # An empty seed set is legal and spreads to nobody. It scores zero on
                # merit, not by rejection.
                reason, value, ratio = "empty seed set", 0.0, 0.0
                solved += 1
            else:
                reason = "scored"
                value = spread(instance, outcome)
                # Ratio to the reference, clamped above so one task cannot carry the mean.
                # Every task is required: a rejected task contributes 0.0 rather than
                # dropping out of the denominator.
                ratio = min(5.0, value / reference) if reference > 0 else 0.0
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "num_edges": int(instance["edges"].shape[0]),
                "reference_spread": reference,
                "submitted_spread": value,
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
    InfluencePreferentialReferee().run()
