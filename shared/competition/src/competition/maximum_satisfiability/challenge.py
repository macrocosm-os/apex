"""Maximum satisfiability — satisfy as many clauses of a random 3-CNF formula as possible.

A formula is a conjunction of three-literal clauses over Boolean variables. An
assignment satisfies a clause when at least one of its literals is true, and the
objective is the number of satisfied clauses. Nothing about the encoding is hard; the
difficulty is entirely in the search, and it concentrates sharply around the random
3-SAT phase transition at a clause-to-variable ratio of about 4.26, where instances stop
being easily satisfiable but are not yet obviously over-constrained.

The score range is narrow by nature: a uniformly random assignment already satisfies
7/8 of the clauses in expectation, so every sensible solver lives in the top eighth of
the scale and improvements are measured in fractions of a percent of the formula. That
is a property of the problem, not a flaw in the port, and it is why the shipped baseline
is a genuine approximation algorithm rather than a random draw.

Provenance: classic Boolean satisfiability / maximum satisfiability (Johnson 1974 for
the greedy approximation that the baseline follows; Selman, Kautz & Cohen 1994 for the
WalkSAT local search that the reference solver follows). Featured as a challenge on The
Innovation Game (tig-foundation/tig-monorepo, challenge c001, MIT licensed). Instances
use the standard uniform random 3-CNF scheme at a controlled clause-to-variable ratio
rather than copying TIG's generator, so the instances are ours while the problem is
theirs. This is the standard formulation, not a faithful reproduction of TIG's scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class MaxSatInstance:
    """One random 3-CNF formula.

    `clause_vars[c, j]` is the variable of the j-th literal of clause c, and
    `clause_signs[c, j]` is True when that literal is positive. A clause is satisfied by
    assignment `x` when `x[clause_vars[c]] == clause_signs[c]` anywhere in the row.
    """

    clause_vars: np.ndarray  # (m, 3) int64
    clause_signs: np.ndarray  # (m, 3) bool
    num_vars: int

    @property
    def num_clauses(self) -> int:
        return int(self.clause_vars.shape[0])


class MaximumSatisfiability(Challenge):
    name = "maximum_satisfiability"
    summary = "Max-SAT on random 3-CNF formulas"
    provenance = (
        "Classic Boolean satisfiability / Max-SAT (Johnson 1974 greedy approximation; "
        "Selman, Kautz & Cohen 1994 WalkSAT); featured as TIG challenge c001 "
        "(tig-foundation/tig-monorepo, MIT). Instances generated with the standard "
        "uniform random 3-CNF scheme at a controlled clause-to-variable ratio. Standard "
        "formulation, not a faithful reproduction of TIG's scoring."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        """Three regimes of random 3-SAT, not three sizes of one formula.

        The critical track is listed first because it is the flagship tier and the one
        the audit measures; the other two sit either side of the phase transition and
        reward different algorithms. Under-constrained formulas are satisfiable and the
        work is finding a satisfying assignment at all; critical formulas are where
        search cost explodes; over-constrained formulas are a genuine optimisation
        problem where no assignment satisfies everything and the margin is in the tail.
        """
        return [
            Track(
                name="critical-n600-r4.26",
                params={"num_vars": 600, "ratio": 4.26},
                description=(
                    "600 variables at the random 3-SAT phase transition (ratio 4.26). "
                    "Instances are borderline satisfiable and search cost peaks here."
                ),
            ),
            Track(
                name="large-n1200-r4.10",
                params={"num_vars": 1200, "ratio": 4.10},
                description=(
                    "1200 variables at ratio 4.10, just below the transition. Twice "
                    "the variables of the critical track and still satisfiable, so the "
                    "difficulty is scale rather than constraint tightness."
                ),
            ),
            Track(
                name="overconstrained-n800-r5.20",
                params={"num_vars": 800, "ratio": 5.20},
                description=(
                    "800 variables at ratio 5.20, past the threshold and unsatisfiable "
                    "with high probability. No "
                    "assignment satisfies every clause, so this is Max-SAT proper and "
                    "the contest is over the last few percent of clauses."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> MaxSatInstance:
        num_vars = int(track.params["num_vars"])
        ratio = float(track.params["ratio"])
        num_clauses = int(round(ratio * num_vars))

        # Separate sub-seeds: resampling polarities must not also move the variables.
        v_rng = generator(derive(seed, "clause_vars"))
        s_rng = generator(derive(seed, "clause_signs"))

        # Each clause draws three *distinct* variables, which is the standard uniform
        # random 3-CNF model. Rejection sampling rather than a per-row permutation: an
        # argsort over every variable for every clause costs orders of magnitude more
        # and buys nothing, since collisions are rare and redrawing a colliding row is
        # still uniform over distinct triples.
        clause_vars = v_rng.integers(0, num_vars, size=(num_clauses, 3), dtype=np.int64)
        for _ in range(64):
            bad = (
                (clause_vars[:, 0] == clause_vars[:, 1])
                | (clause_vars[:, 0] == clause_vars[:, 2])
                | (clause_vars[:, 1] == clause_vars[:, 2])
            )
            if not bad.any():
                break
            clause_vars[bad] = v_rng.integers(
                0, num_vars, size=(int(bad.sum()), 3), dtype=np.int64
            )
        clause_vars = np.sort(clause_vars, axis=1)
        clause_signs = s_rng.random((num_clauses, 3)) < 0.5

        return MaxSatInstance(
            clause_vars=clause_vars, clause_signs=clause_signs, num_vars=num_vars
        )

    def verify(self, instance: MaxSatInstance, solution) -> Verdict:
        """A submission is an assignment of every variable; anything else is rejected.

        Unlike a selection problem there is no natural partial answer here: a formula
        over n variables needs n truth values, so a short vector is malformed rather
        than merely bad. Rejection carries the reason so a miner who shipped the wrong
        length learns that rather than seeing an unexplained zero.
        """
        try:
            self._as_assignment(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        return Verdict.ok()

    def score(self, instance: MaxSatInstance, solution) -> float:
        """Clauses satisfied, measured above the random-assignment floor of 7m/8.

        The objective maximised is the number of satisfied clauses; the constant 7m/8 is
        subtracted so the reported value is the part of the result a solver is actually
        responsible for. A uniformly random assignment satisfies 7/8 of a 3-CNF formula
        in expectation, so without the shift every solver reports a number between
        0.875m and m, and Apex's relative-quality metric — (mine - baseline)/|baseline|
        — compresses the entire competitive range into roughly one percent. The shift is
        affine: it reorders nothing, more satisfied clauses still scores higher, and
        `satisfied = score + 7m/8` recovers the raw count, which `describe_instance`
        keeps on the dashboard.
        """
        assignment = self._as_assignment(instance, solution)
        satisfied = (assignment[instance.clause_vars] == instance.clause_signs).any(axis=1)
        return float(int(satisfied.sum()) - self.random_floor(instance))

    @staticmethod
    def random_floor(instance: MaxSatInstance) -> float:
        """Expected number of satisfied clauses under a uniformly random assignment."""
        return 7.0 * instance.num_clauses / 8.0

    def baseline(self, instance: MaxSatInstance) -> np.ndarray:
        """Jeroslow-Wang greedy: the textbook approximation, not a straw man.

        Clauses are weighted 2^-len, the best-scoring literal over the *remaining*
        clauses is fixed true, satisfied clauses are dropped and the opposite literal is
        struck from the clauses that survive. That shrinking step is what separates this
        from counting literals once: short clauses become urgent as the assignment
        fills in, exactly as in a DPLL branching heuristic.

        It beats a random assignment comfortably and it is deterministic, so the board
        opens against a real algorithm. What it cannot do is revisit a decision, which
        is the headroom the reference solver below exploits.
        """
        num_vars = instance.num_vars
        clause_vars = instance.clause_vars
        clause_signs = instance.clause_signs

        active = np.ones(instance.num_clauses, dtype=bool)
        # live[c, j] is False once literal j of clause c has been falsified.
        live = np.ones(clause_vars.shape, dtype=bool)
        assignment = np.zeros(num_vars, dtype=bool)
        assigned = np.zeros(num_vars, dtype=bool)

        flat_vars = clause_vars.reshape(-1)
        flat_signs = clause_signs.reshape(-1)
        # Literal index: 2*var for a negative literal, 2*var + 1 for a positive one.
        flat_literals = flat_vars * 2 + flat_signs.astype(np.int64)

        for _ in range(num_vars):
            remaining = live.sum(axis=1)
            usable = active & (remaining > 0)
            if not usable.any():
                break
            # Jeroslow-Wang weight: 2^-|clause|, broadcast to every live literal in it.
            weights = np.where(usable, np.exp2(-remaining.astype(np.float64)), 0.0)
            flat_weights = np.repeat(weights, 3) * live.reshape(-1)
            scores = np.bincount(flat_literals, weights=flat_weights, minlength=2 * num_vars)
            scores[np.repeat(assigned, 2)] = 0.0
            best = int(np.argmax(scores))
            if scores[best] <= 0.0:
                break

            var, value = best // 2, bool(best % 2)
            assignment[var] = value
            assigned[var] = True

            occurs = clause_vars == var
            satisfies = occurs & (clause_signs == value)
            active &= ~satisfies.any(axis=1)
            # The opposite literal can never help again; strike it so the weights see it.
            live &= ~(occurs & ~satisfies)

        return assignment

    def describe_instance(self, instance: MaxSatInstance) -> dict:
        return {
            "num_vars": instance.num_vars,
            "num_clauses": instance.num_clauses,
            "ratio": round(instance.num_clauses / instance.num_vars, 3),
            "random_floor": self.random_floor(instance),
        }

    @staticmethod
    def _as_assignment(instance: MaxSatInstance, solution) -> np.ndarray:
        """Normalise a submission into a boolean assignment of length `num_vars`."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - ragged or exotic inputs
            raise ValueError(f"solution is not array-like: {type(solution).__name__}") from exc

        if array.dtype == bool:
            if array.ndim != 1 or array.size != instance.num_vars:
                raise ValueError(
                    f"assignment must have shape ({instance.num_vars},), got {array.shape}"
                )
            return array
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"solution must be numeric or boolean, got dtype {array.dtype}")
        if array.ndim != 1:
            raise ValueError(f"assignment must be 1-D, got shape {array.shape}")
        if array.size != instance.num_vars:
            raise ValueError(
                f"assignment must cover all {instance.num_vars} variables, got {array.size}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("assignment contains NaN or infinity")
        if not np.all(np.isin(array, (0, 1))):
            raise ValueError("assignment entries must be 0/1 or boolean")
        return array.astype(bool)


def _unit_offsets(instance: MaxSatInstance) -> tuple[np.ndarray, np.ndarray]:
    """CSR-style occurrence lists: for each literal, the clauses it appears in."""
    num_literals = 2 * instance.num_vars
    literals = (instance.clause_vars * 2 + instance.clause_signs.astype(np.int64)).reshape(-1)
    clauses = np.repeat(np.arange(instance.num_clauses, dtype=np.int64), 3)
    order = np.argsort(literals, kind="stable")
    sorted_clauses = clauses[order]
    counts = np.bincount(literals, minlength=num_literals)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return sorted_clauses, offsets


def stronger_solver(instance: MaxSatInstance) -> np.ndarray:
    """WalkSAT from the greedy start — the competition's own proof of headroom.

    Not shipped to miners. Greedy fixes every variable once and never looks back, so the
    clauses it sacrifices early stay sacrificed. WalkSAT repairs exactly that: pick an
    unsatisfied clause, flip the variable in it that breaks fewest currently-satisfied
    clauses, and take a random literal instead with probability `noise` to escape local
    optima. Incremental occurrence lists keep each flip proportional to the number of
    clauses the flipped variable touches rather than to the whole formula.
    """
    challenge = MaximumSatisfiability()
    assignment = challenge.baseline(instance).copy()

    clause_vars = instance.clause_vars
    clause_signs = instance.clause_signs
    num_clauses = instance.num_clauses
    occ_clauses, occ_offsets = _unit_offsets(instance)

    # Deterministic noise: derived from the formula itself, never from global state.
    rng = generator(derive(bytes(32), "walksat"))
    noise = 0.40
    max_flips = 1500 * instance.num_vars

    def satisfied_counts(x: np.ndarray) -> np.ndarray:
        return (x[clause_vars] == clause_signs).sum(axis=1).astype(np.int64)

    true_count = satisfied_counts(assignment)
    unsat = list(np.flatnonzero(true_count == 0))
    position = {int(c): i for i, c in enumerate(unsat)}

    best_assignment = assignment.copy()
    best_unsat = len(unsat)
    since_improvement = 0
    restart_after = 25 * instance.num_vars

    vars_list = clause_vars.tolist()
    occ_list = occ_clauses.tolist()
    off_list = occ_offsets.tolist()
    true_list = true_count.tolist()
    assign_list = assignment.tolist()

    def literal(var: int, value: bool) -> int:
        return var * 2 + (1 if value else 0)

    # Random draws come in blocks: one call per flip into numpy would dominate runtime.
    block = 4096
    choices = rng.random(block)
    picks = rng.integers(0, 1 << 30, size=block)
    cursor = 0

    for _ in range(max_flips):
        if not unsat:
            break
        if cursor >= block:
            choices = rng.random(block)
            picks = rng.integers(0, 1 << 30, size=block)
            cursor = 0
        coin = choices[cursor]
        pick = int(picks[cursor])
        cursor += 1

        clause = unsat[pick % len(unsat)]
        candidates = vars_list[clause]

        flip_var, best_break = candidates[0], None
        for var in candidates:
            # Breaking a clause means removing its *only* true literal.
            lit = literal(var, assign_list[var])
            broken = 0
            for idx in range(off_list[lit], off_list[lit + 1]):
                if true_list[occ_list[idx]] == 1:
                    broken += 1
                    if best_break is not None and broken >= best_break:
                        break
            if best_break is None or broken < best_break:
                flip_var, best_break = var, broken

        # Selman-Kautz-Cohen: take a free flip whenever one exists, otherwise flip the
        # least damaging variable, except with probability `noise`, where a random
        # variable of the clause is taken instead so the search can leave a basin.
        if best_break and coin < noise:
            flip_var = candidates[pick % 3]

        old_value = assign_list[flip_var]
        new_value = not old_value
        assign_list[flip_var] = new_value

        losing = literal(flip_var, old_value)
        for idx in range(off_list[losing], off_list[losing + 1]):
            c = occ_list[idx]
            true_list[c] -= 1
            if true_list[c] == 0:
                position[c] = len(unsat)
                unsat.append(c)

        gaining = literal(flip_var, new_value)
        for idx in range(off_list[gaining], off_list[gaining + 1]):
            c = occ_list[idx]
            if true_list[c] == 0:
                # Remove from the unsat list by swapping the tail into its slot.
                i = position.pop(c)
                last = unsat.pop()
                if last != c:
                    unsat[i] = last
                    position[last] = i
            true_list[c] += 1

        if len(unsat) < best_unsat:
            best_unsat = len(unsat)
            best_assignment = np.array(assign_list, dtype=bool)
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= restart_after:
                # Over-constrained formulas have no satisfying assignment, so a plain
                # walk drifts away from the good region and never returns. Restarting
                # from the incumbent turns the walk into an optimiser: it keeps the
                # best assignment found and explores around it instead of from wherever
                # the noise happened to leave it.
                since_improvement = 0
                assign_list = best_assignment.tolist()
                true_list = satisfied_counts(best_assignment).tolist()
                unsat = [i for i, t in enumerate(true_list) if t == 0]
                position = {c: i for i, c in enumerate(unsat)}

    if not unsat:
        return np.array(assign_list, dtype=bool)
    return best_assignment
