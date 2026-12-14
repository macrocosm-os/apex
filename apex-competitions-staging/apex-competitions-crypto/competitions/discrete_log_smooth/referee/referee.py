"""discrete_log_smooth gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the modulus, the generator's actual residue,
the secret logarithm, the operation counter, the reference solver and the scoring rule. The
player reaches the group ONLY through the gym_v1 action protocol, from a different sandbox
on a per-job network.

The task: a subgroup of the multiplicative group of integers modulo a prime, whose order is
a product of SEVERAL moderate primes. The player is told the group's order and its
factorisation — public, because every generic discrete-log algorithm needs them — and is
handed opaque HANDLES for the generator `g` and the target `h = g^x`. It must return `x`.

A smooth order is a different problem, not a smaller one. A cycle search over the whole
group costs sqrt(order) and is hopeless here; projecting into each prime-order subgroup,
solving there and recombining by the Chinese remainder theorem (Pohlig-Hellman) costs the
sum of the subgroup square roots instead. Getting the decomposition right is most of the
score; how each subgroup is then searched is the rest. What is scored is not whether it found `x`
(anything that does not verify scores zero) but HOW MANY GROUP OPERATIONS it spent finding
it, as a ratio to what the reference solver spent.

Group operations are the unit because they are the unit the literature uses for generic
discrete-log algorithms, and because they are machine-independent: a faster host does not
buy a better score.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

from pathlib import Path

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "discrete_log_smooth/1"

#: The verbs the oracle serves. Everything the group can do, and nothing else.
OPS = ("mul", "square", "power")

#: Interaction bounds. All three are BOUNDARIES, not scored quantities: they decide whether
#: a task's interaction was still running, never how much it was worth. Nothing in raw_score
#: is measured in wall-clock time.
MAX_STEPS_PER_TASK = 256
MAX_OPS_PER_BATCH = 262_144
TASK_WALL_BUDGET_S = 12.0
DEADLINE_MS = 2000

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


# ----------------------------------------------------------------------------- primitives


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin, valid well past any modulus this competition builds."""
    if n < 2:
        return False
    for small in _MR_BASES:
        if n % small == 0:
            return n == small
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for base in _MR_BASES:
        value = pow(base, d, n)
        if value in (1, n - 1):
            continue
        for _ in range(s - 1):
            value = value * value % n
            if value == n - 1:
                break
        else:
            return False
    return True


def _next_prime(start: int) -> int:
    candidate = start | 1
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. The submission
    never sees the seed and cannot predict a future round's groups.
    """
    payload = f"apex-dlog-smooth-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _random_bits(rng: np.random.Generator, bits: int) -> int:
    """A deterministic integer with exactly `bits` significant bits."""
    raw = 0
    for word in rng.integers(0, 2**32, size=(bits + 31) // 32, dtype=np.int64):
        raw = (raw << 32) | int(word)
    raw &= (1 << bits) - 1
    return raw | (1 << (bits - 1))


def expected_operations(factors: tuple[int, ...]) -> int:
    """Roughly what a textbook Pohlig-Hellman-plus-rho run costs. Public."""
    return sum(4 * math.isqrt(f) for f in factors) + 64 * len(factors)


def operation_cost(name: str, exponent: int = 0) -> int:
    """What each verb costs, charged BEFORE the verb runs.

    `power` is priced as the square-and-multiply the caller would have written out of `mul`
    and `square` themselves, so routing an exponentiation through the oracle is neither a
    discount nor a penalty — it is only fewer round trips.
    """
    if name in ("mul", "square"):
        return 1
    if name == "power":
        e = int(exponent)
        if e <= 0:
            return 1
        return max(1, 2 * e.bit_length() - 1)
    return 1


# --------------------------------------------------------------------------------- oracle


class GroupOracle:
    """A subgroup of (Z/pZ)*, addressed only through opaque handles, with a counter.

    This object lives in the REFEREE sandbox. The modulus, the generator's residue and the
    secret logarithm are attributes of an object in a process the submission has no path to:
    the submission's only channel is the gym_v1 action protocol, which exposes `mul`,
    `square` and `power` over handles and nothing else.

    A handle is a keyed BLAKE2b digest of the element, not an index: equal elements get
    equal handles, which is how a cycle search detects a collision, and consecutive
    discoveries get unrelated handles, which is what keeps a walk's branch function a
    pseudo-random partition rather than a cycle in discovery order.
    """

    def __init__(self, seed: int, index: int, factor_bits: tuple[int, ...], cofactor_bits: int) -> None:
        prime_rng = _task_rng(seed, index, "primes")
        factors: list[int] = []
        for bits in factor_bits:
            while True:
                candidate = _next_prime(_random_bits(prime_rng, bits))
                if candidate not in factors:
                    factors.append(candidate)
                    break
        self.factors = tuple(sorted(factors))
        order = 1
        for factor in self.factors:
            order *= factor
        self.order = order

        field_rng = _task_rng(seed, index, "field")
        secret_rng = _task_rng(seed, index, "secret")

        # p = order * cofactor + 1, prime. The cofactor must be even: `order` is a product
        # of odd primes, so an odd cofactor makes p even and the search never ends.
        cofactor = (_random_bits(field_rng, cofactor_bits) | 1) + 1
        while True:
            p = order * cofactor + 1
            if _is_prime(p):
                break
            cofactor += 2
        self._p = p
        self.field_bits = p.bit_length()

        self._g = self._find_generator(p, order, self.factors, cofactor)
        # A secret non-zero in every subgroup, so no task is solved by projection alone.
        while True:
            x = int(secret_rng.integers(2, order - 1))
            if all(x % factor != 0 for factor in self.factors):
                break
        self._x = x
        self._h = pow(self._g, x, p)

        self._key = hashlib.blake2b(f"handles|{seed}|{index}".encode(), digest_size=16).digest()
        self._values: dict[int, int] = {}
        self._handles: dict[int, int] = {}
        self.ops = 0
        self.sealed = False

    @staticmethod
    def _find_generator(p: int, order: int, factors: tuple[int, ...], cofactor: int) -> int:
        for base in range(2, 1000):
            g = pow(base, cofactor, p)
            if g == 1:
                continue
            if any(pow(g, order // factor, p) == 1 for factor in factors):
                continue
            return g
        raise RuntimeError("no generator found")  # pragma: no cover

    # -- handles ------------------------------------------------------------

    def _handle(self, value: int) -> int:
        existing = self._handles.get(value)
        if existing is not None:
            return existing
        digest = hashlib.blake2b(
            value.to_bytes((value.bit_length() + 7) // 8 or 1, "little"),
            key=self._key,
            digest_size=8,
        ).digest()
        handle = int.from_bytes(digest, "little")
        self._handles[value] = handle
        self._values[handle] = value
        return handle

    def _value(self, handle: Any) -> int:
        """Resolve a handle. A handle the oracle never issued is not an element."""
        try:
            return self._values[int(handle)]
        except (KeyError, TypeError, ValueError, OverflowError):
            raise LookupError("not a handle from this oracle") from None

    def fresh_counter(self) -> None:
        """Zero the counter and forget every handle but g, h and the identity.

        Called between the reference run and the submission run. Forgetting the handles is
        what stops a submission from stumbling onto an element the reference discovered;
        guessing a 64-bit handle is infeasible anyway, but the table should not be a free
        dictionary of elements either.
        """
        self.ops = 0
        self.sealed = False
        self._values = {}
        self._handles = {}

    # -- public, free ------------------------------------------------------

    @property
    def generator_handle(self) -> int:
        return self._handle(self._g)

    @property
    def target_handle(self) -> int:
        return self._handle(self._h)

    @property
    def identity_handle(self) -> int:
        return self._handle(1)

    # -- charged verbs -----------------------------------------------------

    def mul(self, left: Any, right: Any) -> int:
        self.ops += operation_cost("mul")
        return self._handle(self._value(left) * self._value(right) % self._p)

    def square(self, element: Any) -> int:
        self.ops += operation_cost("square")
        value = self._value(element)
        return self._handle(value * value % self._p)

    def power(self, element: Any, exponent: Any) -> int:
        e = int(exponent) % self.order
        self.ops += operation_cost("power", e)
        return self._handle(pow(self._value(element), e, self._p))

    def seal(self, claimed: int) -> bool:
        """Freeze the counter and answer the verification question in the same step.

        The pairing is deliberate. A verification verb a submission could call freely would
        be a free guess, and a free guess is a brute-force search. Sealing makes the guess
        cost the whole task: the oracle does no further work afterwards.
        """
        self.sealed = True
        try:
            value = int(claimed) % self.order
        except (TypeError, ValueError, OverflowError):
            return False
        return pow(self._g, value, self._p) == self._h


# ------------------------------------------------------------------- reference solver


def _invert(value: int, modulus: int) -> int | None:
    try:
        return pow(value % modulus, -1, modulus)
    except ValueError:
        return None


def _crt(residues: list[int], moduli: list[int]) -> int:
    total, product = 0, 1
    for residue, modulus in zip(residues, moduli):
        inverse = _invert(product, modulus)
        if inverse is None:  # pragma: no cover - moduli are distinct primes
            raise RuntimeError("moduli must be pairwise coprime")
        shift = (residue - total) * inverse % modulus
        total += product * shift
        product *= modulus
    return total % product


def _step(oracle: GroupOracle, factor: int, g: int, h: int, state: tuple[int, int, int]):
    """One step of the standard three-branch rho walk, partitioned by handle."""
    element, a, b = state
    branch = element % 3
    if branch == 0:
        return oracle.mul(element, g), (a + 1) % factor, b
    if branch == 1:
        return oracle.square(element), (2 * a) % factor, (2 * b) % factor
    return oracle.mul(element, h), a, (b + 1) % factor


def _start(oracle: GroupOracle, factor: int, g: int, h: int, attempt: int):
    a = (1 + 7919 * attempt) % factor
    b = (1 + 104_729 * attempt) % factor
    return oracle.mul(oracle.power(g, a), oracle.power(h, b)), a, b


def _solve_collision(factor: int, left, right) -> int | None:
    _, a1, b1 = left
    _, a2, b2 = right
    denominator = (b2 - b1) % factor
    if denominator == 0:
        return None
    inverse = _invert(denominator, factor)
    if inverse is None:
        return None
    return (a1 - a2) * inverse % factor


def _walk_cap(factor: int) -> int:
    return 20 * math.isqrt(factor) + 64


def _rho_floyd(oracle: GroupOracle, g: int, h: int, factor: int) -> int:
    """Pollard rho with Floyd cycle detection — the reference solver's inner loop.

    Floyd advances a slow pointer once and a fast pointer twice per iteration, so each
    iteration costs three group operations and only the slow/fast collision is ever seen.
    That constant factor is exactly what a submission is being invited to beat.
    """
    if factor == 1:
        return 0
    for attempt in range(8):
        slow = fast = _start(oracle, factor, g, h, attempt)
        for _ in range(_walk_cap(factor)):
            slow = _step(oracle, factor, g, h, slow)
            fast = _step(oracle, factor, g, h, _step(oracle, factor, g, h, fast))
            if slow[0] == fast[0]:
                answer = _solve_collision(factor, slow, fast)
                if answer is not None:
                    return answer
                break
    raise RuntimeError("rho failed to find a usable collision")  # pragma: no cover


def reference_solve(oracle: GroupOracle) -> int:
    """Pohlig-Hellman decomposition with Pollard rho and Floyd cycle detection.

    The textbook pairing, and a real algorithm rather than a straw man: it is what a
    competent implementer writes, it is asymptotically optimal for a generic group, and it
    solves every task well inside the budget. Where it loses is the constant factor.
    """
    factors = list(oracle.factors)
    if len(factors) == 1:
        return _rho_floyd(oracle, oracle.generator_handle, oracle.target_handle, factors[0]) % oracle.order
    residues = []
    for factor in factors:
        exponent = oracle.order // factor
        sub_g = oracle.power(oracle.generator_handle, exponent)
        sub_h = oracle.power(oracle.target_handle, exponent)
        residues.append(_rho_floyd(oracle, sub_g, sub_h, factor) % factor)
    return _crt(residues, factors) % oracle.order


# ------------------------------------------------------------------ action normalisation


def _resolve(argument: Any, scratch: list[int | None], oracle: GroupOracle) -> int:
    """Turn one op argument into a handle. Raises LookupError on anything else.

    An argument is either an integer handle the oracle issued, or the string "r<i>" naming
    the output of op `i` earlier in the SAME batch. Intra-batch references are what make a
    non-adaptive algorithm (a baby-step chain, a giant-step chain) expressible in one round
    trip; they buy no operations, every referenced op was charged when it ran.
    """
    if isinstance(argument, bool):
        raise LookupError("bool is not a handle")
    if isinstance(argument, str):
        if not argument.startswith("r"):
            raise LookupError("string argument must be a back-reference 'r<i>'")
        try:
            position = int(argument[1:])
        except ValueError:
            raise LookupError("malformed back-reference") from None
        if position < 0 or position >= len(scratch) or scratch[position] is None:
            raise LookupError("back-reference out of range or to a failed op")
        return int(scratch[position])
    if isinstance(argument, (int, np.integer)):
        oracle._value(argument)  # raises LookupError if the oracle never issued it
        return int(argument)
    raise LookupError(f"argument must be a handle or 'r<i>', got {type(argument).__name__}")


def apply_ops(oracle: GroupOracle, ops: Any, budget: int) -> tuple[list[int | None], str]:
    """Run a batch of oracle ops, charging each before it runs.

    Returns the per-op results (None where an op was rejected or unaffordable) and a note.
    Nothing in here raises on a hostile batch: a malformed op is a null result, not an
    exception, because an exception escaping into play_game would be a referee failure
    charged to the competition rather than to the submission.
    """
    results: list[int | None] = []
    if ops is None:
        return results, ""
    if not isinstance(ops, (list, tuple)):
        return results, f"ops must be a list, got {type(ops).__name__}"
    if len(ops) > MAX_OPS_PER_BATCH:
        return results, f"batch of {len(ops)} ops exceeds the {MAX_OPS_PER_BATCH} limit"

    note = ""
    for op in ops:
        if oracle.sealed:
            note = note or "oracle sealed"
            results.append(None)
            continue
        if not isinstance(op, (list, tuple)) or not op or not isinstance(op[0], str):
            results.append(None)
            continue
        name = op[0]
        try:
            if name == "mul" and len(op) == 3:
                cost = operation_cost("mul")
                if oracle.ops + cost > budget:
                    note = note or "operation budget exhausted"
                    results.append(None)
                    continue
                results.append(oracle.mul(_resolve(op[1], results, oracle), _resolve(op[2], results, oracle)))
            elif name == "square" and len(op) == 2:
                cost = operation_cost("square")
                if oracle.ops + cost > budget:
                    note = note or "operation budget exhausted"
                    results.append(None)
                    continue
                results.append(oracle.square(_resolve(op[1], results, oracle)))
            elif name == "power" and len(op) == 3:
                exponent = op[2]
                if isinstance(exponent, bool) or not isinstance(exponent, (int, np.integer)):
                    results.append(None)
                    continue
                e = int(exponent) % oracle.order
                if oracle.ops + operation_cost("power", e) > budget:
                    note = note or "operation budget exhausted"
                    results.append(None)
                    continue
                results.append(oracle.power(_resolve(op[1], results, oracle), e))
            else:
                results.append(None)
        except LookupError:
            results.append(None)
        except Exception:  # noqa: BLE001 - hostile input must never reach play_game
            results.append(None)
    return results, note


def normalise_answer(oracle: GroupOracle, answer: Any) -> int | str:
    """Normalise a claimed logarithm into a plain integer, or return a rejection reason."""
    if answer is None:
        return "no answer returned"
    if isinstance(answer, bool):
        return "answer must be an integer logarithm, got bool"
    if isinstance(answer, (str, bytes, bytearray, dict, set, list, tuple)):
        return f"answer must be a single integer logarithm, got {type(answer).__name__}"
    if isinstance(answer, np.ndarray):
        if answer.ndim != 0:
            return f"answer must be a scalar, got shape {answer.shape}"
        # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger
        # and would pass that test, then raise on the cast below.
        if answer.dtype.kind not in "biuf":
            return f"answer must be numeric, got dtype {answer.dtype}"
        answer = answer.item()
    if isinstance(answer, (float, np.floating)):
        value = float(answer)
        if not math.isfinite(value):
            return "answer is NaN or infinity"
        if value != int(value):
            return "answer must be a whole number"
        answer = int(value)
    if not isinstance(answer, (int, np.integer)):
        return f"answer must be an integer, got {type(answer).__name__}"
    claimed = int(answer)
    if claimed < 0 or claimed >= oracle.order:
        return f"answer outside [0, {oracle.order})"
    return claimed


def observation_for(oracle: GroupOracle, budget: int, step: int, results, note: str) -> dict[str, Any]:
    """What the player is given. Public group data, its own results, and nothing else.

    Built field by field from primitives. The oracle object is never handed over, so the
    modulus, the generator's residue and the secret logarithm cannot ride along in a field
    nobody looked at.
    """
    return {
        "step": step,
        "order": int(oracle.order),
        "order_factors": [int(f) for f in oracle.factors],
        "field_bits": int(oracle.field_bits),
        "generator": int(oracle.generator_handle),
        "target": int(oracle.target_handle),
        "identity": int(oracle.identity_handle),
        "results": [None if r is None else int(r) for r in results],
        "note": note,
        "ops_spent": int(oracle.ops),
        "ops_remaining": int(max(0, budget - oracle.ops)),
        "steps_remaining": int(MAX_STEPS_PER_TASK - step),
        "max_ops_per_batch": MAX_OPS_PER_BATCH,
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class DiscreteLogReferee(Referee):
    #: Overridden per competition by the fixture's conditions; see build_oracle.
    cofactor_bits_default = 16

    def build_oracle(self, seed: int, index: int, conditions: dict[str, Any]) -> GroupOracle:
        factor_bits = tuple(int(b) for b in conditions["factor_bits"])
        cofactor_bits = int(conditions.get("cofactor_bits", self.cofactor_bits_default))
        return GroupOracle(seed, index, factor_bits, cofactor_bits)

    def run_task(self, player: PlayerClient, oracle: GroupOracle, budget: int) -> tuple[Any, str, int]:
        """Drive one task's interaction. Returns (answer, fault, steps_used).

        Every exception the transport or a hostile response can raise is caught here and
        turned into a fault string. Nothing escapes into play_game.
        """
        deadline = time.monotonic() + TASK_WALL_BUDGET_S
        results: list[int | None] = []
        note = ""
        for step in range(MAX_STEPS_PER_TASK):
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                return None, "task wall-clock budget exhausted", step
            observation = observation_for(oracle, budget, step, results, note)
            call_deadline = int(min(DEADLINE_MS, max(50, remaining_s * 1000)))
            try:
                action = player.act(observation=observation, deadline_ms=call_deadline)
            except PlayerError as exc:
                return None, f"player fault: {exc}", step
            except Exception as exc:  # noqa: BLE001
                # A malformed body, a reset connection, a decode failure. A referee crash
                # here would be charged to the competition rather than to the submission,
                # which would make crashing the scorer pay better than answering badly.
                return None, f"player fault: {type(exc).__name__}", step

            if not isinstance(action, dict):
                return None, f"action must be an object, got {type(action).__name__}", step

            if "ops" in action and action["ops"] is not None:
                results, note = apply_ops(oracle, action["ops"], budget)
            else:
                results, note = [], ""

            if "answer" in action and action["answer"] is not None:
                return action["answer"], "", step + 1
            if oracle.ops >= budget:
                note = "operation budget exhausted"
        return None, "no answer within the step limit", MAX_STEPS_PER_TASK

    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        try:
            player.reset(match_id=ctx.match_id, player_index=0, seed=0, config={})
        except Exception:  # noqa: BLE001 - a player that cannot reset simply scores zeros
            pass

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        scored = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("factor_bits", "cofactor_bits") if k in task}
            oracle = self.build_oracle(ctx.seed, index, conditions)
            # Twelve times what a textbook walk needs. Generous enough that a slow but
            # honest solver is never cut off, tight enough that a non-converging one is
            # stopped before it eats the evaluation window.
            budget = 12 * expected_operations(oracle.factors) + 10_000

            reference_x = reference_solve(oracle)
            reference_ops = oracle.ops
            reference_ok = oracle.seal(reference_x)
            oracle.fresh_counter()

            answer, fault, steps_used = self.run_task(player, oracle, budget)
            submitted_ops = oracle.ops

            if fault:
                reason, ratio, verified = fault, 0.0, False
            else:
                outcome = normalise_answer(oracle, answer)
                if isinstance(outcome, str):
                    oracle.seal(0)
                    reason, ratio, verified = outcome, 0.0, False
                else:
                    verified = oracle.seal(outcome)
                    if not verified:
                        reason, ratio = "claimed logarithm does not verify: g^x != h", 0.0
                    else:
                        reason = "scored"
                        # Ratio of the reference solver's effort to the submission's.
                        # Bounded above so one task cannot carry the mean, and every task
                        # is required: a failed task contributes 0.0 rather than dropping
                        # out of the denominator.
                        ratio = min(5.0, reference_ops / max(1, submitted_ops))
                        scored += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_ops": reference_ops,
                "reference_verified": reference_ok,
                "submitted_ops": submitted_ops,
                "verified": verified,
                "steps_used": steps_used,
                "budget_ops": budget,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if scored else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": scored,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    DiscreteLogReferee().run()
