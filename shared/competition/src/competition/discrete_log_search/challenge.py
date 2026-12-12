"""Discrete logarithm search — recover x from g^x using as few group operations as possible.

A small prime-order (or smooth composite-order) subgroup of the multiplicative group of
integers modulo a prime. You are given the group's order and two elements, `g` and
`h = g^x`, and you must return `x`. What is scored is not whether you found it — anything
that does not verify is rejected outright — but **how many group operations you spent
finding it.** Lower is better.

Group operations are the unit because they are the unit the literature uses for generic
discrete-log algorithms, and because they are machine-independent: a faster laptop does
not buy a better score.

**The oracle runs in a separate process, and that is the load-bearing design decision.**
An earlier version of this competition carried the group on the instance, in the
submission's own address space, with the modulus on a private attribute. A submission
that read it solved the logarithm directly, was charged nothing, and scored a perfect
1.000 against the honest baseline's 0.500 — demonstrated, not hypothesised. No
in-process hardening can fix that: anything in the submission's process is the
submission's. So the group, the secret, and the operation counter all live in a spawned
child (`openkit.remote`, `group.py`), the submission holds a proxy over a pipe, and the
count it is scored on is made where it cannot reach. See `openkit/remote.py` for the
threat model, including why sealing is one-shot and why `spawn` rather than `fork`.

Provenance: inspired by **Yukon's CurveSmash ECDLP tracks (Eigen Labs)**, which run
discrete-logarithm search as a competitive track. This is the **standard Pollard-rho
formulation on a reduced-size multiplicative group**, written from the textbook problem
statement — **not a faithful reproduction of CurveSmash, whose scoring is not public.**
The underlying algorithms are Pollard (1978) for rho and Pohlig & Hellman (1978) for the
smooth-order decomposition; the group sizes here are deliberately tiny, chosen so a
competent solver finishes in seconds. This is a search-efficiency competition, not
cryptanalysis, and nothing here bears on the security of any deployed system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.remote import BudgetExceeded, OracleServer, RemoteOracle
from .group import (
    expected_operations,
    isqrt_floor,
    subgroup_factors,
)

#: The verbs the child serves. Everything the group can do, and nothing else.
ORACLE_METHODS = ("mul", "square", "power", "generator", "target", "identity")

_FACTORY = ("competition.discrete_log_search.group", "build_backend")
_COST = ("competition.discrete_log_search.group", "operation_cost")

@dataclass(frozen=True)
class DiscreteLogInstance:
    """One discrete-log instance.

    `oracle` is a proxy to the group, which lives in another process. `order` and
    `order_factors` are public: every generic algorithm needs them, and neither lets
    anyone compute in the group.

    `baseline_oracle` is a second, independent proxy to the same group, used only by
    `Challenge.baseline`. The two are separate because sealing is one-shot per oracle:
    the referee scores the baseline, which seals that oracle, and the submission then
    starts from a clean counter of its own. By the time any submission code runs the
    baseline's oracle is already sealed, so it will do no work for anyone.
    """

    oracle: RemoteOracle
    baseline_oracle: RemoteOracle
    order: int
    order_factors: tuple[int, ...]
    expected_ops: int
    field_bits: int = 0

    @property
    def budget(self) -> int:
        return self.oracle.budget


class DiscreteLogSearch(Challenge):
    name = "discrete_log_search"
    summary = "Discrete logarithm search, scored in group operations"
    provenance = (
        "Inspired by Yukon's CurveSmash ECDLP tracks (Eigen Labs). Standard Pollard-rho "
        "formulation on a reduced-size multiplicative group, written from the textbook "
        "problem statement (Pollard 1978; Pohlig & Hellman 1978) — NOT a faithful "
        "reproduction of CurveSmash, whose scoring is not public. Group sizes are "
        "deliberately tiny so a competent solver finishes in seconds; this is a "
        "search-efficiency competition, not cryptanalysis."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="prime-q26",
                params={"factor_bits": (26,), "cofactor_bits": 18},
                description=(
                    "A single prime-order subgroup of about 2^26 elements. Pure cycle "
                    "search: nothing to decompose, so every operation saved comes from "
                    "the walk itself. The warm-up tier."
                ),
            ),
            Track(
                name="smooth-n48",
                params={"factor_bits": (24, 24), "cofactor_bits": 16},
                description=(
                    "Order is a product of two 24-bit primes. A generic cycle search "
                    "over the whole group is hopeless; splitting the problem across the "
                    "two subgroups is the only way in, and how the walk is run inside "
                    "each one decides the score."
                ),
            ),
            Track(
                name="prime-q30",
                params={"factor_bits": (30,), "cofactor_bits": 20},
                description=(
                    "A single prime-order subgroup of about 2^30 elements. Same shape as "
                    "the warm-up and sixteen times the search space, so constant "
                    "factors in the walk are what separates submissions. The hard tier."
                ),
            ),
        ]

    # ------------------------------------------------------------------ instances

    def generate_instance(self, seed: bytes, track: Track) -> DiscreteLogInstance:
        """Build the public half here; the secret half is derived in the oracle child.

        Only the factorisation of the order is computed in this process, because only
        it is public. The modulus, the generator, the target and the secret logarithm
        are derived inside `group.build_backend`, which runs in the spawned child and
        is never imported alongside submission code. The referee therefore never holds
        the secret either — which matters, because the submission runs in the referee's
        process and `gc.get_objects()` would otherwise be enough.

        Two oracles are built, not one. Both address the same group; they differ only in
        who uses them. Sealing is one-shot per oracle, so the baseline needs its own or
        scoring the baseline would leave nothing for the submission to spend.
        """
        factor_bits = tuple(int(b) for b in track.params["factor_bits"])
        cofactor_bits = int(track.params["cofactor_bits"])

        factors = subgroup_factors(seed, factor_bits)
        order = 1
        for factor in factors:
            order *= factor

        expected = expected_operations(factors)
        # Twelve times what a textbook walk needs. Generous enough that a slow but
        # honest solver is never cut off, tight enough that a non-converging one is
        # stopped before it eats the evaluation window.
        budget = 12 * expected + 10_000
        public = {"order": order, "order_factors": factors}

        def build() -> RemoteOracle:
            server = OracleServer(
                factory_module=_FACTORY[0],
                factory_attr=_FACTORY[1],
                factory_args=(seed, factor_bits, cofactor_bits),
                methods=ORACLE_METHODS,
                budget=budget,
                cost_ref=_COST,
            )
            return RemoteOracle(server, ORACLE_METHODS, public)

        return DiscreteLogInstance(
            oracle=build(),
            baseline_oracle=build(),
            order=order,
            order_factors=factors,
            expected_ops=expected,
            # The field's bit length is public and useful for sizing a walk, and it is
            # derivable from the order and the track's own published cofactor width, so
            # publishing it gives away nothing the track description does not.
            field_bits=order.bit_length() + cofactor_bits,
        )

    # ------------------------------------------------------------------ contract

    def verify(self, instance: DiscreteLogInstance, solution) -> Verdict:
        """Accept an integer logarithm that actually verifies. Never raises.

        The check is made by **sealing** the submission's oracle: the child freezes the
        operation count and answers the verification question in the same one-shot step.
        That pairing is deliberate. A verification verb the submission could call on its
        own would be a free guess, and a free guess is a brute-force search; sealing
        makes the guess cost the whole instance, because the oracle does no further work
        afterwards.

        A returned logarithm that does not satisfy `g^x == h` is **infeasible**, not
        merely badly scored. Without that, the cheapest submission on a competition
        scored by effort spent would be one that spends none and returns nothing useful.
        """
        try:
            claimed = self._as_integer(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - submissions are hostile
            return Verdict.reject(f"unreadable solution: {type(exc).__name__}: {exc}")

        try:
            _, ok = instance.oracle.seal(claimed)
        except Exception as exc:  # noqa: BLE001 - a broken channel is not a crash
            return Verdict.reject(f"could not check the logarithm: {type(exc).__name__}: {exc}")
        if not ok:
            return Verdict.reject("claimed logarithm does not verify: g^x != h")
        return Verdict.ok()

    def score(self, instance: DiscreteLogInstance, solution) -> float:
        """Group operations spent. Lower is better.

        The number comes from the oracle's child process, which counted it, and the
        count is frozen at the moment of sealing. Effort is a property of the search and
        not of the answer, so there is nothing in `solution` to measure.

        Which oracle is read follows from the referee's fixed order: it scores the
        baseline first, which seals the baseline's oracle, and scores the submission
        second. Asking the child whether an oracle is sealed, rather than keeping a flag
        in this process, is the point — a flag here would be a flag the submission could
        set.
        """
        del solution
        if not instance.baseline_oracle.is_sealed():
            operations, _ = instance.baseline_oracle.seal(None)
            return float(operations)
        operations, _ = instance.oracle.seal(None)
        return float(operations)

    def baseline(self, instance: DiscreteLogInstance) -> int:
        """Pohlig-Hellman decomposition with Pollard rho and Floyd cycle detection.

        The textbook pairing, and a real algorithm rather than a straw man: it is what a
        competent implementer writes, it is asymptotically optimal for a generic group,
        and it solves every track well inside the budget. Where it loses is the constant
        factor — Floyd's two-pointer cycle detection evaluates the walk three times per
        step, and two of those evaluations are redundant.

        Runs against `baseline_oracle`, so the submission's counter is untouched.
        """
        return _pohlig_hellman(instance.baseline_oracle, instance.order_factors, instance.order, _rho_floyd)

    def describe_instance(self, instance: DiscreteLogInstance) -> dict:
        return {
            "order": str(instance.order),
            "factor_bits": [int(f).bit_length() for f in instance.order_factors],
            "field_bits": instance.field_bits,
            "expected_ops": instance.expected_ops,
            "budget_ops": instance.budget,
        }

    @staticmethod
    def _as_integer(instance: DiscreteLogInstance, solution) -> int:
        """Normalise a submission into a plain integer logarithm."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, bool):
            raise ValueError("solution must be an integer logarithm, got bool")
        if isinstance(solution, (str, bytes, bytearray, dict, set, list, tuple)):
            raise ValueError(
                f"solution must be a single integer logarithm, got {type(solution).__name__}"
            )
        if isinstance(solution, np.ndarray):
            if solution.ndim != 0:
                raise ValueError(f"solution must be a scalar, got shape {solution.shape}")
            solution = solution.item()
        if isinstance(solution, float) or isinstance(solution, np.floating):
            value = float(solution)
            if not np.isfinite(value):
                raise ValueError("solution is NaN or infinity")
            if value != int(value):
                raise ValueError("solution must be an integer")
            solution = int(value)
        if isinstance(solution, (np.integer, int)):
            claimed = int(solution)
        else:
            raise ValueError(f"solution must be an integer, got {type(solution).__name__}")
        if claimed < 0 or claimed >= instance.order:
            raise ValueError(f"logarithm out of range [0, {instance.order})")
        return claimed


# ---------------------------------------------------------------------- solvers


def _invert(value: int, modulus: int) -> int | None:
    try:
        return pow(value % modulus, -1, modulus)
    except ValueError:
        return None


def _crt(residues: list[int], moduli: list[int]) -> int:
    """Combine residues modulo pairwise-coprime moduli."""
    total, product = 0, 1
    for residue, modulus in zip(residues, moduli):
        inverse = _invert(product, modulus)
        assert inverse is not None, "moduli must be pairwise coprime"
        shift = (residue - total) * inverse % modulus
        total += product * shift
        product *= modulus
    return total % product


def _pohlig_hellman(oracle, factors, order: int, walk) -> int:
    """Project into each prime-order subgroup, solve there, and recombine.

    Takes the oracle rather than the instance, because an instance now carries two of
    them and the caller must say which one it is spending.

    On the single-prime tracks this degenerates to one call to `walk`, which costs two
    projections' worth of exponentiation and nothing else.
    """
    factors = list(factors)

    if len(factors) == 1:
        return walk(oracle, oracle.generator(), oracle.target(), factors[0]) % order

    residues = []
    for factor in factors:
        exponent = order // factor
        sub_g = oracle.power(oracle.generator(), exponent)
        sub_h = oracle.power(oracle.target(), exponent)
        residues.append(walk(oracle, sub_g, sub_h, factor) % factor)
    return _crt(residues, factors) % order


def _step(
    oracle, factor: int, g: int, h: int, state: tuple[int, int, int]
) -> tuple[int, int, int]:
    """One step of the standard three-branch rho walk, partitioned by handle.

    `g` and `h` are the generator and target *of the subgroup being searched*, which on
    a composite-order track are projections rather than the instance's own g and h.
    """
    element, a, b = state
    branch = element % 3
    if branch == 0:
        return oracle.mul(element, g), (a + 1) % factor, b
    if branch == 1:
        return oracle.square(element), (2 * a) % factor, (2 * b) % factor
    return oracle.mul(element, h), a, (b + 1) % factor


def _start(oracle, factor: int, g: int, h: int, attempt: int) -> tuple[int, int, int]:
    """A deterministic, attempt-dependent starting point `g^a h^b`."""
    a = (1 + 7919 * attempt) % factor
    b = (1 + 104_729 * attempt) % factor
    element = oracle.mul(oracle.power(g, a), oracle.power(h, b))
    return element, a, b


def _solve_collision(factor: int, left: tuple[int, int, int], right: tuple[int, int, int]) -> int | None:
    """Turn `g^a1 h^b1 == g^a2 h^b2` into the logarithm, when the relation is invertible."""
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
    """How far a single rho attempt may run before it is abandoned and restarted.

    Collision time concentrates tightly around 1.25*sqrt(factor); twenty times that is
    far enough out that a restart is essentially only ever triggered by the degenerate
    `b1 == b2` relation, not by bad luck in the walk.
    """
    return 20 * isqrt_floor(factor) + 64


def _rho_floyd(oracle, g: int, h: int, factor: int) -> int:
    """Pollard rho with Floyd cycle detection — the baseline's inner loop.

    Floyd advances a slow pointer once and a fast pointer twice per iteration, so each
    iteration costs three group operations and only the collision between the two
    pointers is ever observed.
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


def _rho_brent(oracle, g: int, h: int, factor: int) -> int:
    """Pollard rho with Brent's cycle detection — one walk evaluation per step.

    Brent keeps a stationary reference point and doubles the distance it is allowed to
    travel, so the walk is evaluated once per step instead of three times. The number of
    steps to detection rises a little; the number of group operations falls a lot.
    """
    if factor == 1:
        return 0
    for attempt in range(8):
        reference = _start(oracle, factor, g, h, attempt)
        current = _step(oracle, factor, g, h, reference)
        power = lam = 1
        steps = 0
        cap = _walk_cap(factor)
        while reference[0] != current[0] and steps < cap:
            if power == lam:
                reference = current
                power *= 2
                lam = 0
            current = _step(oracle, factor, g, h, current)
            lam += 1
            steps += 1
        if reference[0] == current[0]:
            answer = _solve_collision(factor, reference, current)
            if answer is not None:
                return answer
    raise RuntimeError("rho failed to find a usable collision")  # pragma: no cover


def stronger_solver(instance: DiscreteLogInstance) -> int:
    """Pohlig-Hellman with Brent cycle detection — the competition's headroom proof.

    Not shipped to miners. Same asymptotics as the baseline and the same decomposition;
    the only change is how a collision is detected, which is where most of the baseline's
    operations go. If this could not beat the baseline, the competition would be scoring
    something that cannot be improved and should not be deployed.

    Work is bounded by the oracle's own operation budget, so this cannot run away during
    the audit's five-instance headroom check.
    """
    return _pohlig_hellman(instance.oracle, instance.order_factors, instance.order, _rho_brent)
