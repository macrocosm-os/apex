"""Discrete logarithm search — recover x from g^x using as few group operations as possible.

A small prime-order (or smooth composite-order) subgroup of the multiplicative group of
integers modulo a prime. You are given the group's order and two elements, `g` and
`h = g^x`, and you must return `x`. What is scored is not whether you found it — anything
that does not verify is rejected outright — but **how many group operations you spent
finding it.** Lower is better.

Group operations are the unit because they are the unit the literature uses for generic
discrete-log algorithms, and because they are machine-independent: a faster laptop does
not buy a better score. Operations are counted by a `GroupOracle` carried on the
instance, which is the only way to multiply two group elements: group elements are handed
out as opaque handles and the modulus is never published, so there is nothing to compute
with outside it.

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

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24, which covers every modulus here."""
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


class OracleBudgetExceeded(RuntimeError):
    """Raised when a solver spends more group operations than the instance allows.

    The cap exists so one runaway submission cannot eat the whole evaluation window. It
    is generous — many times what a competent solver needs — so hitting it means a
    solver is not converging, and the instance is scored infeasible rather than left to
    run.
    """


class GroupOracle:
    """Counted access to a group whose arithmetic you cannot do yourself.

    Elements are **handles**: opaque integers with no arithmetic meaning. The only
    operations are the ones below, and each counts against your score. The modulus and
    the element values behind the handles are not published, so the handle you get back
    from `mul` is the only evidence you have that two walks met.

    `__slots__` is not decoration: the audit's determinism check compares instances
    structurally, and it compares objects without a `__dict__` through `__eq__`. Slots
    plus the `__eq__` below are what let an oracle be compared by its parameters.

    **Known limitation, stated plainly.** Scoring work by a counted oracle assumes the
    solver goes through the oracle. In a single Python process nothing can enforce that:
    a determined submission can reach the private attributes here, recover the modulus
    and compute off the books. Closing that properly needs the group to live outside the
    submission's address space, which the current harness does not provide. The design
    raises the cost of cheating well above the cost of solving honestly, and the
    competition's docs say so rather than implying a guarantee that is not there.
    """

    __slots__ = ("_p", "_q", "_g", "_h", "_key", "_values", "_handles", "_ops", "_budget", "order")

    def __init__(self, p: int, order: int, g: int, h: int, key: bytes, budget: int) -> None:
        self._p = p
        self._q = order
        self._g = g
        self._h = h
        self._key = key
        self._values: dict[int, int] = {}
        self._handles: dict[int, int] = {}
        self._ops = 0
        self._budget = budget
        #: The order of the group. Public: generic algorithms need it, and knowing it
        #: does not let you multiply anything.
        self.order = order

    # -- handles ------------------------------------------------------------

    def _handle(self, value: int) -> int:
        """Intern a group element and return its handle.

        The handle is a keyed hash of the element, not its position in a table. Two
        equal elements always get the same handle, which is how a solver detects a
        collision; consecutive discoveries get unrelated handles, which matters because
        rho-style walks partition the group by the handle and a handle derived from
        discovery order would make that partition a cycle rather than a pseudo-random
        map.
        """
        existing = self._handles.get(value)
        if existing is not None:
            return existing
        digest = hashlib.blake2b(
            value.to_bytes((value.bit_length() + 7) // 8 or 1, "little"),
            key=self._key,
            digest_size=10,
        ).digest()
        handle = int.from_bytes(digest, "little")
        self._handles[value] = handle
        self._values[handle] = value
        return handle

    def _value(self, handle) -> int:
        try:
            value = self._values[int(handle)]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"not a handle from this oracle: {handle!r}") from None
        return value

    def _charge(self, count: int = 1) -> None:
        self._ops += count
        if self._ops > self._budget:
            raise OracleBudgetExceeded(
                f"group operation budget exhausted: {self._ops} > {self._budget}"
            )

    # -- public API ---------------------------------------------------------

    def generator(self) -> int:
        """Handle of `g`. Free."""
        return self._handle(self._g)

    def target(self) -> int:
        """Handle of `h = g^x`, the element whose logarithm you must find. Free."""
        return self._handle(self._h)

    def identity(self) -> int:
        """Handle of the group identity. Free."""
        return self._handle(1)

    def mul(self, left, right) -> int:
        """Multiply two elements. **Costs one operation.**"""
        a, b = self._value(left), self._value(right)
        self._charge()
        return self._handle(a * b % self._p)

    def square(self, element) -> int:
        """Square an element. **Costs one operation.**"""
        a = self._value(element)
        self._charge()
        return self._handle(a * a % self._p)

    def power(self, element, exponent: int) -> int:
        """Raise an element to an integer power by square-and-multiply.

        Charged honestly: one operation per squaring and one per multiplication, which
        is what the same exponentiation would cost you if you wrote it with `mul` and
        `square` yourself.
        """
        exponent = int(exponent) % self._q
        if exponent < 0:
            exponent += self._q
        result = self.identity()
        base = element
        while exponent:
            if exponent & 1:
                result = self.mul(result, base)
            exponent >>= 1
            if exponent:
                base = self.square(base)
        return result

    @property
    def ops(self) -> int:
        """Operations spent since the last time the referee read the counter."""
        return self._ops

    @property
    def budget(self) -> int:
        return self._budget

    # -- referee-side -------------------------------------------------------

    def _take_ops(self) -> int:
        """Read and reset the counter. Referee only."""
        spent, self._ops = self._ops, 0
        return spent

    def _verifies(self, claimed: int) -> bool:
        """Recompute g^claimed and compare with h. Uncounted: this is the referee's cost."""
        return pow(self._g, int(claimed) % self._q, self._p) == self._h

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroupOracle):
            return NotImplemented
        return (self._p, self._q, self._g, self._h, self._key, self._ops) == (
            other._p,
            other._q,
            other._g,
            other._h,
            other._key,
            other._ops,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"GroupOracle(order={self.order}, ops={self._ops}, budget={self._budget})"


@dataclass
class DiscreteLogInstance:
    """One discrete-log instance.

    `oracle` is the only way to touch the group. `order` is the group's order and
    `order_factors` its prime factorisation — both public, because every generic
    algorithm needs them and neither lets you compute in the group.
    """

    oracle: GroupOracle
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
                name="prime-q32",
                params={"factor_bits": (32,), "cofactor_bits": 20},
                description=(
                    "A single prime-order subgroup of about 2^32 elements. Same shape as "
                    "the warm-up and sixty-four times the search space, so constant "
                    "factors in the walk are what separates submissions. The hard tier."
                ),
            ),
        ]

    # ------------------------------------------------------------------ instances

    def generate_instance(self, seed: bytes, track: Track) -> DiscreteLogInstance:
        factor_bits = tuple(int(b) for b in track.params["factor_bits"])
        cofactor_bits = int(track.params["cofactor_bits"])

        prime_rng = generator(derive(seed, "primes"))
        field_rng = generator(derive(seed, "field"))
        secret_rng = generator(derive(seed, "secret"))

        factors: list[int] = []
        for index, bits in enumerate(factor_bits):
            while True:
                candidate = _next_prime(self._random_bits(prime_rng, bits))
                if candidate not in factors:
                    factors.append(candidate)
                    break
            del index

        order = 1
        for factor in factors:
            order *= factor

        # p = order * cofactor + 1, prime. The cofactor must be even: `order` is a
        # product of odd primes, so an odd cofactor makes p even and the search below
        # would never terminate. Searching upward from a seeded start keeps this
        # deterministic while still varying the field across instances.
        cofactor = (int(self._random_bits(field_rng, cofactor_bits)) | 1) + 1
        while True:
            p = order * cofactor + 1
            if _is_prime(p):
                break
            cofactor += 2

        g = self._subgroup_generator(p, order, factors, cofactor)

        # A secret that is non-zero in every subgroup, so no track is accidentally
        # solved by the projection step alone.
        while True:
            x = int(secret_rng.integers(2, order - 1))
            if all(x % factor != 0 for factor in factors):
                break
        h = pow(g, x, p)

        expected = sum(4 * self._isqrt(factor) for factor in factors) + 64 * len(factors)
        oracle = GroupOracle(
            p=p,
            order=order,
            g=g,
            h=h,
            key=derive(seed, "handles")[:16],
            # Twelve times what a textbook walk needs. Generous enough that a slow but
            # honest solver is never cut off, tight enough that a non-converging one is
            # stopped before it eats the evaluation window.
            budget=12 * expected + 10_000,
        )
        return DiscreteLogInstance(
            oracle=oracle,
            order=order,
            order_factors=tuple(sorted(factors)),
            expected_ops=expected,
            field_bits=int(p.bit_length()),
        )

    @staticmethod
    def _random_bits(rng: np.random.Generator, bits: int) -> int:
        """A deterministic integer with exactly `bits` significant bits."""
        chunks = (bits + 31) // 32
        raw = 0
        for word in rng.integers(0, 2**32, size=chunks, dtype=np.int64):
            raw = (raw << 32) | int(word)
        raw &= (1 << bits) - 1
        return raw | (1 << (bits - 1))

    @staticmethod
    def _subgroup_generator(p: int, order: int, factors: list[int], cofactor: int) -> int:
        """An element of order exactly `order`, found by deterministic ascent."""
        for base in range(2, 1000):
            g = pow(base, cofactor, p)
            if g == 1:
                continue
            if any(pow(g, order // factor, p) == 1 for factor in factors):
                continue
            return g
        raise RuntimeError("no generator found")  # pragma: no cover - unreachable in practice

    @staticmethod
    def _isqrt(value: int) -> int:
        root = int(value**0.5)
        while root * root > value:
            root -= 1
        while (root + 1) * (root + 1) <= value:
            root += 1
        return root

    # ------------------------------------------------------------------ contract

    def verify(self, instance: DiscreteLogInstance, solution) -> Verdict:
        """Accept an integer logarithm that actually verifies. Never raises.

        The recomputation is the point: a returned logarithm that does not satisfy
        `g^x == h` is **infeasible**, not merely badly scored. Without that, the cheapest
        submission on a competition scored by effort spent would be one that spends no
        effort and returns nothing useful.
        """
        try:
            claimed = self._as_integer(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - submissions are hostile
            return Verdict.reject(f"unreadable solution: {type(exc).__name__}: {exc}")

        try:
            ok = instance.oracle._verifies(claimed)
        except Exception as exc:  # noqa: BLE001 - defensive; _verifies is pure arithmetic
            return Verdict.reject(f"could not check the logarithm: {type(exc).__name__}: {exc}")
        if not ok:
            return Verdict.reject("claimed logarithm does not verify: g^x != h")
        return Verdict.ok()

    def score(self, instance: DiscreteLogInstance, solution) -> float:
        """Group operations spent since the counter was last read. Lower is better.

        **This reads and resets a counter**, which is unusual for a `score` and is worth
        being explicit about. Effort is a property of the search, not of the answer, so
        there is nothing in `solution` to measure; the oracle is what knows. The referee
        runs the baseline, scores it, runs the submission, scores it — in that order, on
        a freshly generated instance each time — so each read returns exactly the
        operations of the run that preceded it.
        """
        del solution
        return float(instance.oracle._take_ops())

    def baseline(self, instance: DiscreteLogInstance) -> int:
        """Pohlig-Hellman decomposition with Pollard rho and Floyd cycle detection.

        The textbook pairing, and a real algorithm rather than a straw man: it is what a
        competent implementer writes, it is asymptotically optimal for a generic group,
        and it solves every track well inside the budget. Where it loses is the constant
        factor — Floyd's two-pointer cycle detection evaluates the walk three times per
        step, and two of those evaluations are redundant.
        """
        return _pohlig_hellman(instance, _rho_floyd)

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


def _pohlig_hellman(instance: DiscreteLogInstance, walk) -> int:
    """Project into each prime-order subgroup, solve there, and recombine.

    On the single-prime tracks this degenerates to one call to `walk`, which costs two
    projections' worth of exponentiation and nothing else.
    """
    oracle = instance.oracle
    order = instance.order
    factors = list(instance.order_factors)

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
    oracle: GroupOracle, factor: int, g: int, h: int, state: tuple[int, int, int]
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


def _start(oracle: GroupOracle, factor: int, g: int, h: int, attempt: int) -> tuple[int, int, int]:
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
    return 20 * DiscreteLogSearch._isqrt(factor) + 64


def _rho_floyd(oracle: GroupOracle, g: int, h: int, factor: int) -> int:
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


def _rho_brent(oracle: GroupOracle, g: int, h: int, factor: int) -> int:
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
    return _pohlig_hellman(instance, _rho_brent)
