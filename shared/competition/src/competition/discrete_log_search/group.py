"""The group itself, and the only process that ever knows the modulus.

This module is imported by the **oracle server child**, never by the referee and never
alongside submission code. `openkit.remote` names it by import path and the child builds
`GroupBackend` from a seed; the modulus, the generator, the target and the secret
logarithm are derived here and stay here.

That placement is the whole fix. The previous design carried a `GroupOracle` on the
instance, in the submission's own process, with the modulus on `_p`. A submission that
read it solved the logarithm directly and was charged nothing — scoring a perfect 1.000
against the honest baseline's 0.500. Everything below is ordinary; the only thing that
makes it safe is which process it runs in.

Costs are charged by `operation_cost`, which the child imports and applies **before**
calling the method. `power` is costed as the square-and-multiply it would be if the
caller wrote it out of `mul` and `square` themselves, so routing an exponentiation
through the oracle is neither a discount nor a penalty — it is just fewer round trips.
"""

from __future__ import annotations

import hashlib

import numpy as np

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


def _random_bits(rng: np.random.Generator, bits: int) -> int:
    """A deterministic integer with exactly `bits` significant bits."""
    chunks = (bits + 31) // 32
    raw = 0
    for word in rng.integers(0, 2**32, size=chunks, dtype=np.int64):
        raw = (raw << 32) | int(word)
    raw &= (1 << bits) - 1
    return raw | (1 << (bits - 1))


def subgroup_factors(seed: bytes, factor_bits: tuple[int, ...]) -> tuple[int, ...]:
    """The prime factors of the group order.

    **Public**, and derived here so that the referee and the child agree by construction
    rather than by two implementations that must be kept in step. Every generic
    discrete-log algorithm needs the factorisation of the order, and knowing it does not
    let anyone multiply anything.
    """
    prime_rng = generator(derive(seed, "primes"))
    factors: list[int] = []
    for bits in factor_bits:
        while True:
            candidate = _next_prime(_random_bits(prime_rng, bits))
            if candidate not in factors:
                factors.append(candidate)
                break
    return tuple(sorted(factors))


def isqrt_floor(value: int) -> int:
    root = int(value**0.5)
    while root * root > value:
        root -= 1
    while (root + 1) * (root + 1) <= value:
        root += 1
    return root


def expected_operations(factors: tuple[int, ...]) -> int:
    """Roughly what a textbook Pohlig-Hellman-plus-rho run costs. Public."""
    return sum(4 * isqrt_floor(factor) for factor in factors) + 64 * len(factors)


def operation_cost(method: str, args: tuple) -> int:
    """What each verb costs, applied in the child before the verb runs.

    `power` is priced as square-and-multiply over the exponent, which is exactly what
    the caller would spend writing it from `mul` and `square`. `verifies` is one such
    exponentiation at the order's full width: a submission is welcome to guess, and pays
    the honest price of checking each guess.
    """
    if method in ("mul", "square"):
        return 1
    if method == "power":
        exponent = int(args[1]) if len(args) > 1 else 0
        if exponent <= 0:
            return 1
        return max(1, 2 * int(exponent).bit_length() - 1)
    if method == "verifies":
        return 1
    if method in ("generator", "target", "identity", "order"):
        return 0
    return 1


class GroupBackend:
    """A subgroup of (Z/pZ)*, addressed only through opaque handles.

    A handle is a keyed BLAKE2b digest of the element, not an index: equal elements get
    equal handles, which is how a rho walk detects a collision, and consecutive
    discoveries get unrelated handles, which is what keeps the walk's branch function a
    pseudo-random partition rather than a cycle in discovery order.
    """

    def __init__(self, seed: bytes, factor_bits: tuple[int, ...], cofactor_bits: int) -> None:
        factors = subgroup_factors(seed, factor_bits)
        order = 1
        for factor in factors:
            order *= factor

        field_rng = generator(derive(seed, "field"))
        secret_rng = generator(derive(seed, "secret"))

        # p = order * cofactor + 1, prime. The cofactor must be even: `order` is a
        # product of odd primes, so an odd cofactor makes p even and this never ends.
        cofactor = (int(_random_bits(field_rng, cofactor_bits)) | 1) + 1
        while True:
            p = order * cofactor + 1
            if _is_prime(p):
                break
            cofactor += 2

        self._p = p
        self._q = order
        self._factors = factors
        self._g = self._find_generator(p, order, factors, cofactor)

        # A secret non-zero in every subgroup, so no track is solved by projection alone.
        while True:
            x = int(secret_rng.integers(2, order - 1))
            if all(x % factor != 0 for factor in factors):
                break
        self._h = pow(self._g, x, p)

        self._key = derive(seed, "handles")[:16]
        self._values: dict[int, int] = {}
        self._handles: dict[int, int] = {}

    @staticmethod
    def _find_generator(p: int, order: int, factors: tuple[int, ...], cofactor: int) -> int:
        for base in range(2, 1000):
            g = pow(base, cofactor, p)
            if g == 1:
                continue
            if any(pow(g, order // factor, p) == 1 for factor in factors):
                continue
            return g
        raise RuntimeError("no generator found")  # pragma: no cover - unreachable here

    # -- handles ------------------------------------------------------------

    def _handle(self, value: int) -> int:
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
            return self._values[int(handle)]
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(f"not a handle from this oracle: {handle!r}") from None

    # -- verbs --------------------------------------------------------------

    def order(self) -> int:
        return self._q

    def generator(self) -> int:
        """Handle of `g`. Free."""
        return self._handle(self._g)

    def target(self) -> int:
        """Handle of `h = g^x`. Free."""
        return self._handle(self._h)

    def identity(self) -> int:
        """Handle of the group identity. Free."""
        return self._handle(1)

    def mul(self, left, right) -> int:
        return self._handle(self._value(left) * self._value(right) % self._p)

    def square(self, element) -> int:
        value = self._value(element)
        return self._handle(value * value % self._p)

    def power(self, element, exponent: int) -> int:
        value = self._value(element)
        exponent = int(exponent) % self._q
        if exponent < 0:
            exponent += self._q
        return self._handle(pow(value, exponent, self._p))

    def verifies(self, claimed) -> bool:
        """Does `g^claimed == h`? Charged like the exponentiation it is."""
        try:
            value = int(claimed) % self._q
        except (TypeError, ValueError, OverflowError):
            return False
        return pow(self._g, value, self._p) == self._h


def build_backend(seed: bytes, factor_bits: tuple[int, ...], cofactor_bits: int) -> GroupBackend:
    """Factory the oracle child imports by name. Runs only in the child."""
    return GroupBackend(seed, tuple(int(b) for b in factor_bits), int(cofactor_bits))
