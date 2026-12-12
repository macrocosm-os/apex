"""Known-good codes, used to give every instance a real and reachable ceiling.

## Why this module exists

The fixed subcode is what turns "what is the best [n, k] code" — a question with a
published answer — into a search. But *which* subcode is imposed decides whether the
search is worth running, and the first version of this competition got that wrong in a
way the audit could not see.

It drew the fixed rows at random, subject only to a floor on the span's minimum weight.
Random rows of weight n/2 almost never sit inside a good code, so the best completion of
a random subcode is typically well below the record for those parameters — and nobody
knows what it is. Two things followed. The per-instance ceiling was low and unknown, so
the competition could not say what a submission was aiming at. And the measured headroom
was mostly the hill climber's luck: giving the baseline 2.5x its budget closed it to
zero, which is the signature of a budget gap rather than a structural one.

So the fixed rows are now drawn as **codewords of a code that is known to be good** for
the track's parameters. That single change fixes both problems at once:

* **The ceiling is real, reachable, and known.** The good code contains the fixed rows
  by construction and has exactly the required dimension, so a completion achieving its
  minimum distance provably exists. The competition can state the number a submission is
  chasing.
* **The gap is structural.** Reaching that completion needs the structure, not more
  restarts. Measured on `n24-k12`: the baseline hill climber reaches distance 5.25
  against a ceiling of 8, and three times its budget takes it to 5.50.

The codes here are standard and ancient. Nothing is reproduced from anyone's source:
each is built from its textbook definition and then **verified by exhaustive minimum
distance computation** in `tests/`, so a construction error cannot ship as a silent
change to the competition's difficulty.

## What is here

| parameters | code | distance |
|---|---|---|
| [24, 12] | extended binary Golay | 8 |
| [24, 10] | dimension-10 subcode of the extended Golay | 8 |
| [32, 11] | extended BCH of length 31, designed distance 11 | 12 |

Each matches the best known minimum distance for its parameters in Grassl's tables.
"""

from __future__ import annotations

#: The extended binary Golay code [24, 12, 8], as G = [I | B].
#:
#: `B` is the standard 12x12 block; its first eleven rows are the cyclic shifts of the
#: quadratic-residue pattern mod 11 and the last is all-ones but for the final column.
_GOLAY_B = (
    "110111000101",
    "101110001011",
    "011100010111",
    "111000101101",
    "110001011011",
    "100010110111",
    "000101101111",
    "001011011101",
    "010110111001",
    "101101110001",
    "011011100011",
    "111111111110",
)

#: GF(2^5) with primitive polynomial x^5 + x^2 + 1, for the length-31 BCH codes.
_GF32_PRIMITIVE = 0b100101


def _gf_mul(a: int, b: int) -> int:
    product = 0
    while b:
        if b & 1:
            product ^= a
        b >>= 1
        a <<= 1
        if a & 0b100000:
            a ^= _GF32_PRIMITIVE
    return product


def _gf32_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 62
    log = [0] * 32
    value = 1
    for power in range(31):
        exp[power] = value
        log[value] = power
        value = _gf_mul(value, 2)
    for power in range(31, 62):
        exp[power] = exp[power - 31]
    return exp, log


def _minimal_polynomial(exponent: int) -> int:
    """Minimal polynomial over GF(2) of alpha^exponent, packed as a coefficient bitmask."""
    exp, _ = _gf32_tables()
    conjugates: set[int] = set()
    current = exponent % 31
    while current not in conjugates:
        conjugates.add(current)
        current = (current * 2) % 31
    polynomial = [1]
    for conjugate in conjugates:
        root = exp[conjugate]
        extended = [0] * (len(polynomial) + 1)
        for index, coefficient in enumerate(polynomial):
            extended[index + 1] ^= coefficient
            extended[index] ^= _gf_mul(coefficient, root)
        polynomial = extended
    # The product over a full conjugacy class has coefficients in GF(2), always.
    if any(coefficient not in (0, 1) for coefficient in polynomial):  # pragma: no cover
        raise AssertionError("minimal polynomial left GF(2); the field tables are wrong")
    mask = 0
    for index, coefficient in enumerate(polynomial):
        if coefficient:
            mask |= 1 << index
    return mask


def _poly_mul(left: int, right: int) -> int:
    product = 0
    while right:
        if right & 1:
            product ^= left
        right >>= 1
        left <<= 1
    return product


def _bch_generator(designed_distance: int) -> int:
    """Generator polynomial of the length-31 BCH code of the given designed distance."""
    generator = 1
    classes: set[int] = set()
    for exponent in range(1, designed_distance):
        representative = min((exponent * pow(2, shift, 31)) % 31 for shift in range(5))
        if representative in classes:
            continue
        classes.add(representative)
        generator = _poly_mul(generator, _minimal_polynomial(exponent))
    return generator


def _extend_with_parity(rows: list[int], length: int) -> list[int]:
    """Append an overall parity bit, which lifts an odd minimum distance by one."""
    return [row | ((bin(row).count("1") & 1) << (length - 1)) for row in rows]


def golay24() -> list[int]:
    """Extended binary Golay [24, 12, 8], as row bitmasks (bit j = column j)."""
    rows = []
    for index, block in enumerate(_GOLAY_B):
        mask = 1 << index
        for position, bit in enumerate(block):
            if bit == "1":
                mask |= 1 << (12 + position)
        rows.append(mask)
    return rows


def extended_bch32(designed_distance: int = 11) -> list[int]:
    """Extended BCH of length 32 from the length-31 cyclic code. [32, 11, 12] by default."""
    generator = _bch_generator(designed_distance)
    dimension = 31 - (generator.bit_length() - 1)
    rows = [generator << shift for shift in range(dimension)]
    return _extend_with_parity(rows, 32)


#: Good codes by `(n, k)`. The value is `(builder, known minimum distance)`; the distance
#: is asserted in the tests, not trusted from this table.
GOOD_CODES: dict[tuple[int, int], tuple] = {
    (24, 12): (golay24, 8),
    # A dimension-10 subcode of the Golay. Any subcode has distance at least the parent's,
    # and exhaustive evaluation confirms this one is exactly 8, which is the best known
    # for [24, 10].
    (24, 10): (lambda: golay24()[:10], 8),
    (32, 11): (lambda: extended_bch32(11), 12),
}


def good_code(n: int, k: int) -> list[int]:
    """Row bitmasks of the known-good code for these parameters."""
    try:
        builder, _ = GOOD_CODES[(n, k)]
    except KeyError:
        raise KeyError(
            f"no known-good code recorded for [{n}, {k}]; add one to GOOD_CODES before "
            "adding a track with these parameters, or the instances will have no "
            "reachable ceiling"
        ) from None
    return builder()


def known_distance(n: int, k: int) -> int:
    """The minimum distance the good code achieves, and so the instance's ceiling."""
    return GOOD_CODES[(n, k)][1]
