"""Verify every known-good parent code by exhaustive minimum-distance computation.

`goodcodes.py` is what gives each instance a reachable ceiling, and the ceiling is quoted
to miners. A construction error there would change the competition's difficulty silently,
so the distances in GOOD_CODES are asserted rather than trusted. Also checks the
vectorised `weight_profile` in the referee against a plain Gray-code walk.

    python tests/test_goodcodes.py
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, "referee")
sys.path.insert(0, os.path.join("..", "..", "_shared"))

from goodcodes import GOOD_CODES, good_code, known_distance  # noqa: E402
from referee import weight_profile  # noqa: E402


def reference_weight_profile(masks):
    """Plain Gray-code walk over all 2^k - 1 non-zero codewords."""
    k = len(masks)
    best, count, codeword, coefficients = 1 << 62, 0, 0, 0
    witness = (0, 0)
    for index in range(1, 1 << k):
        row = (index & -index).bit_length() - 1
        codeword ^= masks[row]
        coefficients ^= 1 << row
        weight = bin(codeword).count("1")
        if weight < best:
            best, count, witness = weight, 1, (coefficients, codeword)
        elif weight == best:
            count += 1
    return best, count, witness[0], witness[1]


def main() -> int:
    failures = []
    for (n, k) in sorted(GOOD_CODES):
        masks = good_code(n, k)
        assert len(masks) == k, f"[{n}, {k}] parent has {len(masks)} rows"
        distance = weight_profile(masks)[0]
        expected = known_distance(n, k)
        status = "ok" if distance == expected else "MISMATCH"
        print(f"  [{n}, {k}] exhaustive distance {distance}, table says {expected}  {status}")
        if distance != expected:
            failures.append((n, k))

    rng = random.Random(0)
    for trial in range(200):
        k = rng.randint(1, 10)
        n = rng.randint(k, 32)
        masks = [rng.getrandbits(n) for _ in range(k)]
        if weight_profile(masks)[:2] != reference_weight_profile(masks)[:2]:
            failures.append(("weight_profile", trial))
    print(f"  weight_profile matches the Gray-code walk on 200 random codes: "
          f"{'ok' if not any(f[0] == 'weight_profile' for f in failures) else 'MISMATCH'}")

    print("  RESULT:", "pass" if not failures else f"fail {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
