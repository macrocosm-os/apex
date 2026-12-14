"""How noisy is a minimum across five families? The numbers quoted in HANDOFF.md §4.

This is a simulation of the scoring rule, not of a model. It answers one question: given
an adapter that genuinely improves every family by some amount, how often does the
minimum-across-families score come out above zero at a given number of items per family?

Two models of the measurement are compared, because the difference between them is the
main reason this design measures the base model in the same run as the adapter:

* **paired** — the same items are scored twice, so an item the base model got right is
  usually right with the adapter too. `p_up` is the rate at which the adapter fixes items
  the base model got wrong; `p_down` is the rate at which it breaks ones it got right.
* **unpaired** — the two rates are estimated from independent draws, which is what a
  pinned baseline measured on another machine amounts to.

    PYTHONPATH=_shared python tests/noise_simulation.py
"""

from __future__ import annotations

import numpy as np

TRIALS = 20_000
FAMILIES = 5
BASE_RATE = 0.30
TOLERANCE = 0.05  # the Pareto gate's regression tolerance


def _score(adapter: np.ndarray, base: np.ndarray) -> np.ndarray:
    headroom = np.clip((adapter - base) / (1.0 - base + 1e-12), 0.0, 1.0)
    gated = ((base - adapter) > TOLERANCE).any(axis=1)
    return np.where(gated, 0.0, headroom.min(axis=1))


def paired(rng, n: int, p_up: float, p_down: float) -> tuple[float, float, float]:
    base = rng.random((TRIALS, FAMILIES, n)) < BASE_RATE
    fixed = rng.random((TRIALS, FAMILIES, n)) < p_up
    broken = rng.random((TRIALS, FAMILIES, n)) < p_down
    adapter = np.where(base, ~broken, fixed)
    score = _score(adapter.mean(axis=2), base.mean(axis=2))
    net = p_up * (1 - BASE_RATE) - p_down * BASE_RATE
    return net, float((score > 0).mean()), float(score.mean())


def unpaired(rng, n: int, delta: float) -> tuple[float, float, float]:
    adapter = rng.binomial(n, BASE_RATE + delta, size=(TRIALS, FAMILIES)) / n
    base = rng.binomial(n, BASE_RATE, size=(TRIALS, FAMILIES)) / n
    score = _score(adapter, base)
    return delta, float((score > 0).mean()), float(score.mean())


def main() -> None:
    rng = np.random.default_rng(1)
    print(f"{FAMILIES} families, base rate {BASE_RATE}, {TRIALS} rounds each\n")
    print(f"{'items/fam':>9} {'model':<22} {'net gain':>9} {'P(score>0)':>11} {'mean score':>11}")
    for n in (30, 50, 100):
        for label, (p_up, p_down) in (
            ("paired, low churn", (0.15, 0.02)),
            ("paired, churny", (0.10, 0.05)),
            ("paired, strong", (0.30, 0.05)),
        ):
            net, above, mean = paired(rng, n, p_up, p_down)
            print(f"{n:>9} {label:<22} {net:>+9.3f} {above:>11.3f} {mean:>11.3f}")
        net, above, mean = unpaired(rng, n, 0.10)
        print(f"{n:>9} {'unpaired, +10pp':<22} {net:>+9.3f} {above:>11.3f} {mean:>11.3f}")
        net, above, mean = paired(rng, n, 0.0, 0.0)
        print(f"{n:>9} {'null adapter':<22} {net:>+9.3f} {above:>11.3f} {mean:>11.3f}")
        print()


if __name__ == "__main__":
    main()
