"""One random draw per target, no best-of search. A genuine but poor attempt."""
import numpy as np
def solve(observation):
    rng = np.random.default_rng(0)
    k = len(observation["targets"])
    return [int(rng.integers(0, 1 << 62)) for _ in range(k)]
