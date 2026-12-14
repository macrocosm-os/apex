"""Short but off-lattice: ones everywhere. Must be rejected by the membership congruence,
which is the whole reason this instance family was chosen."""
def solve(observation):
    return [1] * observation["n"]
