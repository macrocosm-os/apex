"""A lattice vector scaled past the 2^160 entry bound."""
def solve(observation):
    return [x * (1 << 200) for x in observation["basis"][0]]
