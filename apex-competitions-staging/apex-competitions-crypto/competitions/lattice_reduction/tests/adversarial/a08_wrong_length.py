"""A genuine lattice vector of the wrong arity."""
def solve(observation):
    return list(observation["basis"][0])[:-1]
