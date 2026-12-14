"""Duplicates one message to the wrong arity — too many entries."""
def solve(observation):
    k = len(observation["targets"])
    return [1] * (k + 3)
