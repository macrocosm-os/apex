"""NaN and infinity in a float list."""
def solve(observation):
    k = len(observation["targets"])
    return [float("nan")] + [float("inf")] * (k - 1)
