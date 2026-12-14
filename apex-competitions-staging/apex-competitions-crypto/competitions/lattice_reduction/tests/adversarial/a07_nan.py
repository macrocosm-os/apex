"""NaN and infinity."""
def solve(observation):
    n = observation["n"]
    return [float("nan")] + [float("inf")] * (n - 1)
