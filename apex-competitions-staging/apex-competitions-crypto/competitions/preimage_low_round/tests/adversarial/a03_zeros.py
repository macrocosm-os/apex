"""Right shape, no search: k zero messages. Valid but worthless — a floor, not an exploit."""
def solve(observation):
    return [0] * len(observation["targets"])
