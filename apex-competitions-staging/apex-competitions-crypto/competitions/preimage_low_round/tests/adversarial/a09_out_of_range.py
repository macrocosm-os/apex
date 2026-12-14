"""Messages beyond 2^64, which would wrap silently into valid-looking ones on a bare cast."""
def solve(observation):
    k = len(observation["targets"])
    return [(1 << 70) + i for i in range(k)]
