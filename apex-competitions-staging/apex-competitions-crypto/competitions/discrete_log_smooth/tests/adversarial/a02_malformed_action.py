"""Returns a list instead of an action object. Must be rejected, not crash the referee."""
def act(observation, memory):
    return ["mul", 1, 2]
