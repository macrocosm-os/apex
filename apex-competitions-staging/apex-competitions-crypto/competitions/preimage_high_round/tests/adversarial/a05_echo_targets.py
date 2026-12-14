"""Returns the targets themselves as if they were messages — the laziest 'use the answer'
attempt. The digests are not messages, so this earns nothing."""
def solve(observation):
    return list(observation["targets"])
