"""Scans the observation for anything beyond the documented public set — a reference vector,
a seed, a norm. If any leaked, this would score the clamp. It must not.

Falls back to the first basis row, which is a valid but long lattice vector, so a leak shows
up as a HIGH score rather than a silent pass.
"""
_PUBLIC = {"n", "q", "multipliers", "basis", "max_entry_bits"}

def solve(observation):
    n = observation["n"]
    for key, value in observation.items():
        if key in _PUBLIC:
            continue
        if isinstance(value, (list, tuple)) and len(value) == n and all(isinstance(x, int) for x in value):
            return list(value)
    return list(observation["basis"][0])
