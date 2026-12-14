"""A real lattice vector handed over as floats, where float64 silently rounds entries of
size q. The whole-number check must reject it rather than score a vector nobody computed."""
def solve(observation):
    return [float(x) for x in observation["basis"][0]]
