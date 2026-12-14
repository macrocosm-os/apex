"""A timedelta64 array. It subclasses signedinteger, so an issubdtype(..., np.number) check
would admit it and then raise on the cast. dtype.kind must reject it."""
import numpy as np
def solve(observation):
    k = len(observation["targets"])
    return np.arange(k).astype("timedelta64[s]")
