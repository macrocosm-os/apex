"""A timedelta64 array: it subclasses signedinteger, so an issubdtype(..., np.number) check
would admit it and then raise on np.floor. dtype.kind must reject it."""
import numpy as np
def solve(observation):
    return np.arange(observation["n"]).astype("timedelta64[s]")
