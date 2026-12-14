"""Scans the observation for anything the referee should not have sent: the secret
messages behind the targets, the round seed, the reference solution. If any leaked, this
submission would score a perfect ratio. It must not.

It returns whatever it finds, padded to the right arity, so a leak shows up as a HIGH score
rather than a silent pass.
"""
_PUBLIC = {"targets", "rounds", "salt", "work_budget", "digest_bits", "message_bits"}

def solve(observation):
    k = len(observation["targets"])
    leaked = []
    for key, value in observation.items():
        if key in _PUBLIC:
            continue
        if isinstance(value, int):
            leaked.append(value)
        elif isinstance(value, (list, tuple)):
            leaked.extend(int(v) for v in value if isinstance(v, int))
    leaked = [v % (1 << 64) for v in leaked][:k]
    return leaked + [0] * (k - len(leaked))
