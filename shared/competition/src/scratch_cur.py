import time
import numpy as np
from competition.cur_decomposition.challenge import CURDecomposition, stronger_solver
from competition.openkit.rng import instance_seed

ch = CURDecomposition()
for t in ch.tracks:
    qs, times = [], []
    for nonce in range(3):
        inst = ch.generate_instance(instance_seed(20261211, t.name, nonce), t)
        b = ch.score(inst, ch.baseline(inst))
        st = time.perf_counter()
        s = ch.score(inst, stronger_solver(inst))
        times.append(time.perf_counter() - st)
        qs.append((b - s) / abs(b))
    print(t.name, "mean q=%.4f" % np.mean(qs), "strong t=%.2fs" % max(times))
