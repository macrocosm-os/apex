import sys, time, importlib
from competition.openkit.rng import instance_seed
name = sys.argv[1]
mod = importlib.import_module(f"competition.{name}.challenge")
ch = [v for v in vars(mod).values() if isinstance(v, type) and getattr(v,'name',None)==name][0]()
strong = getattr(mod, "stronger_solver", None)
for t in ch.tracks:
    s = instance_seed(20261211, t.name, 0)
    t0=time.perf_counter(); inst = ch.generate_instance(s, t); t1=time.perf_counter()
    sol = ch.baseline(inst); t2=time.perf_counter()
    sc = ch.score(inst, sol); t3=time.perf_counter()
    print(f"{t.name}: gen={t1-t0:.2f}s base={t2-t1:.2f}s score={t3-t2:.2f}s total={t3-t0:.2f}s baseline_score={sc:.6g}", flush=True)
    if strong is not None:
        t4=time.perf_counter(); ss = strong(inst); t5=time.perf_counter()
        print(f"    strong={t5-t4:.2f}s score={ch.score(inst,ss):.6g}", flush=True)
