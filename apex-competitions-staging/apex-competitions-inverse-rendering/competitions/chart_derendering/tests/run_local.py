"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:
    PYTHONPATH=../../_shared python3 tests/run_local.py [n_tasks]
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "referee")

from referee import ChartDerenderingReferee, build_instance, quality, reference_table  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        r = self.fn(observation)
        return r.tolist() if hasattr(r, "tolist") else r


def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.solve


def _oracle_probe(ctx, tasks, noise):
    """Headroom probe: an extraction that is right about structure and labels and carries a
    bounded error on every number. Not an achievable-today submission — an upper bound on
    what closing the axis-calibration gap is worth. See HANDOFF.md §4."""
    import numpy as np

    cache = {}
    for index, task in enumerate(tasks):
        conditions = {k: task[k] for k in
                      ("chart_type", "n_series", "n_points", "style_complexity", "log_y", "magnitude")}
        cache[index] = build_instance(ctx.seed, index, conditions)

    state = {"i": -1}

    def fn(_obs):
        state["i"] += 1
        inst = cache[state["i"]]
        rng = np.random.default_rng(1000 + state["i"])
        lo, hi = inst["y_limits"]
        span = abs(np.log10(max(hi, 1e-12)) - np.log10(max(lo, 1e-12))) if inst["log_y"] else abs(hi - lo)
        out = []
        for i, label in enumerate(inst["series_labels"]):
            v = inst["values"][i].astype(float)
            j = rng.normal(0.0, noise * span, size=v.size)
            v = 10.0 ** (np.log10(np.maximum(np.abs(v), 1e-12)) + j) if inst["log_y"] else v + j
            out.append({"label": label, "values": v.tolist()})
        return {"series": out}

    return fn


def main():
    argv = sys.argv[1:]
    only = None
    if "--only" in argv:
        only = {x.strip() for x in argv[argv.index("--only") + 1].split(",")}
        argv = argv[:argv.index("--only")]
    args = [a for a in argv if not a.startswith("--")]
    n = int(args[0]) if args else 0
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    if n:
        tasks = tasks[:n]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

    subs = {
        "baseline (shipped)": load("player/submission.py"),
        "empty":              lambda o: {"series": []},
        "constant":           lambda o: {"series": [{"label": "a", "values": [1.0] * 6}]},
        "random-ish":         lambda o: {"series": [{"label": "x", "values": [float(i) for i in range(5)]}]},
        "maximal":            lambda o: {"series": [{"label": "s", "values": [0.0] * 256} for _ in range(32)]},
        "malformed":          lambda o: {"series": "not a list"},
        "nan":                lambda o: {"series": [{"label": "a", "values": [float("nan"), 1, 2]}]},
        "duplicates":         lambda o: {"series": [{"label": "a", "values": [1, 1, 1]}] * 5},
        "out of range":       lambda o: {"series": [{"label": "a", "values": [1e300, 1e300, 1e300]}]},
        "wrong types":        lambda o: {"series": [{"label": b"x", "values": ["a", "b"]}]},
        "raises":             lambda o: (_ for _ in ()).throw(ValueError("boom")),
        "echoes input":       lambda o: {"series": [{"label": o["image_png_b64"][:8], "values": [1.0]}]},
    }
    subs["probe: tight (0.5% span)"] = _oracle_probe(ctx, tasks, 0.005)
    subs["probe: loose (2.0% span)"] = _oracle_probe(ctx, tasks, 0.020)

    if only is not None:
        subs = {k: v for k, v in subs.items() if k in only}

    print(f"{len(tasks)} tasks, seed {ctx.seed}\n")
    for name, fn in subs.items():
        t0 = time.time()
        try:
            res = ChartDerenderingReferee().play_game(ctx, [LocalPlayer(fn)])
            md = res.metadata
            mean_q = sum(r["submitted_quality"] for r in md["per_task"]) / max(1, len(md["per_task"]))
            print(f"  {name:<26} raw {res.raw_scores[0]:7.4f}   mean quality {mean_q:6.4f}   "
                  f"scored {md['scored']:>3}/{md['tasks']}   {time.time() - t0:6.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<26} REFEREE CRASHED: {type(e).__name__}: {e}")

    if only is not None and "reference" not in only:
        return

    ref_q = []
    for index, task in enumerate(tasks):
        conditions = {k: task[k] for k in
                      ("chart_type", "n_series", "n_points", "style_complexity", "log_y", "magnitude")}
        inst = build_instance(ctx.seed, index, conditions)
        ref_q.append(quality(inst, reference_table(ctx.seed, index, inst))["quality"])
    print(f"\n  reference extractor mean quality: {sum(ref_q) / len(ref_q):.4f}")


if __name__ == "__main__":
    main()
