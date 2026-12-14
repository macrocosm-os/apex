"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:
    PYTHONPATH=../../_shared python3 tests/run_local.py [n_tasks] [--with-fit]

`--with-fit` adds the analysis-by-synthesis headroom probe, which is slow; it is left off by
default so the adversarial sweep stays quick.
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "referee")

from referee import ImageTo3DReferee, build_instance, quality, reference_scene  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        return self.fn(observation)


def load(path):
    spec = importlib.util.spec_from_file_location("sub_" + path.replace("/", "_"), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.solve


def _oracle(ctx, tasks):
    """Not a submission: the true scene, returned verbatim. The ceiling of the metric."""
    cache = {}
    for index, task in enumerate(tasks):
        conditions = {k: task[k] for k in
                      ("n_objects", "scene_kind", "n_input_views", "material_contrast", "camera_elevation_deg")}
        cache[index] = build_instance(ctx.seed, index, conditions)
    state = {"i": -1}

    def fn(_obs):
        state["i"] += 1
        return {"objects": cache[state["i"]]["scene"]["objects"]}

    return fn


def main():
    argv = sys.argv[1:]
    with_fit = "--with-fit" in argv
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
        "BILLBOARD (adversarial)": load("tests/adversarial/billboard.py"),
        "empty":             lambda o: {"objects": []},
        "constant":          lambda o: {"objects": [{"shape": "sphere", "center": [0, 0.5, 0],
                                                     "radius": 0.5, "color": [0.5, 0.5, 0.5]}]},
        "random-ish":        lambda o: {"objects": [{"shape": "box", "center": [i - 2, 0.5, i - 2],
                                                     "half_size": [0.4, 0.4, 0.4], "yaw": 0,
                                                     "color": [0.3, 0.6, 0.2]} for i in range(4)]},
        "maximal":           lambda o: {"objects": [{"shape": "sphere", "center": [0, 1.0, 0], "radius": 3.0,
                                                     "color": [0.5, 0.2, 0.9]}] * 64},
        "malformed":         lambda o: {"objects": "not a list"},
        "nan":               lambda o: {"objects": [{"shape": "sphere", "center": [float("nan"), 1, 2],
                                                     "radius": 0.5, "color": [1, 0, 0]}]},
        "duplicates":        lambda o: {"objects": [{"shape": "sphere", "center": [0, 0.5, 0],
                                                     "radius": 0.5, "color": [1, 0, 0]}] * 8},
        "out of range":      lambda o: {"objects": [{"shape": "sphere", "center": [1e300, 1e300, 1e300],
                                                     "radius": 1e300, "color": [1, 1, 1]}]},
        "wrong types":       lambda o: {"objects": [{"shape": 7, "center": "abc", "radius": None}]},
        "raises":            lambda o: (_ for _ in ()).throw(ValueError("boom")),
        "echoes input":      lambda o: o,
    }
    if with_fit:
        subs["probe: fit (real solver)"] = load("tests/probe_fit.py")
    subs["ceiling: true scene"] = _oracle(ctx, tasks)

    if only is not None:
        subs = {k: v for k, v in subs.items() if k in only}

    print(f"{len(tasks)} tasks, seed {ctx.seed}\n")
    for name, fn in subs.items():
        t0 = time.time()
        try:
            res = ImageTo3DReferee().play_game(ctx, [LocalPlayer(fn)])
            md = res.metadata
            mq = sum(r["submitted_quality"] for r in md["per_task"]) / max(1, len(md["per_task"]))
            iou = sum(r["submitted_iou"] for r in md["per_task"]) / max(1, len(md["per_task"]))
            print(f"  {name:<26} raw {res.raw_scores[0]:7.4f}   mean quality {mq:6.4f}   mean IoU {iou:6.4f}   "
                  f"scored {md['scored']:>3}/{md['tasks']}   {time.time() - t0:7.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<26} REFEREE CRASHED: {type(e).__name__}: {e}")

    if only is not None and "reference" not in only:
        return

    ref_q = []
    for index, task in enumerate(tasks):
        conditions = {k: task[k] for k in
                      ("n_objects", "scene_kind", "n_input_views", "material_contrast", "camera_elevation_deg")}
        inst = build_instance(ctx.seed, index, conditions)
        ref_q.append(quality(inst, reference_scene(ctx.seed, index, inst))["quality"])
    print(f"\n  reference reconstruction mean quality: {sum(ref_q) / len(ref_q):.4f}")


if __name__ == "__main__":
    main()
