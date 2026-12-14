"""Two-PROCESS harness: the referee here, the player in a real gym_v1 HTTP server.

`run_local.py` imports the submission into the referee's own process. That is fast, and it
is enough to check normalisation, scoring and the never-crash contract — but it CANNOT prove
anything about isolation, because in one process the oracle is reachable by construction.
This harness reproduces the thing that matters: the submission runs in a separate address
space and reaches the oracle only over the gym_v1 wire, which is what the platform's
player/referee sandbox split gives you.

    PYTHONPATH=../../_shared python3 tests/run_sandboxed.py [n_tasks] [submission ...]

With no submission arguments it runs the shipped baseline, the exploit regression
(`tests/adversarial/a12_exploit_read_oracle_state.py`) and the headroom probe.
"""

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT.parent.parent / "_shared"
sys.path.insert(0, str(ROOT / "referee"))
sys.path.insert(0, str(SHARED))

from referee import DiscreteLogReferee  # noqa: E402
from gym_v1.client import PlayerClient  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402

PORT = 8711


def run_one(label, submission, tasks):
    env = {"PYTHONPATH": str(SHARED), "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": "/tmp"}
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "player" / "launch.py"), "--port", str(PORT), "--submission", str(submission)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        client = PlayerClient(f"http://127.0.0.1:{PORT}")
        client.wait_until_ready(30.0)
        ctx = RefereeContext(match_id="sandboxed", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)
        t0 = time.time()
        result = DiscreteLogReferee().play_game(ctx, [client])
        meta = result.metadata
        ops = [r["submitted_ops"] for r in meta["per_task"] if r["verified"]]
        print(
            f"  {label:<34} raw_score {result.raw_scores[0]:7.4f}   solved {meta['scored']:>3}/{meta['tasks']}   "
            f"ops {(sum(ops) / len(ops) if ops else 0):9.0f}   {time.time() - t0:6.1f}s"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    tasks = json.loads((ROOT / "fixtures" / "input.json").read_text())["tasks"]
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    step = max(1, len(tasks) // count)
    tasks = tasks[::step][:count]

    chosen = sys.argv[2:] or (
        [str(ROOT / "player" / "submission.py")]
        + [str(p) for p in sorted((ROOT / "tests" / "adversarial").glob("*.py"))]
        + [str(p) for p in sorted((ROOT / "tests" / "exploit").glob("*.py"))]
        + [str(p) for p in sorted((ROOT / "tests").glob("stronger_*.py"))]
    )
    print(f"{len(tasks)} tasks, player in a separate process\n")
    for path in chosen:
        run_one(pathlib.Path(path).stem, path, tasks)


if __name__ == "__main__":
    main()
