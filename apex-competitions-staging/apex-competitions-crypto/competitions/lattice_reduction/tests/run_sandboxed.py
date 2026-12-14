"""Two-PROCESS harness: the referee here, the player in a real gym_v1 HTTP server.

`run_local.py` imports the submission into the referee's own process, which is fast and
enough to check normalisation, scoring and the never-crash contract. This harness adds the
thing one process cannot show: the submission running in a separate address space, reaching
the referee only over the gym_v1 wire — which is what the platform's player/referee sandbox
split actually gives you. Use it to confirm the HTTP path, the JSON shapes and the deadline
behave the same as the in-process run.

    PYTHONPATH=../../_shared python3 tests/run_sandboxed.py [n_tasks] [submission ...]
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

from referee import LatticeReductionReferee  # noqa: E402
from gym_v1.client import PlayerClient  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402

PORT = 8712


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
        result = LatticeReductionReferee().play_game(ctx, [client])
        meta = result.metadata
        print(
            f"  {label:<30} raw_score {result.raw_scores[0]:7.4f}   "
            f"scored {meta['scored']:>3}/{meta['tasks']}   {time.time() - t0:6.1f}s"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    tasks = json.loads((ROOT / "fixtures" / "input.json").read_text())["tasks"]
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = tasks[:: max(1, len(tasks) // count)][:count]
    chosen = sys.argv[2:] or (
        [str(ROOT / "player" / "submission.py")]
        + [str(p) for p in sorted((ROOT / "tests" / "adversarial").glob("*.py"))]
    )
    print(f"{len(tasks)} tasks, player in a separate process\n")
    for path in chosen:
        run_one(pathlib.Path(path).stem, path, tasks)


if __name__ == "__main__":
    main()
