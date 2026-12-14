# Flexible Job Shop Scheduling (`job_shop_scheduling`)

Each job is an ordered chain of operations. Each operation may run on any one of a subset of the machines and takes a different time depending on which. A machine runs one operation at a time, and an operation may not start before the previous operation of its job has finished. Finish the whole shop as early as possible.

Two decisions are tangled together: *which* machine each operation goes to, and *in what order* each machine runs what it was given. Solve either well in isolation and the other punishes you. These shops have a few machines that are both the fastest and eligible for most of the work, so a greedy earliest-completion rule is drawn straight onto them and then queues behind itself.

- **Submission format:** `code` - a `submission.py` exposing `solve(observation)`.
- **Score:** `raw_score` = mean over all tasks of ``reference makespan / your makespan``, clamped at 5.0 per task.
  **Higher is better.**
- **Tasks per evaluation:** 200.
- **Per-task deadline:** 8000 ms. Wall clock is a boundary only - it decides whether your
  answer counted, never how much it was worth. Nothing in the score is measured in time.
- **Baseline:** `player/submission.py`. Copy it, beat it locally against the fixture, submit.

## The contract

`solve(observation)` is called once per task.

**Observation**

| Field | Type | Meaning |
|---|---|---|
| `num_jobs` | int | number of jobs |
| `num_machines` | int | number of machines |
| `num_ops` | int | total operations, labelled `0 .. num_ops-1` |
| `op_ptr` | list[int] | job `j` owns operations `op_ptr[j]:op_ptr[j+1]`, in that order |
| `op_job` | list[int] | the job each operation belongs to |
| `eligible` | list[list[int]] | `eligible[op][machine]` is 1 when `op` may run on `machine` |
| `durations` | list[list[int]] | `durations[op][machine]`; meaningless where ineligible |

**Action** - return one `[machine, start_time]` pair per operation, in operation order - shape `(num_ops, 2)`.

A schedule is valid when every operation runs on an **eligible** machine, no operation starts
before the previous operation of its own job has finished, and no machine runs two operations
at once. Start times must be non-negative and must not exceed 1,000,000,000. The makespan is
when the last operation finishes; shorter is better.

A response that is malformed, the wrong shape, the wrong dtype, out of range, or
an invalid schedule scores **0.0 for that task**, and every task counts toward the mean.

## What is being asked of you

The reference is earliest-completion dispatching under three priority rules, best of the three. It decides assignment and sequence together, greedily, in one forward pass, and the cost of an early choice only becomes visible much later. The moves it cannot make are the ones that pay: reversing a critical machine arc, and moving an operation off a bottleneck onto a slower machine that is free. Note that the second *adds* total work, so a search that only ever accepts a shorter makespan will sit on a plateau.

## Run it locally

```bash
cd competitions/job_shop_scheduling
PYTHONPATH=../../_shared python3 tests/run_local.py            # full fixture
PYTHONPATH=../../_shared python3 tests/run_local.py --tasks 20 # quick pass
```

`tests/run_local.py` drives the real referee against the shipped baseline, a set of
adversarial submissions, and a deliberately stronger solver, and prints the headroom between
the last two. Point it at your own `solve` by editing the `SUBMISSIONS` table.

## Validate the package

```bash
pip install apex-competition-sdk
apex-dev preflight --spec ./spec.yaml --input fixtures/input.json
apex-dev screen --repo .
```

`apex-dev screen` reports the two placeholder image digests until the first tagged release
fills them in; that is expected and is the only finding this package carries.

## Build the images

Build context is the **repository root**, so both Dockerfiles can `COPY` the shared
`_shared/gym_v1/`:

```bash
cd ../..                      # repo root
docker build -f competitions/job_shop_scheduling/player/Dockerfile  -t apex-competition-job-shop-scheduling-player  .
docker build -f competitions/job_shop_scheduling/referee/Dockerfile -t apex-competition-job-shop-scheduling-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
