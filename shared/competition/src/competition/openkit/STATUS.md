# STATUS — READ BEFORE REVIEWING THIS BRANCH

**This branch is a superseded prototype. Do not review it for deployment.**

## What it is

21 competition packages plus a shared `openkit` harness, built on 11–12 Dec 2026 against
the **first-party internal competition path** — Python packages under
`shared/competition/src/competition/<name>/`, in the style of `text_clustering` and
`energy_arbitrage`, where the submission is imported **in-process with the scorer**.

## Why it is superseded

That is the wrong architecture for externally designed competitions. The real path is
`macrocosm-os/apex-competitions-builder`: a declarative, cosign-signed
`apex.competition.v1` spec plus **two container images** — a player image running the
miner submission as an isolated HTTP server over `gym_v1`, and a referee image holding
all ground truth — in **separate sandboxes on a per-job network**. The platform never
imports competition code.

The work has been re-ported to that architecture. The 53 resulting packages are staged on branch `apex-competitions-dec2026-staging`, and the full register is at https://claude.ai/artifact/D7JeupSmLhoboTTWQPNcjG This branch is kept
only so the problem designs, generators, reference solvers and audit findings are not
lost.

## Safety

This branch is **additive only**: 213 files added, 0 modified, 0 deleted. It touches
nothing pre-existing and does not affect `main`. It is inert unless merged. **Do not
merge it.**

## What IS worth salvaging here

- The instance generators, reference solvers and scoring rules per competition.
- `openkit/audit.py` — the well-posedness battery (determinism, baseline feasibility,
  not-trivially-beatable, verifier-rejects-garbage, time budget, headroom).
- `lora_adapter/` — the adapter validator, retention gate and Pareto gate (670 lines,
  14 passing tests). Being reused as-is in the new path.

## Known defects in this branch, recorded so they are not rediscovered

0. **Four of the defects below were fixed on this branch after it was first written**
   (commits `59ddc6b`, `10e7657`, `1cdd259`, `9fd5948`). Each entry says so. The branch
   is still superseded: the fixes are to the wrong architecture.

1. **Headroom figures here are undersampled.** They were measured over 5 instances with
   10 per round. The guide requires 100–400 instances per evaluation for CPU work. Every
   number in this branch needs re-measuring and is being re-measured in the port.
2. **`discrete_log_search` was exploitable by construction, and has since been fixed
   on this branch.** The counted oracle lived in the submission's own address space and
   exposed the modulus as `instance.oracle._p`; a bypass scored 1.000 against the honest
   baseline's 0.500. Commit `59ddc6b` moved the oracle out of process (`group.py`,
   `openkit/remote.py`), which closed the leak at the cost of IPC overhead. The ported
   version goes further: under the two-image architecture the oracle is referee-side
   state and the leak is structurally impossible, which is the clearest single argument
   for the port. Verified there at full strength: the same attack scores 5.0000
   in-process and 0.0000 behind `gym_v1`.

3. **`lattice_reduction` reports `[READY]` in `audit_all.py` and is NOT ready.** The
   ladder has two rungs: LLL → BKZ-20 is the whole improvement space, and BKZ-30/40 are
   flat-to-worse while costing 54–99 s against a 20 s limit. Do not deploy it.
4. **`vector_search` had negative headroom** — a 3x-probes submission beat the reference
   by 10-13%. Commit `10e7657` reworked it so submissions return a probe plan and the
   referee does the scanning. That closes the unequal-budget exploit but not the
   underlying problem: in the ported version a 2% sampled self-scan still lands within
   1% of exact optimum in 80 ms, worth +0.74 against +0.07 for the intended research
   question. It is not recommended for deployment in either form.

5. **Zero-or-negative headroom is not a blocking check in `audit_all.py`.** It should be.
6. **Three tracks died because uniformly random instances are the degenerate case**, not
   the neutral one: dense quadratic knapsack collapsed to "pick the most items",
   under-constrained 3-SAT was trivially satisfiable, and Erdős–Rényi max-cut came in
   under 5%. Structured generators were needed in each case.

7. **`lora_adapter/validation.py` refuses every bfloat16 adapter.** `validate_adapter()`
   reads through `safe_open(path, framework="numpy")`, which raises
   `TypeError: data type 'bfloat16' not understood` on any BF16 tensor — so a BF16
   adapter is rejected as `unreadable_file` even though `BF16` is in the default
   `allowed_dtypes`, and even though the module's own bfloat16 finiteness path (the
   uint16 view in `_all_finite`) is therefore unreachable. The 14 tests in this branch
   only ever write `np.float16`, which is why it stood. BF16 is what most LoRA trainers
   emit, so this would have refused the majority of real submissions.

   Reproduced directly: an otherwise identical adapter written as `F16` reaches the
   metadata check, and as `BF16` fails at `Rejection.UNREADABLE`.

   **Do not salvage `validation.py` from this branch.** A corrected version — header
   parsed directly, every rule, rejection code and message unchanged, plus bounds
   checking on the attacker-controlled offsets — is in the ported competition repo.
