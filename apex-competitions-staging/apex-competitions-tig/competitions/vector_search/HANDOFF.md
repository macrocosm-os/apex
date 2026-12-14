# Competition Onboarding Manifest: `vector_search`

> ## Recommendation: DO NOT ONBOARD THIS COMPETITION AS IT STANDS.
>
> The package is complete, it passes `apex-dev preflight`, it clears `apex-dev screen` down
> to the two placeholder-digest blockers, the referee survives the whole adversarial set,
> and headroom over the shipped baseline is **positive** (+0.07 for the intended research
> route, **+0.74** for a route that does no research at all). It is not dead by the letter
> of the headroom test. It is dead by the spirit of it, and §4 is the measurement that says
> so. Read §4 before deciding anything.

## 1. Goal statement & alignment plan

**What a winning solution was meant to be:** a better *probing rule* — a method that decides
which cells of an LSH index are worth scanning for a given query, in the tradition of
query-directed multi-probe LSH (Lv et al., VLDB 2007). The submission names cells; the
referee scans them; every plan names the same number of equally-sized cells, so the only
variable is the choice.

**What a winning solution actually is, measured:** a submission that ignores the index
entirely, brute-forces a 2% stride of the base codes itself, and names the cells its own
scan landed in. See §4.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, the index, the scan, the scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — step-wise multi-probe, scores 0.9394 |
| Adversarial set | `tests/run_local.py` + `tests/adversarial/` |
| Round generator | none |
| Layer-2 screen | none |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU evaluation |
| `submission_reveal_days` | 1 | Production default |
| `baseline_raw_score` | 0.0 | See §4 — a random plan already scores ~0.76, which is the real problem |
| `lower_is_better` | false | Score is mean ratio to the reference |
| `evaluate.timeout_s` | 900 | 200 tasks × 3000 ms = 600 s worst case, ~67% of budget |
| `referee.timeout_s` | 1200 | Measured referee-only work is 44 s for 200 tasks; instance generation and the scan dominate |

## 4. Round variation, evaluation sizing, and why this competition does not work

**Sizing:** 200 tasks, inside the 100–400 band. Instance sizes are 60k–110k codes with
300–400 queries each — far below the legacy tracks' 1M–2M codes, for a reason given below.

**Measured on the full 200-task fixture (seed 12345, 2 cores):**

| Submission | raw_score | slowest call |
|---|---|---|
| sampled self-scan — brute-force a **2% stride**, name the cells it found | **1.6787** | 203 ms |
| confidence-ranked pair-probe (the intended "better probing rule") | **1.0084** | 37 ms |
| shipped baseline (step-wise multi-probe) | **0.9394** | 14 ms |
| random plan (valid, structureless) | **0.7280** | 16 ms |
| fixed "first `nprobe` cells" plan | **0.6886** | 0 ms |
| everything else in the adversarial set | 0.0000 | — |

**Headroom over the baseline is +0.0690 for the intended route and +0.7393 for the
self-scan route.** Those two numbers are the finding.

The exact-oracle (100% brute force) pass over the full fixture was started and was killed
by the host part-way through; its number below comes from a single-instance measurement.
Nothing rests on it — the sampled self-scan is measured over the full fixture and is within
1% of the oracle anyway, which is itself the point.

**The failure, stated precisely.** The probe-plan format was introduced to close the
previous design's hole, where a submission that scanned 3× as many candidates beat the
reference by 10–13% — a bigger bill, not a better algorithm. The format does equalise *the
referee's* scan. It does not stop the submission from scanning on its own account to decide
the plan, and the observation necessarily contains the codes. The legacy docstring's defence
was that an exhaustive scan does not fit the time limit. Measured on this fixture, at
n = 80 000, k = 10, nprobe = 6:

| fraction of base set the submission scans itself | ratio | time |
|---|---|---|
| 2% | 1.493 | 0.08 s |
| 5% | 1.495 | 0.12 s |
| 10% | 1.495 | 0.28 s |
| 25% | 1.497 | 0.60 s |
| 50% | 1.501 | 0.97 s |
| 100% (the exact-nearest-neighbour oracle) | 1.507 | 2.31 s |

A **2% sample taken in 80 ms** gets within 1% of the exact oracle. There is no compute race
to ration: the ceiling is reachable in a rounding error of the deadline, by code that
contains no idea at all. Every serious entrant will converge on it and tie, and a 1%
takeover rule cannot separate a field that is all sitting on the same number.

**Shrinking the deadline does not fix it**, because the useful sample fraction is tiny and
scales with n: at n = 1 000 000 a 2% stride is still only 20 000 codes. The quantity that
would have to be made expensive is not the scan, it is *finding any one near neighbour*, and
the planted-cluster generator makes that easy by design — and a generator without planted
clusters has no near neighbours at all and no signal (see the generator docstring).

**Growing n does not fix it either, and cannot be done here anyway.** The observation has to
carry the base codes through the gym_v1 JSON boundary. Measured: 6.9 MB and 0.17 s to
serialise at n = 80 000; 17.1 MB / 0.63 s at n = 200 000; 34.2 MB / 1.16 s at n = 400 000.
At the legacy tracks' 1–2M codes that is 85–170 MB per task and several seconds of
serialisation on each side, times 200 tasks. The size regime where a self-scan is genuinely
unaffordable is the size regime the observation cannot be transported in. These two
constraints are in direct opposition and there is no n that satisfies both.

**What was fixed.** The two problems the brief named *are* closed:
* The **ground-truth leak** is gone structurally. There is no stored ground truth anywhere —
  not on the instance, not in the observation. The score is computed from a scan the referee
  performs after the submission has answered, in a different sandbox. Recall was abandoned
  for exactly this reason and mean returned Hamming distance replaced it; that part of the
  port is sound and would survive into any redesign.
* The **unequal-cost probing** exploit is gone: `nprobe` distinct cells per row, enforced,
  with duplicate-cell rows rejected outright (measured 0.0000).

**What would have to change for this to be a real competition.** Pick one:
1. **Stop shipping the codes.** Give the submission the index metadata and the query
   signatures only, never the base codes. Then a self-scan is impossible, and the only
   available move is a probing rule — exactly the intended research question. This is a real
   redesign of the observation, not a parameter change, and it also makes the observation
   small enough that n can go back up.
2. **Score the probing rule, not the outcome** — e.g. require the submission to return a
   *parameterised rule* evaluated by the referee against queries it never sees. Larger
   change, stronger guarantee.
3. Abandon it. The problem is a good one; this framing of it is not.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function validating type, dtype kind, shape, finiteness, integrality, range and per-row
distinctness, returning a *reason string* rather than raising. `dtype.kind in "biuf"` rather
than `issubdtype(..., np.number)` — `timedelta64` passes the latter and then raises on
`np.floor`. Range is checked before `astype`, so a `uint64` near its maximum cannot wrap
into a valid cell id.

**Fail profitably.** Every failure path resolves to ratio 0.0: player fault, transport
exception, malformed response, wrong shape, duplicate cells in a row. Verified over the full
fixture; nothing crashed the referee.

**Exploit the aggregation.** All 200 tasks are required; a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0.

**Reach the answer without solving — THIS IS THE OPEN HOLE.** Not a referee bug, a design
flaw, quantified in §4. The submission is handed the base codes because the format requires
it to reason about them, and that is sufficient to reconstruct the answer cheaply. We could
not close it inside this architecture; closing it needs option 1 or 2 above.

**Degenerate solutions — a second, smaller problem.** Measured over the full fixture, a
random plan scores **0.7280** and a fixed "first `nprobe` cells" plan scores **0.6886**,
against a baseline of 0.9394, because the
score is an unshifted ratio of mean Hamming distances and all plans return codes whose
distances sit in a narrow band. The hypergraph and Max-SAT ports in this repo solve the same
compression by subtracting a closed-form random-answer floor; the equivalent here would be
the mean distance of a random probe plan, which is computable referee-side at the cost of a
second scan per task. It was not added, because fixing the dynamic range of a metric that
measures the wrong thing is not worth the compute. If option 1 is taken, add the shift at the
same time.

**Layer-2 screen: not needed** — and would not help with the hole above, which uses nothing
but numpy.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Do not open an onboarding issue for this competition. The blocking item is not the
placeholder digests; it is §4. Take option 1, 2 or 3 and re-measure.
