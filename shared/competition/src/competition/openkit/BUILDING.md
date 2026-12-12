# Building a ported competition on openkit

Every competition in this family is one `Challenge` subclass plus a four-line harness.
The kit owns seeding, scoring, the referee, the audit and the onboarding manifest.

## Layout

```
competition/<name>/
  __init__.py
  challenge.py     # the Challenge subclass + a `stronger_solver` for headroom
  harness.py       # four lines, see below
  baseline.py      # miner-facing starter, mirrors Challenge.baseline
  README.md        # rules, submission format, and a Provenance section
  dockerfiles/
    Dockerfile
    requirements.txt
  tests/test_challenge.py
```

`harness.py` is always:

```python
from ..openkit.harness import main
from .challenge import MyChallenge, stronger_solver

if __name__ == "__main__":
    main(MyChallenge(), stronger_solver=stronger_solver)
```

## The gate

A competition is not finished until this exits 0:

```sh
cd shared/competition/src
python -m competition.<name>.harness audit
```

All five blocking checks must pass. `headroom` must also pass, or the competition
cannot be cleared past the 1% improvement threshold by anyone and will sit dead.

The calibration checks run on **every track**, not just the first. Each track is its own
Apex competition with its own leaderboard and emissions, so each must clear the bar
independently.

## Rules that are not negotiable

**Determinism.** Instances derive only from `(master_seed, track, nonce)` via
`openkit.rng`. No `numpy.random.seed`, no global `RandomState`, no clock, no set
iteration order, no filesystem, no network.

**Verify before scoring, and never raise.** Submissions are hostile. `verify` returns
`Verdict.reject(reason)` for anything malformed; it does not throw. A verifier that
throws turns a hostile submission into what reads as a platform fault.

**A real baseline.** Ship a competent algorithm, not a straw man. If a miner beats it by
noticing the obvious, the board tops out in a day and we learn nothing. The audit's
`not_trivially_beatable` check is the floor, not the target.

**Provenance.** The `provenance` class attribute and a README section both say where the
problem came from, with the licence where one applies. These are ports of other
people's published work and the attribution travels with the code.

**Honesty about what is implemented.** If the original's exact scoring is not public,
implement the standard formulation and say so in the provenance: "inspired by X,
standard formulation, not a faithful reproduction of X's scoring". Never claim a port is
faithful when it is a reconstruction.

## Calibration

Tracks are separate Apex competitions, so three tracks per competition is three
leaderboards. Make them genuinely different in difficulty, not three sizes of the same
thing that any solver orders identically.

Instance sizes must solve on **2 cores**. The audit times the baseline and requires it
inside a quarter of the per-instance limit, because a miner's solver is expected to cost
far more than the baseline it is beating.


## What the audit cannot see

The battery checks calibration and robustness. It cannot check mechanism design, and
every failure below was found by reading rather than by running. Each one shipped past a
green audit at least once.

**Headroom that is really budget.** If the baseline's search budget is modest, a stronger
solver beats it and `headroom` passes — but miners then win by running the same algorithm
longer, which is a compute auction, not research. Re-measure headroom with the baseline
given 3x and 9x its budget. If the gap collapses, it was never structural. Run this
probe on everything; it has changed the verdict on four competitions, in both directions.

**A score the submission can bypass.** Any objective measured by instrumentation inside
the submission's address space is gameable. `discrete_log_search` charged "group
operations used" via a counted oracle that also held the modulus; a submission that read
it and solved off the books was charged nothing and scored 1.000 against the honest
baseline's 0.500. `openkit/remote.py` is the general fix and its docstring is the threat
model — secrets derived in the child rather than sent to it, a child-side monotonic
counter, and one-shot sealing so verification cannot become a free guess.

**A budget the submission can simply exceed.** The sibling of the above, and the one that
looks most like it has an easy fix. `vector_search` capped how much data a solver should
scan — but the solver held the data, and a budget is unenforceable against code that owns
its own loop. Three times the scan beat the reference by 10-13%. No referee-side
instrumentation closes this. **Change the output format so the expensive step belongs to
the referee**: submissions now return a probe plan and the referee does the scanning, and
the wide scan is not rejected so much as unsayable. If you find yourself wanting to police
a quantity, check first whether you can simply stop handing it out.

**A ceiling nobody can name.** `error_correcting_codes` asked for the best code through a
randomly drawn subcode. Random starting points almost never sit inside a good code, so
the best reachable answer was below the published record and *unknown* — the competition
could not say what it was asking for, and its measured headroom was the hill climber's
luck, collapsing to zero at 2.5x budget. Fix: draw the starting point from a known-good
object, so a completion at the record's distance provably exists. Any "best X through a
given starting point" competition needs this. State the ceiling in the README.

**A ladder with two rungs.** The failure mode that looks healthiest. `lattice_reduction`
has a 20-32% gap from LLL to BKZ-20 that survives nine randomised LLL restarts, so it
passes `headroom` and passes the budget probe. But there is nothing above BKZ-20: at
n=90 and n=110, BKZ-30 and BKZ-40 are flat to worse and cost 54s and 99s against a 20s
limit. One line of a library tops the board on day one and it stalls forever. A
competition needs a *gradient*, not a gap — measure the next rung up as well as the
first, and if the second rung is flat you have a record chase, whatever the headroom
number says. Record chases are not worthless (a new world record is worth paying for)
but they cannot sustain emissions and must not ship on the instance-distribution
schedule.

**Uniformly random instances are usually the degenerate case.** Worth repeating here
because it has killed more competitions than everything above combined: dense knapsack
collapsed to "pick the most items", under-constrained 3-SAT was trivially satisfiable,
Max-Cut on Erdos-Renyi had no band, uniform binary codes concentrate at distance n/2.
Plant structure, or generate at a phase transition.

**Never weaken a baseline to manufacture headroom.** Fix the instance family, or drop the
competition and say so in the registry. Both have happened and both are recorded.

None of these are checks that can be written. They need a reader.
