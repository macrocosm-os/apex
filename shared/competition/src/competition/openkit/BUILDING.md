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

The battery checks calibration and robustness. It cannot check mechanism design, and two
real failures found this way were both invisible to it:

**Headroom that is really budget.** If the baseline's search budget is modest, a stronger
solver beats it and `headroom` passes — but miners then win by running the same algorithm
longer, which is a compute auction, not research. Re-measure headroom with the baseline
given 2–3x its budget. If the gap collapses, it was never structural.

**A score the submission can bypass.** Any objective measured by instrumentation inside
the submission's address space is gameable. One competition charged "group operations
used" via a counted oracle that also held the modulus as an attribute; a submission that
read it and solved off the books was charged nothing and scored a perfect 1.000 against
the honest baseline's 0.500. Nothing in-process fixes this — the measured resource has to
live outside the submission's reach.

Both of these need a reader. Neither is a check that can be written.
