# Compiled (Rust) submissions

Apex already supports compiled submissions. `energy_arbitrage` ships a full Cargo
workspace — `rust/eval` holding the challenge and `rust/submission` holding the miner's
policy — and scores it through `cargo test -p submission compare_algorithms`. Nothing
needs enabling on the platform to add a compiled track to a new competition; copy that
layout.

## When a compiled track is worth adding

Only where the problem is compute-bound and the language is the bottleneck. On a search
or local-search problem a Rust solver explores one to two orders of magnitude more of
the space than Python in the same wall-clock, which changes what the competition
measures: the board stops ranking who wrote the cleverest heuristic and starts ranking
who could afford to search hardest.

That is the right competition for some problems and the wrong one for others. A port
whose interest is modelling or algorithm design — picking the right relaxation, the
right decomposition — is better left Python-only, because a compiled track turns it into
a throughput contest.

Rules of thumb:

- **Add a Rust track** to: local search over large neighbourhoods, branch-and-bound,
  cryptanalytic search, anything where the baseline is already near the time budget.
- **Keep Python-only**: anything scored on model quality rather than search depth, and
  anything whose reference implementation leans on numpy or scipy, where Python is
  already calling into compiled code and Rust buys little.

## Layout

Mirror `energy_arbitrage`:

```
competition/<name>/
  rust/
    Cargo.toml          # workspace: members = ["eval", "submission"]
    eval/               # instance generation, verification, scoring — the referee
    submission/         # the miner's crate; depends on eval by path
```

The seed contract is the part to get right. `openkit.rng` derives a 32-byte instance
seed, matching the `[u8; 32]` the Rust path already uses, so a competition can ship both
referees and have them agree instance-for-instance. **Verify that they do** — generate
the same `(master_seed, track, nonce)` on both sides and assert the instances match. Two
referees that disagree is worse than one referee, because the disagreement surfaces as a
miner's score changing when nothing about their submission did.

## Two things that bite

**Strip the seed before miner code runs.** The Rust test harness in `energy_arbitrage`
reads `MASTER_SEED` and immediately `remove_var`s it, for the same reason
`openkit.referee.take_master_seed` pops it: a solver that recovers the round seed can
regenerate the instance set and precompute answers offline instead of solving.

**Compile-on-our-side is the safer default.** Accepting a raw `.rs` file and building it
in the sandbox beats accepting a prebuilt binary: the source is reviewable, reproducible
and revealed to the public after the round like any other submission, and a compiled
artifact is none of those. The build cost is a few seconds against a warm cargo cache.
The trade is that compilation failures become a submission outcome that needs a clear
error path back to the miner, rather than a silent zero.
