# Reduced-round hash preimage

Find messages whose hash agrees with a target digest on as many leading bits as
possible, against a reduced-round ARX hash whose round count is the difficulty dial.

This is partial-preimage cryptanalysis. Nobody is expected to land a full 64-bit
preimage; the board measures how far up the digest you get, so progress is continuous
and every extra matching bit is worth twice the brute-force work of the last one.

## The hash

`MiniARX` is a small BLAKE/ChaCha-family construction defined in `challenge.py`:

* 128-bit state of four 32-bit words, initialised from the SHA-2 IV and a per-instance
  64-bit salt;
* the 64-bit message is xored into two of the words;
* `rounds` iterations of the standard ARX quarter-round (add, rotate, xor) with SHA-2
  round constants and a word rotation between rounds;
* the 64-bit digest is `((v0 ^ v2) << 32) | (v1 ^ v3)`.

The salt is public and changes every instance, so precomputed tables do not carry from
one round of the competition to the next.

At 16 rounds the permutation diffuses fully and nothing better than search is known for
it. At 6 rounds it does not, and that gap is the research this competition is paying
for.

## Rules

* Each instance gives you `k` targets. Each target is the digest of a message we drew
  and did not tell you, so a full preimage exists for every one of them.
* You submit one 64-bit message per target.
* Your score on an instance is the **mean over targets of the number of leading bits**
  on which your message's digest agrees with that target. Higher is better; the ceiling
  is 64.
* `work_budget` is the number of hash evaluations the shipped baseline spends. It is a
  reference work level, not a cap on you — the enforced limit is the competition's
  per-instance wall clock, which the referee times. Spending more hashes than the
  baseline is legitimate, and it is the cheapest first improvement.

## Submission format

A Python file defining `solve(instance)`:

```python
def solve(instance):
    # instance.targets      numpy uint64 array, shape (k,)
    # instance.rounds       int
    # instance.salt         (salt_a, salt_b)
    # instance.work_budget  int, the baseline's reference budget
    # instance.k            int
    return messages        # sequence of exactly k ints in [0, 2**64)
```

Accepted return types: a Python list of ints, or a numpy integer array of length `k`.
Anything else — wrong length, negatives, values at or above 2^64, floats that are not
whole numbers, NaN, nested sequences, bools — is rejected as infeasible and scores
zero for that instance. The verifier never raises; it tells you the reason.

See `baseline.py` for a working starting point.

## Worked example

Take the `r6-k8` track, one instance, `k = 8` targets. Suppose for the first target your
message hashes to

```
digest  = 0xA3F19C40_11223344
target  = 0xA3F1D000_00000000
```

The xor is `0x00004C40_11223344`, whose bit length is 47, so the two agree on
`64 - 47 = 17` leading bits. Do that for all eight targets, average the counts, and that
average is your instance score. If your eight counts were
`17, 22, 19, 25, 20, 18, 23, 21`, you score `20.625`.

The shipped baseline, spending 2^23 hashes, averages about 22–24 bits on this track (23.1 on nonce 0 of seed 7).
Mean quality on the dashboard is `(yours - baseline) / baseline`, so roughly one extra
matching bit per target is a 4% improvement — comfortably clear of Apex's 1% threshold.

## Tracks

| Track | Rounds | Targets | Reference budget | Character |
|---|---|---|---|---|
| `r6-k8` | 6 | 8 | 2^23 | Shallow mixing; differential structure is visible and exploitable |
| `r10-k6` | 10 | 6 | 2^22 | Full diffusion; cheap structure gone, search quality decides |
| `r16-k4` | 16 | 4 | 2^21 | Effectively a random oracle at this width; pure search efficiency |

These are three separate leaderboards. They are not the same problem at three sizes: the
low-round track rewards an algebraic or differential attack that simply does not exist
on the 16-round track, and a solver tuned for one will not top the other.

## Where to start

1. Copy `baseline.py` and spend more of the wall clock on it. Strictly better,
   immediately, and it tells you what one instance costs.
2. Hill climb: flip a few bits of the best message you have and re-hash the
   neighbourhood. Cheap, and it beats uniform sampling on the low-round tracks.
3. Attack the rounds. On `r6-k8` the top output bits depend on a limited slice of the
   message; meet-in-the-middle and differential paths both apply.

## Provenance

Inspired by **Yukon's HashSmash** (Eigen Labs, with Zcash/Shielded Labs). This is a
**standard reduced-round preimage formulation, not a faithful reproduction of their
scoring** — HashSmash's exact scoring function is not public, so no claim is made that
scores here correspond to scores there.

What is implemented is the textbook formulation of the same problem: a reduced-round ARX
hash, partial preimages measured in matching leading bits, averaged over targets. The
hash (`MiniARX`) is written for this competition and is not any deployed hash function;
the instance generation scheme is ours. The problem family is theirs.
