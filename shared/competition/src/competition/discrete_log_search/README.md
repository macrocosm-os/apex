# Discrete logarithm search

You are given a group, a generator `g`, and an element `h = g^x`. Return `x`.

Finding it is not the competition — on these group sizes any correct implementation
finds it in seconds. The competition is **how many group operations you spend doing
it.**

**Lower is better.**

## The objective

```
score = group operations charged by the oracle while your solve() was running
```

A multiplication is one operation. A squaring is one operation. An exponentiation is
charged per squaring and per multiplication it performs, exactly as if you had written
it out yourself.

A returned logarithm that does not satisfy `g^x == h` is **infeasible**, not merely
badly scored — the referee recomputes `g^x` and rejects on mismatch. On a competition
scored by effort spent, the cheapest possible submission would otherwise be one that
spends no effort and returns nothing useful.

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## The oracle

Group elements are **handles**: opaque integers with no arithmetic meaning. The modulus
is not published, so the oracle is the only way to compute in the group.

| call | cost | what it does |
|---|---|---|
| `oracle.generator()` | free | handle of `g` |
| `oracle.target()` | free | handle of `h = g^x` |
| `oracle.identity()` | free | handle of the identity |
| `oracle.mul(a, b)` | **1** | multiply two elements |
| `oracle.square(a)` | **1** | square an element |
| `oracle.power(a, e)` | **per step** | square-and-multiply |
| `oracle.ops` | free | operations spent so far |
| `oracle.order` | free | the group order |

Two handles are equal exactly when the elements are equal — that is how you detect that
two walks have met — and `handle % 3` is a serviceable pseudo-random partition of the
group. Exponent arithmetic you do yourself, in plain integers mod the group order, is
free: only group operations are charged.

Every instance carries a hard **budget**, many times what a textbook walk needs. Exceed
it and the oracle raises, which scores the instance infeasible. It exists so one
non-converging submission cannot eat the evaluation window.

### Why the oracle is in another process

Scoring work by a counted oracle assumes the solver goes through the oracle. Inside one
Python process nothing can enforce that, and an earlier version of this competition
found out the hard way: the group lived on the instance with the modulus on a private
attribute, and a submission that read it solved the logarithm directly, was charged
nothing, and scored a perfect 1.000 against the honest baseline's 0.500.

So the group does not live in your process. `instance.oracle` is a proxy; the modulus,
the generator, the target and the operation counter are all in a separate interpreter
that your code never shares memory with. You can walk every reference you can reach and
you will not find the modulus, because it is not there to find.

Two consequences worth knowing before you start:

* **Operations cost a round trip** — about 20 microseconds each. The track sizes account
  for this. It does not change what is scored, because what is scored is operations, not
  seconds, but it does mean a solver that spends operations carelessly is also slow.
* **The count is sealed once, and sealing ends your access.** The referee seals your
  oracle when it checks your answer. You may seal it yourself; there is no advantage in
  it. Sealing freezes your operation count at that instant *and* stops the oracle
  serving you, so sealing before you have the answer forfeits the instance, and a wrong
  claim cannot be retried.

This is not a sandbox and does not pretend to be one. It guarantees exactly one thing:
the number you are scored on is computed where you cannot reach it.

## Submission format

A Python file defining `solve(instance)` returning an integer in `[0, order)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.oracle` | the counted group oracle described above |
| `instance.order` | the order of the group |
| `instance.order_factors` | its prime factorisation, as a tuple |
| `instance.expected_ops` | roughly what a textbook walk costs on this instance |
| `instance.budget` | the hard operation cap |

Rejected outright: anything that is not a single integer (lists, arrays of rank > 0,
strings, dicts, booleans), a non-integral or non-finite float, an integer outside
`[0, order)`, and any value whose `g^x` does not equal `h`.

## Worked example

```python
from competition.discrete_log_search.challenge import DiscreteLogSearch
from competition.openkit.rng import instance_seed

challenge = DiscreteLogSearch()
track = challenge.tracks[0]                      # prime-q26
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

print(instance.order)            # 47134807 — a 26-bit prime
print(instance.order_factors)    # (47134807,)
print(instance.budget)           # 340288

x = challenge.baseline(instance)
print(x)                                   # 30207879
print(challenge.verify(instance, x))       # Verdict(feasible=True, reason='')
print(challenge.score(instance, x))        # 17631.0 — the bar you must beat
```

On that instance the reference solver that proves the competition has headroom finds the
same logarithm in about `14070` operations, roughly 20% cheaper.

Note that `score` reads and resets the oracle's counter rather than inspecting the
solution: effort is a property of the search, not of the answer. The referee runs the
baseline, scores it, runs your submission, scores it, on a freshly generated instance
each time.

## Tracks

Three separate leaderboards, different in kind rather than only in size.

| track | group | what makes it hard |
|---|---|---|
| `prime-q26` | one prime-order subgroup, ~2^26 | Pure cycle search. Nothing to decompose, so every operation saved comes from the walk itself. The warm-up tier. |
| `smooth-n48` | order = two 24-bit primes, ~2^48 | A generic walk over the whole group needs ~2^25 operations and the budget is ~2^18, so the decomposition is not optional. Effort then splits across two subgroups, and how you run each walk decides the score. |
| `prime-q30` | one prime-order subgroup, ~2^30 | Same shape as the warm-up and sixteen times the search space, so the constant in front of sqrt(q) is all that separates submissions. The hard tier. |

## Instances

Each instance is a subgroup of `(Z/pZ)*`: prime factors of the required bit sizes are
drawn from the instance seed, `p = order * cofactor + 1` is found by deterministic
ascent, `g` is an element of order exactly `order`, and `x` is drawn so that it is
non-zero in every subgroup. Handles are a keyed hash of the element under a key derived
from the instance seed.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same instance on any machine.

## The baseline you are beating

**Pohlig-Hellman decomposition with Pollard rho and Floyd cycle detection** — the
textbook pairing, and a real algorithm rather than a straw man: asymptotically optimal
for a generic group, and it solves every track well inside the budget. Where it loses is
the constant factor: Floyd advances a slow pointer once and a fast pointer twice per
step, so each step costs three group operations, and two of them exist only to detect
the cycle.

`baseline.py` is a submittable copy of it.

## Provenance

**Inspired by Yukon's CurveSmash ECDLP tracks (Eigen Labs)**, which run
discrete-logarithm search as a competitive track.

What is implemented here is the **standard Pollard-rho formulation on a reduced-size
multiplicative group**, written from the textbook problem statement — Pollard (1978) for
the rho method, Pohlig & Hellman (1978) for the smooth-order decomposition, Brent (1980)
for the cycle detection the reference solver uses. **This is not a faithful reproduction
of CurveSmash, whose scoring is not public**, and a solver tuned here will not transfer
to their leaderboard. The group (multiplicative mod p rather than an elliptic curve), the
instance generator, the operation-counting oracle and the scoring are ours.

The group sizes are deliberately tiny — 26 to 48 bits, where a laptop finishes in
seconds. This is a search-efficiency competition, not cryptanalysis, and nothing here
bears on the security of any deployed system. There is no licence to carry, the
underlying algorithms being classical.
