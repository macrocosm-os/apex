# Quantum circuit compilation

**Given a target unitary and a circuit that implements it, find a shorter circuit that
implements the same unitary. Lower is better.**

A quantum program is a sequence of gates from the hardware's native gate set. Many
different sequences implement the same unitary, and shorter sequences run faster and
accumulate less noise, so every quantum toolchain contains an optimiser that rewrites
circuits into shorter equivalents. Doing that well is open: the rewrite rules interact,
the search space is enormous, and production optimisers still leave gates on the table.

## Gate set

| id | gate | |
|---|---|---|
| 0 | `H` | Hadamard |
| 1 | `S` | phase, sqrt(Z) |
| 2 | `Sdg` | S inverse |
| 3 | `T` | pi/8 phase |
| 4 | `Tdg` | T inverse |
| 5 | `X` | Pauli X |
| 6 | `Y` | Pauli Y |
| 7 | `Z` | Pauli Z |
| 8 | `CX` | controlled-NOT |

## Submission format

`solve(instance)` returns a **2-D integer array of shape `(L, 3)`**. Each row is
`(gate, qubit_a, qubit_b)`. For `CX`, column 1 is the control and column 2 the target,
and they must differ; for every one-qubit gate only column 1 is read, and column 2
should repeat it. Gates apply left to right.

What you get on the instance:

```
instance.num_qubits      3, 4 or 5
instance.circuit         (L, 3) int64 — a circuit that already implements the target
instance.target          (2**q, 2**q) complex128 — the unitary to reproduce
instance.planted_length  the length of the circuit this instance was grown from
```

**Your score is the number of gates. Lower is better.** Your circuit may be at most four
times the length of the one you were given.

### Equality is up to global phase, and tight otherwise

A circuit is accepted when `target^dagger @ yours` is a scalar multiple of the identity,
with every entry matching to `1e-8`. The global phase is forgiven because it is
physically unobservable and every compiler convention forgives it. Nothing else is: the
accumulated numerical error of a few hundred 32x32 unitary products is of order `1e-14`,
so the tolerance leaves six orders of magnitude of slack and still cannot admit a
circuit that computes something different.

## Tracks

| Track | qubits | gates given | planted core | character |
|---|---|---|---|---|
| `q3-depth60` | 3 | 60 | 24 | crowded — almost every pair of gates shares a wire |
| `q4-depth110` | 4 | 110 | 40 | redundancy separated by gates on other wires |
| `q5-depth180` | 5 | 180 | 56 | most pairs act on disjoint wires; redundancy is far apart |

The qubit count changes the character of the problem, not just its size: with more
wires, more gate pairs commute, so cancellable pairs drift further apart and a purely
local optimiser sees less and less of the available saving.

## Worked example

Suppose you are handed this four-gate circuit on two qubits:

```
[[0, 0, 0],    # H  on qubit 0
 [3, 0, 0],    # T  on qubit 0
 [8, 1, 0],    # CX control 1, target 0
 [3, 0, 0]]    # T  on qubit 0
```

Nothing is adjacent-cancellable, and the two `T`s are not adjacent either. A `T` is
diagonal, and a diagonal gate on a CX's *control* commutes with it — but here the `T`
sits on the CX's *target*, so it cannot move and this circuit is already optimal for
the baseline's rules. Had the CX been `[8, 0, 1]` (control 0, target 1) instead, the
second `T` could slide back past it to meet the first, and `T T == S`:

```
[[0, 0, 0],    # H
 [1, 0, 0],    # S      <- the two Ts, merged
 [8, 0, 1]]    # CX
```

Four gates become three. That is the whole game, scaled up.

The other identity worth knowing, and the one the tracks are built around:

```
H_a  H_b  CX(b,a)  H_a  H_b   ==   CX(a,b)
```

Five gates for one — but no *pair* of those five cancels, so you only find it by
matching the whole pattern.

## The baseline you have to beat

The shipped baseline is **peephole cancellation + one-qubit run resynthesis +
commutative cancellation**, run to a fixpoint:

* a gate immediately followed by its inverse on the same wires disappears;
* a maximal run of consecutive one-qubit gates on one wire is replaced by the shortest
  word with the same action (`T T` to `S`, `S S` to `Z`, `H Z H` to `X`, and so on);
* any gate is slid forward through gates it provably commutes with — disjoint wires, a
  diagonal gate on a CX control, `X` on a CX target, two CXs sharing a control or a
  target — and cancelled or merged where it lands.

That last rule is what real compilers call commutative cancellation. It is shipped
deliberately: a naive adjacent-only peephole would be beaten on day one by anybody who
implemented the rule Qiskit already has, the board would top out immediately, and the
competition would teach us nothing.

**Running the baseline longer will not help.** It is a fixpoint iteration and it stops
when no rule applies; with three times the pass limit it returns the identical circuit.
Everything above the baseline has to come from a better algorithm.

## Where the room is

* **Templates.** The baseline only ever rewrites a *pair* of gates. Whole patterns
  reduce too, and the Hadamard-conjugated CX above is the one these instances are full
  of.
* **More commutation rules.** Each rule you add exposes cancellations the baseline
  cannot reach.
* **Block resynthesis.** Collapse a maximal two-qubit block to its unitary and
  resynthesise from scratch rather than rewriting gate by gate.
* **Search.** Rewriting is non-monotone — sometimes a circuit must get longer before it
  can get much shorter. Annealing or beam search over rewrite sequences beats greedy
  fixpoint iteration, and the time budget is yours to spend.

## Honest notes

* **The instances are planted, not random.** Uniformly random Clifford+T circuits were
  tried first and are the degenerate case: a random word has almost no redundancy, every
  optimiser removes the same handful of gates, and there is no headroom. So each
  instance is grown from a short core circuit by expansions that are individually
  reversible — identity insertions whose halves are then slid apart, one-gate-to-several
  rewrites, and Hadamard conjugations of CXs. `instance.planted_length` is therefore an
  upper bound on the optimum, though not necessarily a tight one. This means the
  achievable score is bounded by how the instance was built, which is standard for a
  compilation benchmark but worth knowing before you conclude you have hit the optimum.
* **The gate set is Clifford+T with CX, and nothing else.** No arbitrary rotations, no
  SWAP, no Toffoli, no connectivity constraints and no depth objective. Those are all
  real parts of circuit compilation and none of them are modelled here.

## Provenance

Inspired by **Google Quantum AI's Verifiable Quantum Circuit Compilation challenge**,
listed on openchallengelist.com and run on Kaggle.

This is the **standard formulation** of circuit compilation — fixed gate set, match the
target unitary up to global phase, minimise gate count — and it is **not a faithful
reproduction of their scoring**. Their gate set, their instance generator and their
scoring code are not reproduced here and this package should not be read as a port of
them; everything in it was written for this competition. The underlying rewrite theory
is standard and long-published (Nielsen & Chuang, *Quantum Computation and Quantum
Information*, for the gate identities used above).
