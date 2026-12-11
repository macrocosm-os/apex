# Lattice reduction

**Find a short nonzero vector in a random lattice. Lower is better.**

A lattice is the set of all integer combinations of a basis. The Shortest Vector
Problem — find a nonzero lattice vector of minimal Euclidean norm — is NP-hard under
randomised reductions, it is the hardness assumption underneath most post-quantum
cryptography, and the practical algorithms for it are an open research area rather than
a settled one.

## The instances

Each instance is a **q-ary knapsack lattice**, the family the TU Darmstadt SVP Challenge
calls a random lattice. For a modulus `q` and multipliers `a_1, ..., a_{n-1}` drawn
uniformly from `[1, q)`, the basis rows are

```
b_0 = (q, 0, 0, ..., 0)
b_i = (a_i, 0, ..., 1, ..., 0)        the 1 in position i
```

so the determinant is exactly `q`. Membership has a closed form, and that is why this
family was chosen — the verifier can reject a vector that is short but not in the
lattice in microseconds, with no linear solve:

```
v is in L   <=>   v[0] == sum(v[i] * a[i] for i >= 1)   (mod q)
```

## Submission format

`solve(instance)` returns **one nonzero lattice vector**: a sequence of `n` integers.

| | |
|---|---|
| preferred form | a Python `list` of `int` — entries beyond `2**63` survive |
| also accepted | a 1-D numpy integer array, or integral floats |
| entries | `|v[i]| <= 2**160` |
| rejected | the zero vector; any vector not in the lattice |

What you get on the instance:

```
instance.n                   dimension
instance.q                   the modulus, an exact Python int
instance.multipliers         (n-1,) tuple of Python ints, a_1 .. a_{n-1}
instance.basis               (n, n) tuple of tuples of Python ints
instance.gaussian_heuristic  float
```

### Score

```
score = ||v||_2 / GH ,        GH = sqrt(n / (2*pi*e)) * det(L)^(1/n)
```

The Gaussian heuristic `GH` is the expected length of the shortest vector in a random
lattice of that determinant. Dividing by it makes tracks of different dimension
comparable and keeps the number interpretable: **around 1.0 is about as good as the
lattice allows, and LLL lands well above it.** Lower is better.

Both rejection rules are checked in exact Python-integer arithmetic. Floating point is
never used to decide feasibility.

## Tracks

| Track | n | modulus | bits per dimension | character |
|---|---|---|---|---|
| `n40-q2e64` | 40 | ~2^64 | 1.6 | dense — short vectors plentiful, entries small |
| `n44-q2e92` | 44 | ~2^92 | 2.1 | sparse — short vectors rare, entries large |
| `n58-q2e116` | 58 | ~2^116 | 2.0 | large — LLL's approximation factor is widest here |

The second track is not a bigger first track. Bits of modulus per dimension controls how
far apart lattice points are relative to the dimension, and it changes which methods pay
off, which is why the dense and sparse tiers are separate boards.

## Worked example

Take a tiny instance with `n = 3`, `q = 1009`, `a = (337, 526)`. The basis is

```
b_0 = (1009, 0, 0)
b_1 = ( 337, 1, 0)
b_2 = ( 526, 0, 1)
```

The vector `v = 2*b_1 - b_2 - 0*b_0 = (148, 2, -1)` has norm `148.02`. Check it is in the
lattice: `2*337 - 526 = 148`, and `148 - 148 = 0`, divisible by 1009. Accepted.

Now reduce further. `3*b_1 - 2*b_2 = (-41, 3, -2)` has norm `41.2`; membership:
`3*337 - 2*526 = -41`, and `-41 - (-41) = 0`. Accepted, and five times shorter. With
`GH = sqrt(3 / (2*pi*e)) * 1009^(1/3) = 0.417 * 10.03 = 4.18`, the first vector scores
`35.4` and the second `9.9`.

Returning `(148, 2, 0)` instead would be rejected: it is short, but `2*337 = 674`, and
`148 - 674 = -526` is not divisible by 1009, so it is not a lattice vector at all.

## The baseline you have to beat

**LLL, run in two stages.** A floating-point pass pulls the entries down from the size
of `q` to something small — a float64 Gram-Schmidt on the raw basis is numerically wrong
in these dimensions, silently, so that pass is trusted only to shrink magnitudes. An
exact integral pass (de Weger's formulation, every quantity a Python integer, every
division exact) then reduces properly with `delta = 99/100`. The baseline returns the
shortest of all `n` rows of the reduced basis, not merely `b_0`.

This is not a straw man: LLL is the algorithm every lattice toolkit starts from, and it
is run here to its genuine fixed point. **Running it longer changes nothing** — it
terminates at convergence, far below its iteration cap.

## Where the room is

* **BKZ.** Block reduction with a modest block size is the standard next step:
  enumerate the shortest vector of each projected block of the Gram-Schmidt basis and
  insert it. Quality against cost is a steep trade in the block size.
* **Sampling reduction.** Form combinations of a few reduced basis vectors, then run
  Babai's nearest-plane algorithm on each candidate against the *remaining* basis
  vectors. Raw combinations of a reduced basis are long and useless; the nearest-plane
  correction is what makes them short.
* **Randomised re-reduction.** Shearing the basis by a random unimodular transform and
  reducing again does find shorter vectors — but see the honest note below before
  building your strategy around it.
* **Precision.** Work in exact integers, or reduce the entries before you trust any
  float.

## Honest notes

* **Much of the gap over the baseline is compute, not algorithm.** Measured on these
  tracks: a reference solver combining sampling reduction with a few randomised
  restarts beats plain LLL by 11%, 10% and 16% respectively. But if the baseline is
  itself given a few randomised restarts — the same reduction from a different corner
  of the lattice, roughly three times the compute — the remaining margin falls to about
  0%, 2% and 0%. In other words a large share of the available improvement here is
  bought with CPU time rather than with a better algorithm. Treat the leaderboard
  accordingly, and expect submissions that simply restart more.
* **These dimensions are reachable.** At `n` between 40 and 58 the true shortest vector
  is often within reach of a determined search, so the board is likely to converge on
  near-optimal answers and then stall. The dimensions are capped by what pure Python
  and numpy can reduce on two cores, not by what would make the problem hardest.

## Provenance

The reduction algorithm the baseline implements is **LLL — A. K. Lenstra, H. W. Lenstra
Jr. and L. Lovasz, "Factoring polynomials with rational coefficients", Mathematische
Annalen 261 (1982), 515–534**. The exact integral stage follows **B. M. M. de Weger**'s
integer formulation of LLL. The instance family follows **Goldstein & Mayer, "On the
equidistribution of Hecke points" (2003)**, which is the construction the **TU Darmstadt
SVP Challenge** uses for its random lattices.

The formulation here — q-ary knapsack basis, score as Euclidean norm normalised by the
Gaussian heuristic — is the standard one. No third party's code, instance generator or
scoring implementation is reproduced; everything in this package was written for it.
