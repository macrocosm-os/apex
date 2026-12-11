# Fast matrix multiplication

**Find a bilinear algorithm that multiplies two small matrices with fewer scalar
multiplications than schoolbook. Lower is better.**

Multiplying an `a x b` matrix by a `b x c` matrix the obvious way costs `a*b*c` scalar
multiplications. In 1969 Strassen showed that 2x2 needs only 7 rather than 8 — and
because the scheme applies recursively to block matrices, that saving compounds into an
asymptotically faster algorithm. The exact minimum for small shapes is still open, which
is why this problem keeps attracting new search methods, most recently AlphaTensor.

## The object you are searching for

Fix the shape `(a, b, c)`. The **matrix multiplication tensor** `T` has three axes, one
per operand:

```
T[(i,j), (j',k), (i',k')] = 1   if i == i' and j == j' and k == k'
                          = 0   otherwise
```

with row-major vectorisation throughout: `A[i,j]` is index `i*b + j`, `B[j,k]` is
`j*c + k`, `C[i,k]` is `i*c + k`.

An algorithm using `R` multiplications is a set of `R` triples of integer vectors
`(u_r, v_r, w_r)`, of lengths `a*b`, `b*c` and `a*c`, satisfying

```
sum_r  u_r (x) v_r (x) w_r  ==  T
```

Equivalently: compute the `R` products

```
m_r = (u_r . vec(A)) * (v_r . vec(B))
```

and read the answer off as `vec(C)[s] = sum_r w_r[s] * m_r`. Only the `m_r` count.
Additions and scalar multiples are free in this model, which is the standard convention
— they are lower-order once the scheme is applied recursively.

## Submission format

`solve(instance)` returns a **2-D integer array of shape `(R, a*b + b*c + a*c)`**. Row
`r` is the concatenation `u_r | v_r | w_r`.

| | |
|---|---|
| dtype | any integer or integral float (`3.0` is fine, `3.1` is not) |
| entries | integers in `[-64, 64]` |
| `R` | at least 1, at most four times schoolbook |
| order of rows | irrelevant — rank-1 terms commute |

**Your score is `R`. Lower is better.**

### Verification is exact

The referee reconstructs `sum_r u_r (x) v_r (x) w_r` in integer arithmetic and requires
it to equal `T` entry for entry. There is **no tolerance of any kind**. This is
deliberate: a decomposition that is almost right is not a slightly worse algorithm, it
is an algorithm that computes something other than the matrix product, and a tolerance
would put such schemes on the leaderboard above correct ones. Floating-point factors are
accepted only when every entry is exactly integral, and they are cast to integers before
the check.

## Tracks

Each track is its own competition with its own leaderboard.

| Track | Shape | Schoolbook | Best known | Status |
|---|---|---|---|---|
| `2x2x2` | (2x2)(2x2) | 8 | **7** (Strassen 1969) | proven optimal |
| `3x3x3` | (3x3)(3x3) | 27 | **23** (Laderman 1976) | open below 23 |
| `2x3-by-3x2` | (2x3)(3x2) | 12 | **11** (Hopcroft & Kerr) | proven optimal |

The square and rectangular shapes are not three sizes of one problem: rectangular ranks
behave differently and reward a different search, which is why they are separate boards.

## Worked example — Strassen on the `2x2x2` track

Schoolbook needs 8 products. Strassen needs 7:

```
m1 = (a11 + a22)(b11 + b22)      m5 = (a11 + a12) b22
m2 = (a21 + a22) b11             m6 = (a21 - a11)(b11 + b12)
m3 = a11 (b12 - b22)             m7 = (a12 - a22)(b21 + b22)
m4 = a22 (b21 - b11)

c11 = m1 + m4 - m5 + m7          c12 = m3 + m5
c21 = m2 + m4                    c22 = m1 - m2 + m3 + m6
```

As a submission, `m1` becomes one row. Its `u` is the A-combination `a11 + a22`, its `v`
is the B-combination `b11 + b22`, and its `w` records that `m1` appears in `c11` with
coefficient `+1` and in `c22` with coefficient `+1`:

```
u = [1, 0, 0, 1]      # a11 a12 a21 a22
v = [1, 0, 0, 1]      # b11 b12 b21 b22
w = [1, 0, 0, 1]      # c11 c12 c21 c22
row = [1,0,0,1, 1,0,0,1, 1,0,0,1]
```

Build the other six rows the same way, stack them into a `(7, 12)` array, return it.
Score 7, against the baseline's 8 — a 12.5% improvement.

## The baseline you have to beat

The shipped baseline is **schoolbook**: `a*b*c` rows, each with a single `1` in each of
`u`, `v` and `w`. That is the honest floor here. There is no competent heuristic sitting
between schoolbook and a genuine rank decomposition — finding *any* scheme below `a*b*c`
is the entire content of the problem, so beating the baseline by one multiplication is
already a real result.

## Where the room is

* Alternating least squares on the three factor matrices, with rounding and repair, is
  the workhorse method. Seed it from a perturbed known scheme rather than from noise.
* SAT and ILP encodings of the exactness constraints are competitive at these sizes,
  because the entries can be restricted to `{-1, 0, 1}` without loss for all known
  schemes.
* The tensor has a large symmetry group — the three factor roles are cyclically
  permuted by transposition — so you can fix part of a solution and search the quotient.
* Every instance in a round is the same tensor. There is nothing to carry from one
  instance to the next; spend the whole budget on search.

## Honest notes

* **The instances carry no randomness.** The matrix multiplication tensor is a fixed
  mathematical object, so the instance seed is unused and every instance in a round is
  identical. This competition is a search over *algorithms*, not over instances. A round
  is therefore a re-measurement of the same question rather than a sample from a
  distribution, and the leaderboard will top out at the best known rank for each shape
  until somebody beats it.
* **Two of the three tracks have proven-optimal targets.** `2x2x2` cannot go below 7 and
  `2x3-by-3x2` cannot go below 11, so those boards are calibration tiers: they reward
  rediscovering a known result, not finding a new one. `3x3x3` is the research tier —
  23 has stood since 1976 and no decomposition of rank 22 over the integers is known.

## Provenance

The problem is the tensor rank of matrix multiplication, opened by **V. Strassen,
"Gaussian elimination is not optimal", Numerische Mathematik 13 (1969), 354–356**, and
carried forward by **J. D. Laderman, "A noncommutative algorithm for multiplying 3x3
matrices using 23 multiplications", Bulletin of the AMS 82 (1976), 126–128**, by
**Hopcroft & Kerr** for rectangular shapes, and most recently by **AlphaTensor**
(Fawzi et al., *Discovering faster matrix multiplication algorithms with reinforcement
learning*, Nature 610, 2022). It is listed as an open challenge on
openchallengelist.com.

The formulation used here — tensor rank, exact integer verification, score equal to the
number of rank-1 terms — is the standard formulation of the problem, which is public and
uncontested. No third party's scoring code or instance generator is reproduced. The
known decompositions quoted above are published results and are cited to their authors;
they are used in this package only by the audit's reference solver and are not shipped
to miners.
