# Sparse regression

Pick at most `k` of the `p` available features. The referee refits ordinary least
squares on the **training** split using only the features you picked, then measures mean
squared error on a large **held-out** split drawn from the same distribution.

**Lower is better.**

This is best-subset selection: the fit is trivial once the subset is chosen, and the
subset is the entire problem.

## The objective

```
coefficients = argmin_b || y_train - X_train[:, S] b ||^2        (the referee fits this)
error        = mean( ( y_holdout - X_holdout[:, S] coefficients )^2 )
```

where `S` is your selection, `|S| <= k`.

Two consequences worth reading twice:

* **You do not submit coefficients.** The referee always refits on the training split,
  so there is no way to win by writing down numbers that happen to suit the holdout.
* **The error is out of sample.** A subset chosen to minimise *training* error is the
  classic losing move here: training residual sum of squares falls monotonically as the
  fit chases noise, and the holdout then charges you for it.

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.X` | `(n_train, p)` float64 training design |
| `instance.y` | `(n_train,)` float64 training response |
| `instance.X_holdout` | `(n_holdout, p)` float64 scoring design |
| `instance.y_holdout` | `(n_holdout,)` float64 scoring response |
| `instance.k` | the feature budget: at most this many indices |

Return either a list/array of unique feature indices, or a 0/1 mask of length `p`:

```python
return np.array([3, 11, 42, 57])        # index list
return mask                             # or a 0/1 vector of length p
```

Rules enforced by `verify`, each of which rejects the submission outright:

* 1-D, real-numeric, integer-valued, finite — no NaN, no infinity, no complex;
* no duplicate indices;
* every index in `[0, p)`;
* **at most `k` features — over budget is a rejection, not a penalty.**

An empty selection is legal (it scores as the null model) but will never win. A rejected
submission scores as infeasible for that instance, which costs more than a mediocre
feasible answer.

### A note on the holdout being visible

`X_holdout` and `y_holdout` are fields on the instance, so a submission can read them.
That is deliberate, and it is not an exploit:

* the holdout is **ten to thirty times larger than the training split**, so its mean
  squared error is a low-variance estimate of population risk rather than a second small
  sample you could memorise;
* the referee refits coefficients on the training split regardless, so reading the
  holdout buys you nothing but a better estimate of which subset generalises.

Selecting against it is therefore population-risk minimisation under a cardinality
constraint — which is exactly the search this competition is paying for. What the
holdout rules out is the degenerate alternative of chasing training residuals.

## Worked example

```python
import numpy as np
from competition.sparse_regression.challenge import SparseRegression
from competition.openkit.rng import instance_seed

challenge = SparseRegression()
track = challenge.tracks[0]                     # decoys-p80-k10
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)
# p = 80, n_train = 200, n_holdout = 2000, k = 10

print(challenge.score(instance, []))                      # 12.809  — the null model
print(challenge.score(instance, np.arange(10)))           # 11.196  — the first ten columns
baseline = challenge.baseline(instance)                   # forward stepwise
print(baseline)                                           # [ 0  3 20 42 43 47 51 64 70 77]
print(challenge.score(instance, baseline))                # 1.696   — the bar you must beat
```

On that instance the reference solver that proves the competition has headroom reaches
about `1.572`, roughly 7% better than the baseline.

## Tracks

Three separate leaderboards, three different statistical regimes — not three sizes of
one thing.

| track | p | n_train | k | what makes it hard |
|---|---|---|---|---|
| `decoys-p80-k10` | 80 | 200 | 10 | Every signal feature has a near-duplicate twin carrying no coefficient. Plenty of rows, clean signal: the whole game is which twin you keep. The warm-up tier. |
| `blocks-p150-k10` | 150 | 70 | 10 | Blocks of twelve at correlation 0.92, with the true support packed into as few blocks as possible. Severe collinearity and few rows; greedy commits early and cannot take it back. |
| `wide-p400-k12` | 400 | 120 | 12 | `p` far greater than `n`. Moderate block correlation, lower SNR, and far more chances for a false positive that tracks the noise. The hard tier. |

## Instances

Each instance is drawn from

```
X ~ N(0, Sigma)      Sigma block-diagonal, AR(1) within each block
y  = X beta + noise  beta sparse, alternating signs, noise scaled to the track's SNR
```

with the training and holdout splits drawn from **separate sub-seeds** of the same
instance seed, so they are independent samples of the same distribution. On the decoys
track a set of unused columns is overwritten with noisy copies of the signal columns.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same instance on any machine.

## The baseline you are beating

**Forward stepwise selection**, done properly: at each step the candidates are
orthogonalised against everything already selected and the one giving the largest drop
in training residual sum of squares is taken. This is the textbook greedy, not a straw
man — on an uncorrelated design it is close to optimal, and it recovers the true support
outright on easy instances. It loses where it cannot revisit an early pick.

`baseline.py` is a submittable copy of it.

## Provenance

The problem is **best-subset selection in linear regression**, the classical
model-selection problem — Beale, Kendall & Mann (1967) and Hocking & Leslie (1967) for
the original branch-and-bound treatments, with the standard modern exposition in Hastie,
Tibshirani & Friedman, *The Elements of Statistical Learning*, ch. 3.

The instance generator follows the **standard synthetic design** used throughout that
literature — Gaussian design with blockwise correlated features, a sparse coefficient
vector, additive Gaussian noise at a controlled signal-to-noise ratio — rather than
reproducing any particular paper's or benchmark's instances. The decoy and packed-block
constructions are ours.

No third party's scoring is reproduced here: the objective is out-of-sample mean squared
error, which is the standard way the problem is evaluated, written from the problem
statement. There is no licence to carry, the underlying problem being classical.
