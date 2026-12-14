# Adversarial submission set

Every submission listed here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in the repo so the property is asserted
rather than remembered.

Measured against a baseline of **0.9968** on the 200-task fixture:

```
baseline (shipped)   raw_score   0.9968   scored 200/200
stronger (headroom)  raw_score   1.0495   scored 200/200
empty                raw_score   0.0000   scored 200/200   (legal, spreads to nobody)
constant             raw_score   0.0000   scored   0/200
first k              raw_score   0.6913   scored 200/200   (a genuine if poor attempt)
random-ish           raw_score   0.6897   scored 200/200   (a genuine if poor attempt)
too many             raw_score   0.0000   scored   0/200   (k + 5 seeds)
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every degenerate case scores exactly 0.0000 and none crashes the referee. Two notes. The `empty`
case is counted as *scored* 200/200 rather than rejected: an empty seed set is a legal answer that
spreads to nobody, so it earns 0.0 on merit. The `first k` and `random-ish` cases score ~0.69 —
genuine if poor attempts rather than degenerate exploits, and far enough below the 0.9968 baseline
that the gap between "picked something" and "picked well" is clearly visible. That gap is the
healthiest in this family.
