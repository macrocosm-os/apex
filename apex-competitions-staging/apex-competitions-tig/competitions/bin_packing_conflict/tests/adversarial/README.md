# Adversarial submission set

Every submission listed here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in the repo so the property is asserted
rather than remembered.

Measured against a baseline of **1.0000** on the 200-task fixture:

```
baseline (shipped)   raw_score   1.0000   scored 200/200
stronger (headroom)  raw_score   1.1394   scored 200/200
empty                raw_score   0.0000   scored   0/200
constant             raw_score   0.0000   scored   0/200
all one bin          raw_score   0.0000   scored   0/200
random-ish           raw_score   0.0000   scored   0/200
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
wrong length         raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every degenerate case scores exactly 0.0000 and none of them crashes the referee. The
`raises` case is the important one: it is a submission that throws on every task, and it
resolves to 200 scored zeros rather than an exception out of `play_game`. "random-ish"
(items cycled over three bins) is infeasible on capacity for every task, so it is rejected
rather than scored low — there is no partially-credited degenerate answer in this
competition, because any feasible packing is a real attempt.
