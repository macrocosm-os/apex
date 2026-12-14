# Adversarial submission set

Every submission listed here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in the repo so the property is asserted
rather than remembered.

Measured against a baseline of **0.9706** on the 200-task fixture:

```
baseline (shipped)   raw_score   0.9706   scored 200/200
stronger (headroom)  raw_score   1.0169   scored 200/200
empty                raw_score   0.0000   scored 200/200   (legal, spreads to nobody)
constant             raw_score   0.0000   scored   0/200
first k              raw_score   0.9513   scored 200/200   (a genuine if poor attempt)
random-ish           raw_score   0.9483   scored 200/200   (a genuine if poor attempt)
too many             raw_score   0.0000   scored   0/200   (k + 5 seeds)
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every malformed, duplicate, over-budget, non-finite, wrong-dtype and raising case scores exactly
0.0000 and none crashes the referee. **But the two non-degenerate controls are the problem.**
`random-ish` — a plain stride across the node indices, carrying no idea at all — scores **0.9483**
against a shipped baseline of 0.9706 and a stronger solver's 1.0169. The entire competition lives
in a band about 7 points wide, and roughly two thirds of what the best solver earns is available
to a submission that picks arbitrary nodes. The cascade saturates: at p = 0.10 on a scale-free
graph, almost any seed inside the giant component reaches most of what any other does.
