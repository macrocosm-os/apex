# Adversarial submission set

Every submission listed here must score 0.0 — or, where it is a genuine but terrible attempt
rather than a degenerate exploit, a defensibly near-zero number far below the baseline —
before this competition is onboarded, and none may crash the referee. `tests/run_local.py` is
what checks it: it drives the real referee over the full 200-task fixture with each of them.

Measured on the fixture at seed 12345, against a baseline of 0.7487:

```
empty                    0.0000      constant                 0.0000
random-ish (one route)   0.0000      partial (one unserved)   0.0000
malformed                0.0000      nan                      0.0000
duplicates               0.0000      out of range             0.0000
raises                   0.0000      maximal (singletons)     0.2178  <- feasible, dreadful
```

A referee crash would be a designer failure scored against the competition rather than the
submission, which would make crashing the scorer pay better than answering badly. The
`raises` entry exists specifically to assert that it does not.
