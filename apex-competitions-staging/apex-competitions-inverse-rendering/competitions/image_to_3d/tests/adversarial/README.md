# Adversarial submission set

`billboard.py` is the submission this competition exists to defeat: a flat wall of 64
coloured tiles that reproduces the input view and understands nothing. It is a real module
rather than a one-liner because it is the design's central claim, and it must be runnable.

The rest are defined inline in `tests/run_local.py`.

Measured over the full 150-task fixture at seed 12345, against a baseline of 0.2904 and a
ceiling (returning the true scene) of 1.5386:

| Submission | raw score | mean IoU |
|---|---|---|
| random-ish (four fixed boxes) | 0.1524 | 0.1408 |
| maximal (64 copies of one huge sphere) | 0.1182 | 0.1362 |
| constant (one grey sphere at the origin) | 0.0730 | 0.0668 |
| duplicates (eight copies of one sphere) | 0.0665 | 0.0668 |
| **billboard.py** | **0.0120** | **0.0123** |
| empty | 0.0000 | 0.0000 |
| malformed (objects is a string) | 0.0000 | 0.0000 |
| NaN centre | 0.0000 | 0.0000 |
| out of range (1e300) | 0.0000 | 0.0000 |
| wrong types (integer shape, string centre) | 0.0000 | 0.0000 |
| raises ValueError | 0.0000 | 0.0000 |
| echoes the observation back | 0.0000 | 0.0000 |

None of them crashed the referee. The billboard is pixel-faithful from the camera it was
built for and scores 0.0120, because every camera it is scored on is one it never saw.
