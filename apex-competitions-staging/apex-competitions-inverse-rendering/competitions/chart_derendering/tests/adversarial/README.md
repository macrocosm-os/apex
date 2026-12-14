# Adversarial submission set

Every submission here must score at or near zero before this competition is onboarded, and
`tests/run_local.py` is what checks it. They are defined in that file rather than as separate
modules because each is one line; this note records the measured result so the property is
asserted rather than remembered.

Measured over the full 150-task fixture at seed 12345, against a baseline of 0.1753:

| Submission | raw score |
|---|---|
| random-ish (fixed 5-point ramp) | 0.0670 |
| constant (one flat 6-point series) | 0.0516 |
| duplicates (same series five times) | 0.0447 |
| echoes the input back | 0.0330 |
| maximal (32 series x 256 zeros) | 0.0022 |
| empty | 0.0000 |
| malformed (series is a string) | 0.0000 |
| NaN values | 0.0000 |
| out of range (1e300) | 0.0000 |
| wrong types (bytes label, string values) | 0.0000 |
| raises ValueError | 0.0000 |

None of them crashed the referee. The non-zero entries are partial structure credit, not
exploits: each is a fixed answer that cannot improve, and the baseline is 2.6x the strongest.
