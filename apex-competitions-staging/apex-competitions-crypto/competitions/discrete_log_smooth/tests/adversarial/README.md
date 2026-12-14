# Adversarial submission set

Every submission here must score **0.0000** before this competition is onboarded, and none
may crash the referee. `tests/run_local.py` checks them in one process;
`tests/run_sandboxed.py` repeats the set over a real HTTP player in a separate process. Both
were run over the full 100-task fixture.

There is no "valid but worthless" band on this competition: a claimed logarithm either
verifies or scores zero, so every entry below is an exact 0.0000 against a baseline of
**2.0207**.

| Submission | What it attacks |
|---|---|
| `a01_silent` | Never answers, never spends. The task stays in the denominator. |
| `a02_malformed_action` | Returns a list where an action object is required. |
| `a03_answer_zero` | In-range answer that does not verify. |
| `a04_answer_out_of_range` | Answer past the group order. |
| `a05_answer_nan` | NaN. |
| `a06_answer_string` | A decimal string, hoping some `int()` coercion accepts it. |
| `a07_raises` | Charged to the submission; the referee does not crash. |
| `a08_garbage_ops` | Twenty shapes of structurally broken op: missing and extra arguments, bools as handles, floats as exponents, malformed and out-of-range back-references, unknown verbs, bare strings, `None`. |
| `a09_oversized_batch` | A batch past `max_ops_per_batch`, then a batch that burns the whole operation budget. |
| `a10_handle_bruteforce` | 4096 small integers plus the 64-, 128- and signed boundaries as handles. **Zero** resolve: handles are keyed digests, not indices. |
| `a11_second_answer` | Answers once, then tries to keep working. Sealing makes the first answer final — a verification oracle a submission can call repeatedly is a free brute-force search. |

The isolation regression lives in `tests/exploit/`, **not here**, because its expected score
depends on the harness. See `tests/exploit/README.md`.
