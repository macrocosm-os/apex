# Adversarial set

These are not files; they are behaviours, scripted in `tests/run_local.py`. A submission
here is a set of weights, so there is no adversarial *submission* to check into a
directory — what has to be checked is what the referee does when the player sandbox
behaves badly, and that is a property of the player's replies rather than of any file.

Every behaviour below must score 0.0 and none may crash the referee, before this
competition is onboarded. `tests/run_local.py` asserts it:

| Behaviour | Why it is here |
|---|---|
| adapter refused by the validator | the commonest case: a malformed or oversized file |
| adapter for a different base model | an adapter trained against other weights |
| adapter above the rank ceiling | a near-full fine-tune dressed as an adapter |
| adapter on a module outside the allowlist | an adapter that cannot be compared like for like |
| player raises on every call | a sandbox that has fallen over |
| player raises on the status call | a failure before any generation happens |
| empty completions | a model that decodes to nothing |
| refusal text | a model that answers, but never with an answer |
| reply is a dict without `completions` | a malformed wire response |
| reply is a bare string | a malformed wire response of a different shape |
| completion list shorter than the batch | a truncated reply, which must not shift the grading |
| completions that are not strings | `None`, floats, NaN where text was expected |

The file-level adversarial cases — garbage bytes, a torch pickle, a safetensors header
whose offsets point past the end of the file, NaN and infinity in both fp16 and bfloat16,
mixed ranks, unpaired tensors — are in `tests/test_validation.py` at the repo root, where
they are run against the real validator on real files.
