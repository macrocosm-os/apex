# LoRA Adapter Competitions

A reusable evaluator for competitions where miners post-train off-chain against a
**frozen, pinned base model** and submit only a LoRA adapter. Apex applies the adapter
and scores it.

This generalises what `aurelius_steering` already proved on Apex: a pinned base model, a
small safetensors artifact, structural validation before any GPU is provisioned, and a
headroom-normalised score gated on a second check that closes the degenerate strategy.

## Why adapter-only

Every submission in a round differs from every other by exactly one artifact against an
identical frozen base. That makes submissions directly comparable in a way full-model
submissions are not, makes entry cheap, and makes evaluation cheap — the base model is
loaded once per GPU and adapters are swapped over it.

## Submission format

One `.safetensors` file containing paired `lora_A` / `lora_B` tensors, plus metadata.

| Field | Requirement |
|---|---|
| metadata `base_model` | Must equal the round's pinned base model exactly |
| tensor pairs | `<module>.lora_A.weight` shape `(r, in)`, `<module>.lora_B.weight` shape `(out, r)` |
| rank `r` | Identical across every pair, within the round's `[min_rank, max_rank]` |
| dtype | `F16`, `BF16` or `F32` |
| values | All finite — no NaN, no infinity |
| target modules | Only the modules the round declares |
| size | Within the round's byte ceiling |

Every failure is a **typed rejection** naming the rule broken, returned before a GPU is
provisioned, not a silent zero at end-of-round. Validation is pure CPU and runs in
milliseconds.

### Sizing a round

An all-layer adapter on a 4B model costs roughly `rank × 2.06M` parameters:

| Rank | Parameters | fp16 size |
|---|---|---|
| 12 | ~25M | ~50 MB |
| 32 | ~66M | ~132 MB |
| 64 | ~132M | ~264 MB |
| 128 | ~264M | ~528 MB |

The rank ceiling and the submission size limit have to be set together. A round capped
at rank 12 fits a 50 MB artifact limit unchanged; anything above that needs the ceiling
raised.

## Scoring

Per environment, normalised by **remaining headroom** so a hard environment and an easy
one are comparable:

```
headroom_captured = clip((raw - baseline) / (ceiling - baseline), 0, 1)
```

The round score is the mean across environments — subject to two gates, either of which
zeroes it.

### The retention gate

A LoRA adapter optimised hard against one reward will find catastrophic forgetting,
because destroying general capability is the cheapest route to a high task score.
General capability is therefore measured on a **control set the miner never sees**, and
an adapter that falls below the floor (default 90% of base capability) scores zero on
whatever specialisation it bought.

This is the direct analogue of the coherence gate in `aurelius_steering`: there, a
completion that is on-concept but incoherent scores zero; here, an adapter that is
on-task but has wrecked the model scores zero.

### The Pareto gate

Mean reward across environments can be gamed by sacrificing some to spike others. Any
environment regressing more than `max_regression` below its own baseline zeroes the
score. The tolerance is small but non-zero, because rollout scoring is noisy and a hard
rule would fail adapters for sampling variance rather than real damage.

### Why multi-environment is not optional

Published work finds LoRA matches full fine-tuning on single-task RL at ranks as low as
1 — RL carries roughly one bit per episode, so even a rank-1 adapter has far more
capacity than the task can fill (*LoRA Without Regret*, Schulman et al., 2025;
reproduced in HuggingFace TRL).

A single-environment adapter competition is therefore decided by rollout budget, not by
research: rank, learning rate and batch size all have published answers. Requiring one
adapter to hold competence across many heterogeneous environments at once is what pushes
the task back into the regime where adapter capacity actually binds, and it is what makes
the result worth publishing.

## What is in this package, and what is not

Implemented and tested here, CPU-only:

- `validation.py` — structural validation of a submitted adapter against a round spec
- `scoring.py` — headroom normalisation, both gates, and `StandardEvalMetadata` emission

**Not here:** the GPU scorer that applies an adapter and runs rollouts. That binds to
the RL product's rollout service, and a stub would be a second, diverging implementation
of something that already exists. Wiring these two together is the remaining work, and
it is the only part of this competition family that is not ready.

## Provenance

The evaluation pattern is adapted from Apex's own `aurelius_steering` competition
(Aurelius SN37 × Macrocosmos SN1). Environment families are intended to be drawn from
Prime Intellect's Environments Hub (`verifiers` format). The LoRA method is Hu et al.,
2021; the rank findings referenced above are *LoRA Without Regret*, Thinking Machines,
2025.
