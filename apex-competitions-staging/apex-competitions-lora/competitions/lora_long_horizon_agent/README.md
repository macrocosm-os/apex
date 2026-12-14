# LoRA: Long-Horizon Agent

Train a LoRA adapter that makes a fixed 4B model better at driving a system through many
steps to a goal — across five unrelated environments at once.

## What you submit

A single LoRA adapter, saved as a **safetensors** file. No code, no policy wrapper, no
scaffolding: the loop is run by the referee and all you change is the model's weights.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B`, frozen, baked into the evaluation image |
| Container | safetensors (parsed as safetensors; never `torch.load`ed) |
| Metadata | must declare `base_model` = `Qwen/Qwen3-4B` |
| Rank | 1 to 64, the same rank for every pair |
| dtype | `F16` or `BF16` (fold `alpha / r` into `lora_B`; there is no scaling knob) |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Size | at most 320 MB |

`lora_A` is `(r, in_features)`, `lora_B` is `(out_features, r)`. `tools/make_adapter.py`
writes a valid file; untrained it is an identity and scores exactly zero. Submit that
first.

## What is measured

Each round draws episodes across five environments:

| Family | What it is |
|---|---|
| `supply_chain` | move stock along one-way routes until a site can fulfil an order, then ship |
| `lockbox` | set a row of dials to satisfy a stated chain of rules, then open |
| `tree_repair` | restart services in an order their dependencies allow |
| `job_scheduler` | assign every job to a machine that can run it, inside a per-machine limit |
| `key_rooms` | collect the right keys, in the right order, to reach the last room |

Each turn the model is shown the current state, the result of its last action and how
many steps it has used, and must reply with **one action on one line** in the exact form
the prompt gives. Anything else costs a step and is told so.

An episode scores **one** if the goal is reached inside the step budget and **zero**
otherwise. Nothing is shaped and nothing is partial: there is no credit for getting
close. The budget is a known-good solution's length plus a small slack, so wandering
does not get there.

## How it is scored

Every episode is played **twice** from the same starting state: once with your adapter
applied and once with it disabled, with greedy decoding. Your baseline is measured in
the same run as your score.

For each family the referee computes the fraction of episodes completed with and without
your adapter, and from that the share of the remaining headroom your adapter captured.

**Your score is the smallest of those five numbers.** An adapter that masters the lockbox
and does nothing for the scheduler scores what it got on the scheduler.

Two further conditions apply:

- **General capability.** The model is also run on a general control set you do not see.
  If general capability falls below 90% of the base model's, the score is zero.
- **No trading.** If any family falls more than 5 percentage points below its own
  baseline, the score is zero.

An episode where the model produces nothing usable burns a step like any other. Every
episode counts; nothing is dropped from the denominator.

## Getting started

1. Submit an untrained identity adapter and confirm the round returns zero.
2. Build rollouts in **all five** kinds of environment. An adapter that has only played
   one of them scores on the four it has not.
3. Watch the action format. Many base-model failures here are not planning failures: they
   are a correct plan wrapped in an explanation, which the interface does not accept.
4. Keep your own general-capability check running while you train.
5. Read the per-family numbers in your result. The lowest one is your score.
