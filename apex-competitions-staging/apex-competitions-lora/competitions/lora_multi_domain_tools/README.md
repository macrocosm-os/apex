# LoRA: Multi-Domain Tool Use

Train a LoRA adapter that makes a fixed 4B model better at calling tools — across five
unrelated domains at once.

## What you submit

A single LoRA adapter, saved as a **safetensors** file. Nothing else: no code, no
inference script, no configuration. You train it wherever you like, on whatever data you
like, and submit the weights.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B`, frozen, baked into the evaluation image |
| Container | safetensors (the file is parsed as safetensors; it is never `torch.load`ed) |
| Metadata | must declare `base_model` = `Qwen/Qwen3-4B` |
| Rank | 1 to 64, the same rank for every pair |
| dtype | `F16` or `BF16` (fold `alpha / r` into `lora_B`; there is no scaling knob) |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Size | at most 320 MB |

Tensor names follow the usual LoRA convention — `....q_proj.lora_A.weight` and
`....q_proj.lora_B.weight`, with `lora_A` shaped `(r, in_features)` and `lora_B` shaped
`(out_features, r)`. Any number of leading `base_model.` wrappers is fine.

`tools/make_adapter.py` in this repo writes a valid file. Run it with no training and
you get an identity adapter — `lora_B` is zero, so it changes nothing and scores exactly
zero. That is the right first submission: it proves the whole path works before you have
spent a GPU hour.

If your file breaks one of the rules above it is refused with a named reason before any
GPU is provisioned, so a malformed adapter costs you a submission fee and not a round.

## What is measured

Each round draws items across five domains:

| Family | What it is |
|---|---|
| `filesystem_ops` | a filesystem shell: archiving, moving, permission bits |
| `finance_ledger` | a double-entry ledger: journal entries, reconciliation, refunds |
| `calendar_sched` | a calendar: scheduling, cancelling, finding slots |
| `network_diag` | a network console: traces, captures, interface control |
| `lab_instrument` | a lab bench: temperatures, assays, calibration |

Each item gives the model a tool catalogue as JSON and one request in plain language.
The model must reply with a single JSON object:

```json
{"name": "<tool name>", "arguments": {"...": "..."}}
```

It is graded structurally: the tool name must be right and every argument must be right.
Arguments are compared numerically where they are numbers and case-folded where they are
strings. There is no partial credit and no judge model.

The requests are not literal. Arguments often have to be derived rather than copied — a
permission described in words, an amount in pounds where the tool wants minor units, a
duration in English where the tool wants seconds. Catalogues contain tools that are not
the right one, including ones with names close to the right one.

## How it is scored

For every item the referee runs the model **twice**: once with your adapter applied and
once with it disabled, in the same process, on the same item, with greedy decoding. The
baseline is therefore measured in the same run as your score, not recalled from a table.

For each family, the referee computes the fraction of items answered correctly with and
without your adapter, and from that the share of the remaining headroom your adapter
captured.

**Your score is the smallest of those five numbers.** An adapter that is excellent at one
domain and unchanged at the others scores what it got on its worst domain, which is
nothing.

Two further conditions apply:

- **General capability.** The model is also run on a general control set you do not see.
  If general capability falls below 90% of the base model's, the score is zero whatever
  the families say.
- **No trading.** If any family falls more than 5 percentage points below its own
  baseline, the score is zero.

A submission that fails to produce usable output — empty replies, a model that cannot
decode, an adapter that cannot be applied — scores zero. Every item counts; nothing is
dropped from the denominator.

## Getting started

1. `python tools/make_adapter.py adapter.safetensors --rank 16` and submit it. Confirm
   the round runs and returns zero.
2. Build training data for **all five** domains. Data for one of them will not move your
   score.
3. Hold out your own general-capability check while you train. The retention floor is the
   most common way a strong-looking adapter scores zero.
4. Submit, read the per-family numbers in the result, and work on whichever family is
   lowest. That one is your score.
