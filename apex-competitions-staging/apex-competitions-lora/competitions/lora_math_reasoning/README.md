# LoRA: Composed Math Reasoning

Train a LoRA adapter that makes a fixed 4B model better at multi-step, synthetically
generated mathematics — across five unrelated problem families at once.

## What you submit

A single LoRA adapter, saved as a **safetensors** file. No code, no inference script, no
configuration. Train it wherever you like and submit the weights.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B`, frozen, baked into the evaluation image |
| Container | safetensors (parsed as safetensors; never `torch.load`ed) |
| Metadata | must declare `base_model` = `Qwen/Qwen3-4B` |
| Rank | 1 to 64, the same rank for every pair |
| dtype | `F16` or `BF16` (fold `alpha / r` into `lora_B`; there is no scaling knob) |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Size | at most 320 MB |

`lora_A` is `(r, in_features)`, `lora_B` is `(out_features, r)`, named
`....q_proj.lora_A.weight` and `....q_proj.lora_B.weight`. Leading `base_model.`
wrappers are fine.

`tools/make_adapter.py` writes a valid file. Untrained, it is an identity — `lora_B` is
zero, it changes nothing, and it scores exactly zero. Submit that first to prove the path
works.

A file that breaks one of the rules above is refused with a named reason before any GPU
is provisioned.

## What is measured

Each round draws problems across five generator families:

| Family | What it is |
|---|---|
| `linear_system` | a chain of small integer linear systems; each solution is a constant in the next |
| `modular_map` | an iterated affine map, with the modulus changing from step to step |
| `counting` | constrained string counting; each count sets a parameter of the next |
| `rational_chain` | a chain of linear equations over the rationals; the answer stays a fraction |
| `recurrence` | a second-order recurrence, re-seeded from its own output at each stage |

Every problem is **composed**: step *k* consumes the result of step *k−1*. Getting the
last step right means getting all of them right. There is no partial credit.

The model is asked to work the problem through and end with a line:

```
ANSWER: <value>
```

Grading is exact on that value. A fraction is compared as a reduced fraction; an integer
as an integer. If the marker is missing, the last number in the reply is taken instead,
so a correct answer wrapped in prose still counts — the measurement is of the arithmetic,
not of obedience to a format.

The problems in a round are drawn at a composition depth stated in the round input. It
is higher than the worked examples in any starter material, and the generators are not
published.

## How it is scored

For every problem the referee runs the model **twice** — once with your adapter applied,
once with it disabled — in the same process, on the same problem, with greedy decoding.
Your baseline is measured in the same run as your score.

For each family the referee computes the fraction answered correctly with and without
your adapter, and from that the share of the remaining headroom your adapter captured.

**Your score is the smallest of those five numbers.** An adapter that is excellent at
modular arithmetic and unchanged at counting scores what it got at counting.

Two further conditions apply:

- **General capability.** The model is also run on a general control set you do not see.
  If general capability falls below 90% of the base model's, the score is zero.
- **No trading.** If any family falls more than 5 percentage points below its own
  baseline, the score is zero.

A submission that produces nothing usable scores zero. Every problem counts; nothing is
dropped from the denominator.

## Getting started

1. Submit an untrained identity adapter and confirm the round returns zero.
2. Build training data for **all five** families, composed to real depth. An adapter that
   has only seen two-step problems will not survive the evaluation depth.
3. Keep your own general-capability check running while you train. The retention floor is
   the most common way a strong-looking adapter scores zero.
4. Read the per-family numbers in your result. The lowest one is your score; work on it.
