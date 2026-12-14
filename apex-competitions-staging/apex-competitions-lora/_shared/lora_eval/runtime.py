"""Player-side runtime: the frozen base model, the miner's adapter, batched greedy decode.

This module is in the PLAYER image, so a miner can read every line of it. That is fine
and deliberate — there is nothing here to hide. What is worth knowing is what it
guarantees, because the whole comparison rests on it:

1. **The submitted bytes are never executed.** The artifact is parsed as a
   `safetensors` file and nothing else. `torch.load` is never called on it. A torch
   pickle is arbitrary code execution; safetensors is a length-prefixed header plus raw
   tensor bytes and cannot carry a callable. The spec's `artifact_type` is
   `torchscript` only because that is the enum member that means "write these raw bytes
   to `target_path` without inspecting them" — the container we actually require is
   safetensors, and an adapter saved any other way is refused by the validator with a
   typed reason.

2. **Base and adapted generations come from the same process, same weights, same
   decode.** The adapter is applied as a residual branch on the targeted linear layers
   with an on/off flag, not merged into the weights. Toggling the flag is exact: the
   base pass is the untouched `nn.Linear`, bit-for-bit what it was before the file
   arrived. That is what makes "did this adapter improve anything" a paired measurement
   rather than a comparison against a number recorded on some other machine last month.

3. **Decoding is greedy.** Temperature 0, no sampling, no seed anywhere in the decode
   path. Nothing in a score may depend on a sampler draw, and a paired base/adapter
   comparison is worthless if either side is noisy.

The adapter is applied as `W x + B (A x)` with **no scaling factor**. Fold your
`alpha / r` into `lora_B` when you save. One less knob is one less thing that can be
declared one way and meant another.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .policy import ROUND_SPEC
from .validation import AdapterFacts, ValidationResult, describe_rejection, validate_adapter

#: Where the platform writes the miner's artifact (spec.submission.target_path).
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "/app/adapter.pt")
#: Where the base model weights were baked in at image build time.
BASE_MODEL_DIR = os.environ.get("BASE_MODEL_DIR", "/models/base")


@dataclass
class LoadReport:
    """What happened when the adapter was loaded. Reported to the referee verbatim."""

    accepted: bool
    reason: str
    facts: dict[str, Any] | None = None
    applied_modules: int = 0


def _normalise_prefix(name: str) -> str | None:
    """Turn a LoRA tensor name into the module path it adapts, or None if it is not one.

    Accepts the shapes every LoRA trainer emits:
        base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight
        model.layers.3.self_attn.q_proj.lora_A
    Resolution against the real model is by suffix match, so the number of `base_model.`
    wrappers in front does not matter.
    """
    import re

    match = re.match(r"^(?P<prefix>.+?)\.lora_(?:A|B)(?:\.weight)?$", name)
    if not match:
        return None
    prefix = match.group("prefix")
    while prefix.startswith("base_model."):
        prefix = prefix[len("base_model.") :]
    return prefix


class _LoRALinear:
    """A residual branch bolted onto one `nn.Linear`, switchable without touching it.

    Implemented as a forward hook rather than a module swap so that disabling it returns
    the exact original computation — no re-wrapping, no dtype round-trip, nothing to
    drift between the base pass and the adapted pass.
    """

    def __init__(self, module: Any, a: Any, b: Any) -> None:
        self.module = module
        self.a = a  # (r, in_features)
        self.b = b  # (out_features, r)
        self.enabled = False
        self._handle = module.register_forward_hook(self._hook)

    def _hook(self, _module: Any, inputs: tuple, output: Any) -> Any:
        if not self.enabled:
            return output
        x = inputs[0]
        delta = (x @ self.a.transpose(0, 1)) @ self.b.transpose(0, 1)
        return output + delta.to(output.dtype)


class AdapterRuntime:
    """Loads the base model once, applies the adapter if it is legal, generates in batches."""

    def __init__(self, max_new_tokens_cap: int = 512) -> None:
        self.max_new_tokens_cap = max_new_tokens_cap
        self.report = LoadReport(accepted=False, reason="not loaded yet")
        self._branches: list[_LoRALinear] = []
        self._ready = False
        self.model = None
        self.tokenizer = None

    # -- loading ---------------------------------------------------------------

    def load(self) -> LoadReport:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left padding: with right padding a batched greedy decode continues from pad
        # tokens and the shorter prompts in a batch come back as garbage.
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.report = self._apply_adapter()
        self._ready = True
        return self.report

    def _apply_adapter(self) -> LoadReport:
        import torch

        result: ValidationResult = validate_adapter(ADAPTER_PATH, ROUND_SPEC)
        if not result.accepted:
            # Not an exception: a rejected adapter still serves, it just serves the base
            # model and reports why. The referee turns that into a scored zero. A player
            # that refuses to start is a player the referee cannot distinguish from a
            # platform fault, and the difference matters for who gets charged.
            return LoadReport(accepted=False, reason=describe_rejection(result))

        facts: AdapterFacts = result.facts  # type: ignore[assignment]
        from safetensors import safe_open

        pairs: dict[str, dict[str, Any]] = {}
        with safe_open(ADAPTER_PATH, framework="pt") as handle:
            for key in handle.keys():
                prefix = _normalise_prefix(key)
                if prefix is None:
                    continue
                side = "A" if ".lora_A" in key else "B"
                pairs.setdefault(prefix, {})[side] = handle.get_tensor(key)

        by_suffix = {name: module for name, module in self.model.named_modules()}
        device = next(self.model.parameters()).device
        applied = 0
        for prefix, sides in pairs.items():
            target = by_suffix.get(prefix)
            if target is None:
                matches = [m for name, m in by_suffix.items() if name.endswith("." + prefix)]
                target = matches[0] if len(matches) == 1 else None
            if target is None or not hasattr(target, "weight"):
                continue
            a = sides["A"].to(device=device, dtype=torch.bfloat16)
            b = sides["B"].to(device=device, dtype=torch.bfloat16)
            if a.shape[1] != target.weight.shape[1] or b.shape[0] != target.weight.shape[0]:
                # Right rank, wrong fan-in/fan-out for the module it names. Refusing the
                # whole adapter rather than skipping the branch: a partially applied
                # adapter is not the artifact anyone submitted.
                return LoadReport(
                    accepted=False,
                    reason=f"shape_mismatch: {prefix} does not fit the base module it names",
                )
            self._branches.append(_LoRALinear(target, a, b))
            applied += 1

        if applied == 0:
            return LoadReport(
                accepted=False,
                reason="unknown_target_module: no adapter tensor resolved to a base model module",
            )

        return LoadReport(
            accepted=True,
            reason="accepted",
            facts={
                "base_model": facts.base_model,
                "rank": facts.rank,
                "num_layers_touched": facts.num_layers_touched,
                "target_modules": facts.target_modules,
                "total_parameters": facts.total_parameters,
                "size_bytes": facts.size_bytes,
            },
            applied_modules=applied,
        )

    # -- generation ------------------------------------------------------------

    def is_ready(self) -> bool:
        return self._ready

    def _set_adapter(self, enabled: bool) -> None:
        for branch in self._branches:
            branch.enabled = enabled

    def generate(self, prompts: list[list[dict[str, str]]], max_new_tokens: int, with_adapter: bool) -> list[str]:
        """Greedy-decode a batch of chat prompts. Returns completions in input order."""
        import torch

        if not prompts:
            return []
        cap = max(1, min(int(max_new_tokens), self.max_new_tokens_cap))
        texts = [
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for messages in prompts
        ]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        batch = {k: v.to(next(self.model.parameters()).device) for k, v in batch.items()}

        self._set_adapter(with_adapter and self.report.accepted)
        try:
            with torch.no_grad():
                output = self.model.generate(
                    **batch,
                    max_new_tokens=cap,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        finally:
            self._set_adapter(False)

        start = batch["input_ids"].shape[1]
        return self.tokenizer.batch_decode(output[:, start:], skip_special_tokens=True)
