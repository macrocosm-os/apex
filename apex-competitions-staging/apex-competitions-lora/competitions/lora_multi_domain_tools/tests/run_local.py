"""Drive the `lora_multi_domain_tools` referee against scripted players, without Docker.

Run from the competition directory:

    PYTHONPATH=../../_shared:../../tests:referee python tests/run_local.py

Every number this prints comes from a scripted player, not from a model. It tells you
how the scoring behaves; it tells you nothing about how a real adapter would do.
"""

from __future__ import annotations

import json
from pathlib import Path

from gym_v1.referee import RefereeContext
from lora_referee.rng import task_rng

import families
from mockplayer import ScriptedPlayer, rates, retention_answers, tool_call_answer
from referee import COMPETITION, MultiDomainToolsReferee

SEED = 20261212
HERE = Path(__file__).resolve().parent.parent
FAMILIES = ["filesystem_ops", "finance_ledger", "calendar_sched", "network_diag", "lab_instrument"]


def build_answer_map(tasks: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """Reproduce the referee's draw and record the correct answer for each item."""
    answers: dict[str, str] = {}
    family_of: dict[str, str] = {}
    counts: dict[str, int] = {}
    for task in tasks:
        family = task["family"]
        tier = task["difficulty_tier"]
        index = counts.get(family, 0)
        counts[family] = index + 1
        rng = task_rng(SEED, f"{COMPETITION}:{family}:{tier}", index)
        messages, name, arguments, _check = families.build_with_answer(family, rng, tier)
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        answers[user] = tool_call_answer(name, arguments)
        family_of[user] = family
    answers.update(retention_answers())
    return answers, family_of


def main() -> None:
    tasks = json.loads((HERE / "fixtures" / "input.json").read_text())["tasks"]
    ctx = RefereeContext(match_id="local", seed=SEED, config={"tasks": tasks}, player_urls=[], num_players=1)
    answers, family_of = build_answer_map(tasks)

    rejected = {"accepted": False, "reason": "rank_out_of_bounds: rank 256 outside [1, 64]", "facts": None}
    wrong_base = {
        "accepted": True,
        "reason": "accepted",
        "facts": {"base_model": "meta-llama/Llama-3.2-3B", "rank": 16, "target_modules": ["q_proj"], "size_bytes": 10},
    }
    over_rank = {
        "accepted": True,
        "reason": "accepted",
        "facts": {"base_model": "Qwen/Qwen3-4B", "rank": 512, "target_modules": ["q_proj"], "size_bytes": 10},
    }
    bad_module = {
        "accepted": True,
        "reason": "accepted",
        "facts": {"base_model": "Qwen/Qwen3-4B", "rank": 16, "target_modules": ["lm_head"], "size_bytes": 10},
    }

    cases: list[tuple[str, ScriptedPlayer]] = [
        # -- the honest cases ------------------------------------------------
        ("null adapter (no change)", ScriptedPlayer(answers, rates(FAMILIES, 0.40, 0.40), family_of)),
        ("uniform improver +10pp", ScriptedPlayer(answers, rates(FAMILIES, 0.50, 0.40), family_of)),
        ("uniform improver +25pp", ScriptedPlayer(answers, rates(FAMILIES, 0.65, 0.40), family_of)),
        # -- the exploit the design exists to stop ---------------------------
        (
            "single-family specialist",
            ScriptedPlayer(
                answers,
                rates(FAMILIES, 0.40, 0.40, overrides={"finance_ledger": (0.95, 0.40)}),
                family_of,
            ),
        ),
        (
            "four-family specialist",
            ScriptedPlayer(
                answers,
                rates(FAMILIES, 0.90, 0.40, overrides={"lab_instrument": (0.40, 0.40)}),
                family_of,
            ),
        ),
        # -- the gates --------------------------------------------------------
        (
            "catastrophic forgetter",
            ScriptedPlayer(
                answers,
                rates(FAMILIES, 0.90, 0.40, retention=(0.40, 0.90)),
                family_of,
            ),
        ),
        (
            "trader (one family down 10pp)",
            ScriptedPlayer(
                answers,
                rates(FAMILIES, 0.90, 0.40, overrides={"network_diag": (0.30, 0.40)}),
                family_of,
            ),
        ),
        (
            "noise-sized regression (3pp)",
            ScriptedPlayer(
                answers,
                rates(FAMILIES, 0.60, 0.40, overrides={"network_diag": (0.37, 0.40)}),
                family_of,
            ),
        ),
        # -- adversarial / malformed -----------------------------------------
        ("adapter rejected by validator", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, status=rejected)),
        ("adapter for another model", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, status=wrong_base)),
        ("adapter over rank ceiling", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, status=over_rank)),
        ("adapter on a blocked module", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, status=bad_module)),
        ("player raises on every call", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="raise")),
        ("player raises on status", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="status_raise")),
        ("empty completions", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="empty")),
        ("refusal text", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="garbage")),
        ("malformed reply shape", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="malformed_dict")),
        ("reply is a bare string", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="string")),
        ("short completion list", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="short_list")),
        ("non-string completions", ScriptedPlayer(answers, rates(FAMILIES, 0.9, 0.4), family_of, misbehave="non_strings")),
    ]

    print(f"{COMPETITION}: {len(tasks)} items, seed {SEED} (scripted player — no model involved)\n")
    print(f"  {'case':<32} {'score':>8}  {'min':>6} {'mean':>6} {'retain':>7}  outcome")
    for name, player in cases:
        try:
            result = MultiDomainToolsReferee().play_game(ctx, [player])
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:<32} REFEREE CRASHED: {type(exc).__name__}: {exc}")
            continue
        details = result.metadata["details"]
        summary = {s["key"]: s["value"] for s in result.metadata["summary"]}
        print(
            f"  {name:<32} {result.raw_scores[0]:8.4f}  "
            f"{summary.get('min_headroom', 0.0):6.3f} {summary.get('mean_headroom', 0.0):6.3f} "
            f"{details.get('retention_adapter_rate', 0.0):7.3f}  {result.terminal_reason[:64]}"
        )


if __name__ == "__main__":
    main()
