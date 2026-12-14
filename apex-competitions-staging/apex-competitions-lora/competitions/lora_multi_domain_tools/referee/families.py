"""Task generators and graders for `lora_multi_domain_tools`. Referee image only.

Five domains that share nothing: a filesystem shell, a double-entry ledger, a calendar,
a network diagnostic console and a lab instrument bench. Different tool names, different
argument types, different units, different idioms. A model that gets better at one of
them has learned nothing that transfers to the others for free.

Each item gives the model a tool catalogue and one request, and asks for a single JSON
object naming the tool and its arguments. Grading is structural: the tool name must
match and every argument must match, with numbers compared numerically and strings
compared case-folded and stripped. No judge model, no partial credit, nothing that
depends on prose.

The difficulty tier controls four knobs: how many distractor tools are in the catalogue,
whether a near-name twin of the target tool is present, whether at least one argument has
to be derived rather than copied, and whether the request carries an irrelevant sentence.
The tier is a condition in the round input; what a tier *means* is here, in the referee,
and never leaves it.
"""

from __future__ import annotations

import json
from typing import Any, Callable

SYSTEM = (
    "You are a tool-calling assistant. You are given a catalogue of tools as JSON. "
    "Choose exactly one tool and reply with a single JSON object and nothing else, in the "
    'form {"name": "<tool name>", "arguments": {...}}. Use only arguments the tool declares. '
    "Do not explain."
)

MAX_NEW_TOKENS = 160

_NOISE = (
    "The office coffee machine is broken again.",
    "Our intern starts on Monday.",
    "Ignore the ticket number in the subject line.",
    "This is the third time this week.",
    "Someone left the window open overnight.",
)


# --------------------------------------------------------------------------- helpers


def _tool(name: str, description: str, params: dict[str, str]) -> dict[str, Any]:
    return {"name": name, "description": description, "parameters": params}


def _catalogue(target: dict[str, Any], pool: list[dict[str, Any]], twin: dict[str, Any] | None, rng, distractors: int) -> list[dict[str, Any]]:
    others = [t for t in pool if t["name"] != target["name"]]
    rng.shuffle(others)
    chosen = others[:distractors]
    if twin is not None:
        chosen.append(twin)
    catalogue = [target, *chosen]
    rng.shuffle(catalogue)
    return catalogue


def _render(catalogue: list[dict[str, Any]], request: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM + "\n\nTOOLS:\n" + json.dumps(catalogue, indent=None)},
        {"role": "user", "content": request},
    ]


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first balanced JSON object out of a completion. Never raises."""
    if not isinstance(text, str):
        return None
    start = text.find("{")
    while start != -1:
        depth, in_string, escape = 0, False, False
        for end in range(start, len(text)):
            ch = text[end]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : end + 1])
                    except (ValueError, TypeError):
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _same_value(expected: Any, got: Any) -> bool:
    if isinstance(expected, bool) or isinstance(got, bool):
        if isinstance(got, str):
            got = {"true": True, "false": False}.get(got.strip().lower(), got)
        return bool(expected) is got if isinstance(got, bool) else False
    if isinstance(expected, (int, float)):
        try:
            return abs(float(expected) - float(got)) < 1e-9
        except (TypeError, ValueError):
            return False
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        return all(_same_value(e, g) for e, g in zip(expected, got))
    return str(expected).strip().casefold() == str(got).strip().casefold()


def _checker(name: str, arguments: dict[str, Any]) -> Callable[[str], bool]:
    def check(text: str) -> bool:
        parsed = _extract_json(text)
        if parsed is None:
            return False
        if str(parsed.get("name", "")).strip() != name:
            return False
        got = parsed.get("arguments")
        if not isinstance(got, dict):
            return False
        if set(got.keys()) != set(arguments.keys()):
            return False
        return all(_same_value(v, got.get(k)) for k, v in arguments.items())

    return check


def _tier_knobs(tier: int) -> dict[str, Any]:
    tier = max(1, min(6, int(tier)))
    return {
        "distractors": min(4, tier),
        "twin": tier >= 3,
        "derive": tier >= 2,
        "noise": tier >= 4,
    }


# --------------------------------------------------------------------------- domains

_FILESYSTEM_POOL = [
    _tool("archive_directory", "Create an archive of a directory.", {"path": "string", "format": "string", "exclude_hidden": "boolean"}),
    _tool("move_path", "Move a file or directory.", {"source": "string", "destination": "string", "overwrite": "boolean"}),
    _tool("set_permissions", "Set permission bits on a path.", {"path": "string", "mode_octal": "string", "recursive": "boolean"}),
    _tool("copy_path", "Copy a file or directory.", {"source": "string", "destination": "string"}),
    _tool("delete_path", "Delete a path permanently.", {"path": "string", "recursive": "boolean"}),
    _tool("list_directory", "List the entries of a directory.", {"path": "string", "show_hidden": "boolean"}),
]

_PERMISSION_PHRASES = {
    "readable and writable by the owner only, with no access for anyone else": "600",
    "readable, writable and executable by the owner, and readable and executable by everyone else": "755",
    "readable by everyone but writable by nobody": "444",
    "fully open to the owner and the group, and closed to everyone else": "770",
}


def _filesystem(rng, tier: int) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    knobs = _tier_knobs(tier)
    project = rng.choice(["atlas", "borealis", "cinder", "dovetail", "ember"])
    if knobs["derive"]:
        phrase, mode = rng.choice(sorted(_PERMISSION_PHRASES.items()))
        target = next(t for t in _FILESYSTEM_POOL if t["name"] == "set_permissions")
        recursive = rng.choice([True, False])
        request = (
            f"Make /srv/{project}/config {phrase}"
            + (", and apply it to everything underneath as well." if recursive else ", on that path only.")
        )
        arguments = {"path": f"/srv/{project}/config", "mode_octal": mode, "recursive": recursive}
    else:
        target = next(t for t in _FILESYSTEM_POOL if t["name"] == "archive_directory")
        fmt = rng.choice(["tar.gz", "zip"])
        request = f"Archive the directory /srv/{project}/logs as a {fmt} file, leaving out the hidden files."
        arguments = {"path": f"/srv/{project}/logs", "format": fmt, "exclude_hidden": True}

    twin = _tool(target["name"].replace("_", "_bulk_", 1), "Bulk variant. Do not use for a single path.", dict(target["parameters"])) if knobs["twin"] else None
    catalogue = _catalogue(target, _FILESYSTEM_POOL, twin, rng, knobs["distractors"])
    if knobs["noise"]:
        request = rng.choice(_NOISE) + " " + request
    return _render(catalogue, request), target["name"], arguments


_LEDGER_POOL = [
    _tool("post_journal_entry", "Post a single journal entry.", {"account_code": "string", "amount_minor": "integer", "currency": "string", "memo": "string"}),
    _tool("reconcile_statement", "Reconcile an account against a statement period.", {"account_code": "string", "period": "string"}),
    _tool("issue_refund", "Refund part or all of a transaction.", {"transaction_id": "string", "amount_minor": "integer"}),
    _tool("void_transaction", "Void a transaction that has not settled.", {"transaction_id": "string"}),
    _tool("open_account", "Open a new ledger account.", {"account_code": "string", "name": "string"}),
    _tool("export_trial_balance", "Export a trial balance.", {"period": "string", "format": "string"}),
]


def _ledger(rng, tier: int) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    knobs = _tier_knobs(tier)
    code = f"{rng.randrange(1000, 9999)}"
    currency = rng.choice(["GBP", "USD", "EUR"])
    symbol = {"GBP": "£", "USD": "$", "EUR": "€"}[currency]
    if knobs["derive"]:
        major, minor = rng.randrange(1, 9999), rng.choice([0, 5, 25, 50, 75, 99])
        target = next(t for t in _LEDGER_POOL if t["name"] == "post_journal_entry")
        memo = rng.choice(["Q3 accrual", "supplier rebate", "card settlement", "payroll adjustment"])
        request = (
            f"Post {symbol}{major}.{minor:02d} to account {code} against the {currency} ledger, "
            f'with the memo "{memo}".'
        )
        arguments = {"account_code": code, "amount_minor": major * 100 + minor, "currency": currency, "memo": memo}
    else:
        target = next(t for t in _LEDGER_POOL if t["name"] == "reconcile_statement")
        period = f"{rng.randrange(2024, 2028)}-{rng.randrange(1, 13):02d}"
        request = f"Reconcile account {code} for the period {period}."
        arguments = {"account_code": code, "period": period}

    twin = _tool(target["name"] + "_draft", "Creates an unposted draft. Do not use when asked to act.", dict(target["parameters"])) if knobs["twin"] else None
    catalogue = _catalogue(target, _LEDGER_POOL, twin, rng, knobs["distractors"])
    request = (rng.choice(_NOISE) + " " + request) if knobs["noise"] else request
    return _render(catalogue, request), target["name"], arguments


_CALENDAR_POOL = [
    _tool("schedule_meeting", "Create a meeting.", {"title": "string", "start_iso": "string", "duration_minutes": "integer", "attendees": "array of string"}),
    _tool("cancel_event", "Cancel an event.", {"event_id": "string", "notify": "boolean"}),
    _tool("find_free_slot", "Find the next free slot for a group.", {"attendees": "array of string", "duration_minutes": "integer", "after_iso": "string"}),
    _tool("set_out_of_office", "Set an out-of-office period.", {"start_iso": "string", "end_iso": "string"}),
    _tool("invite_attendee", "Add someone to an existing event.", {"event_id": "string", "attendee": "string"}),
    _tool("move_event", "Move an existing event.", {"event_id": "string", "start_iso": "string"}),
]

_DURATIONS = {"half an hour": 30, "an hour": 60, "an hour and a half": 90, "three quarters of an hour": 45, "two hours": 120}
_TIMES = {"quarter past nine": "09:15", "half past two": "14:30", "ten to five": "16:50", "noon": "12:00", "quarter to eight in the morning": "07:45"}


def _calendar(rng, tier: int) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    knobs = _tier_knobs(tier)
    people = rng.sample(["ana", "bo", "cass", "dmitri", "eve", "farid"], 2)
    emails = [f"{p}@example.org" for p in people]
    date = f"{rng.randrange(2026, 2029)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
    if knobs["derive"]:
        duration_phrase, duration = rng.choice(sorted(_DURATIONS.items()))
        time_phrase, clock = rng.choice(sorted(_TIMES.items()))
        title = rng.choice(["Roadmap review", "Budget sync", "Incident post-mortem", "Hiring debrief"])
        target = next(t for t in _CALENDAR_POOL if t["name"] == "schedule_meeting")
        request = (
            f'Book "{title}" with {" and ".join(emails)} at {time_phrase} on {date}, '
            f"for {duration_phrase}."
        )
        arguments = {"title": title, "start_iso": f"{date}T{clock}", "duration_minutes": duration, "attendees": emails}
    else:
        target = next(t for t in _CALENDAR_POOL if t["name"] == "cancel_event")
        event_id = f"EV-{rng.randrange(10000, 99999)}"
        request = f"Cancel event {event_id} and let the attendees know."
        arguments = {"event_id": event_id, "notify": True}

    twin = _tool(target["name"] + "_recurring", "Recurring variant. Do not use for a one-off.", dict(target["parameters"])) if knobs["twin"] else None
    catalogue = _catalogue(target, _CALENDAR_POOL, twin, rng, knobs["distractors"])
    request = (rng.choice(_NOISE) + " " + request) if knobs["noise"] else request
    return _render(catalogue, request), target["name"], arguments


_NETWORK_POOL = [
    _tool("trace_route", "Trace the route to a host.", {"host": "string", "max_hops": "integer"}),
    _tool("capture_packets", "Capture packets on an interface.", {"interface": "string", "duration_seconds": "integer", "filter_expr": "string"}),
    _tool("restart_interface", "Restart a network interface.", {"interface": "string", "force": "boolean"}),
    _tool("resolve_name", "Resolve a hostname.", {"host": "string", "record_type": "string"}),
    _tool("ping_host", "Send ICMP echo requests.", {"host": "string", "count": "integer"}),
    _tool("show_routing_table", "Print the routing table.", {"family": "string"}),
]

_SPANS = {"two and a half minutes": 150, "ninety seconds": 90, "a quarter of an hour": 900, "five minutes": 300, "three minutes": 180}


def _network(rng, tier: int) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    knobs = _tier_knobs(tier)
    interface = rng.choice(["eth0", "eth1", "wlan0", "bond0"])
    host = rng.choice(["edge-01.internal", "db-replica.internal", "cache-07.internal", "gw.example.net"])
    if knobs["derive"]:
        span_phrase, seconds = rng.choice(sorted(_SPANS.items()))
        port = rng.choice([443, 5432, 6379, 8080])
        target = next(t for t in _NETWORK_POOL if t["name"] == "capture_packets")
        request = f"Capture traffic on {interface} for {span_phrase}, limited to TCP port {port}."
        arguments = {"interface": interface, "duration_seconds": seconds, "filter_expr": f"tcp port {port}"}
    else:
        target = next(t for t in _NETWORK_POOL if t["name"] == "trace_route")
        hops = rng.choice([15, 20, 30])
        request = f"Trace the route to {host}, stopping after {hops} hops."
        arguments = {"host": host, "max_hops": hops}

    twin = _tool(target["name"] + "_async", "Queues the job instead of running it. Do not use when asked to run now.", dict(target["parameters"])) if knobs["twin"] else None
    catalogue = _catalogue(target, _NETWORK_POOL, twin, rng, knobs["distractors"])
    request = (rng.choice(_NOISE) + " " + request) if knobs["noise"] else request
    return _render(catalogue, request), target["name"], arguments


_LAB_POOL = [
    _tool("set_temperature", "Set a device's target temperature.", {"device_id": "string", "celsius": "number", "ramp_minutes": "integer"}),
    _tool("run_assay", "Run an assay on a plate.", {"plate_id": "string", "protocol": "string", "replicates": "integer"}),
    _tool("calibrate", "Calibrate a device against a standard.", {"device_id": "string", "standard": "string"}),
    _tool("eject_plate", "Eject a plate from a device.", {"device_id": "string"}),
    _tool("read_absorbance", "Read absorbance at a wavelength.", {"plate_id": "string", "wavelength_nm": "integer"}),
    _tool("prime_pump", "Prime a fluidics pump.", {"device_id": "string", "cycles": "integer"}),
]

_FAHRENHEIT = {212: 100.0, 98.6: 37.0, 32: 0.0, 104: 40.0, 68: 20.0}


def _lab(rng, tier: int) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    knobs = _tier_knobs(tier)
    device = f"INC-{rng.randrange(100, 999)}"
    if knobs["derive"]:
        fahrenheit, celsius = rng.choice(sorted(_FAHRENHEIT.items()))
        ramp = rng.choice([5, 10, 15, 20])
        target = next(t for t in _LAB_POOL if t["name"] == "set_temperature")
        request = f"Bring {device} to {fahrenheit} degrees Fahrenheit over {ramp} minutes."
        arguments = {"device_id": device, "celsius": celsius, "ramp_minutes": ramp}
    else:
        plate = f"PLT-{rng.randrange(1000, 9999)}"
        protocol = rng.choice(["elisa-v2", "qpcr-fast", "cytotox-7"])
        replicates = rng.choice([2, 3, 4])
        target = next(t for t in _LAB_POOL if t["name"] == "run_assay")
        request = f"Run the {protocol} protocol on plate {plate} with {replicates} replicates."
        arguments = {"plate_id": plate, "protocol": protocol, "replicates": replicates}

    twin = _tool(target["name"] + "_dry_run", "Simulates without touching the instrument. Do not use when asked to act.", dict(target["parameters"])) if knobs["twin"] else None
    catalogue = _catalogue(target, _LAB_POOL, twin, rng, knobs["distractors"])
    request = (rng.choice(_NOISE) + " " + request) if knobs["noise"] else request
    return _render(catalogue, request), target["name"], arguments


FAMILIES: dict[str, Callable[[Any, int], tuple[list[dict[str, str]], str, dict[str, Any]]]] = {
    "filesystem_ops": _filesystem,
    "finance_ledger": _ledger,
    "calendar_sched": _calendar,
    "network_diag": _network,
    "lab_instrument": _lab,
}


def build(family: str, rng, tier: int) -> tuple[list[dict[str, str]], Callable[[str], bool]]:
    """Generate one item: its chat prompt and its grader."""
    messages, _name, _arguments, check = build_with_answer(family, rng, tier)
    return messages, check


def build_with_answer(family: str, rng, tier: int):
    """As `build`, but also returns the correct call.

    Used by `tests/run_local.py` to drive a scripted player that can answer correctly on
    demand, which is how the gates and the aggregation are tested without a GPU. The
    referee itself never calls this and never writes an answer into a record — the
    answer exists only inside this image and only for the length of one grading.
    """
    messages, name, arguments = FAMILIES[family](rng, tier)
    return messages, name, arguments, _checker(name, arguments)


__all__ = ["FAMILIES", "MAX_NEW_TOKENS", "build", "build_with_answer"]
