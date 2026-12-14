"""chart_derendering gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the chart generator, the ground-truth data
table behind every rendered image, the reference extractor and the scoring rule. Drives the
player over the per-job network and writes /data/result.json plus one record per task.

The task: a chart image goes in, the data table that produced it comes out. The generator is
the verifier — every pixel the player sees was drawn from a table this process still holds,
so correctness is a comparison against that table and not a judgement about it.

Scoring is assignment-based: the predicted series are matched to the true series by optimal
assignment on a per-pair match score, so neither the order the series are returned in nor the
exact transcription of a label decides the outcome.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.optimize import linear_sum_assignment

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "chart_derendering/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 20000

#: A value is fully correct inside TOL_FRACTION/2 of the axis range and worth nothing past
#: TOL_FRACTION of it. Relative to the rendered axis span, so a chart in millions and a chart
#: in fractions are judged on the same footing.
TOL_FRACTION = 0.03

#: How a single matched (true series, predicted series) pair splits its credit.
#:
#: The four terms are a deliberate gradient rather than a single pass/fail. Counting the
#: points is worth a little, naming the series is worth more, getting the shape of the series
#: right — the same numbers up to an affine rescaling — is worth more again, and getting the
#: numbers themselves right in the units the chart is actually drawn in is worth most. A
#: partial result therefore lands partway up the scale instead of at zero, and a submission
#: that returns something constant lands at the bottom because a flat series has no shape to
#: agree with.
W_POINTS = 0.04
W_LABEL = 0.18
W_SHAPE = 0.23
W_VALUES = 0.55

#: Hard bounds on a response, so a pathological reply cannot make scoring expensive.
MAX_SERIES = 32
MAX_POINTS = 256

_RENDER_W, _RENDER_H = 640, 480

_PALETTES = [
    ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"],
    ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"],
    ["#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600"],
    ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
    ["#000000", "#555555", "#888888", "#bbbbbb", "#dddddd"],
]
_FONTS = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"]
_SERIES_WORDS = [
    "north", "south", "east", "west", "alpha", "beta", "gamma", "delta", "retail",
    "wholesale", "online", "stores", "urban", "rural", "export", "import", "cohort a",
    "cohort b", "baseline", "treatment", "forecast", "actual", "revenue", "cost",
]
_CATEGORY_WORDS = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "q1", "q2", "q3", "q4", "site a", "site b", "site c", "site d", "site e", "site f",
]


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep one part of the draw stable when another changes.
    """
    payload = f"apex-chartder-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _pick(rng: np.random.Generator, items: list, k: int) -> list:
    idx = rng.permutation(len(items))[:k]
    return [items[int(i)] for i in idx]


def _make_values(rng: np.random.Generator, n_series: int, n_points: int, magnitude: int, log_y: bool) -> np.ndarray:
    """Draw a plausible data block: level + trend + seasonality + noise, per series."""
    scale = float(10.0**magnitude)
    out = np.zeros((n_series, n_points), dtype=np.float64)
    for s in range(n_series):
        level = rng.uniform(0.3, 1.0)
        trend = rng.uniform(-0.5, 0.8) / max(1, n_points - 1)
        season_amp = rng.uniform(0.0, 0.25)
        phase = rng.uniform(0, 2 * np.pi)
        t = np.arange(n_points, dtype=np.float64)
        curve = level + trend * t + season_amp * np.sin(2 * np.pi * t / max(2.0, n_points / 1.7) + phase)
        curve = curve + rng.normal(0.0, 0.05, size=n_points)
        out[s] = curve
    if log_y:
        # Keep strictly positive and spread over roughly two decades so a log axis is honest.
        out = np.abs(out) + 0.05
        out = out ** rng.uniform(2.0, 3.5)
    else:
        out = out - out.min() + rng.uniform(0.02, 0.4)
    return out * scale


def _round_values(rng: np.random.Generator, values: np.ndarray) -> np.ndarray:
    """Round to a readable number of significant figures, as a real chart's data would be."""
    sig = int(rng.integers(2, 5))
    with np.errstate(divide="ignore"):
        mag = np.floor(np.log10(np.abs(values) + 1e-300))
    factor = 10.0 ** (mag - (sig - 1))
    return np.round(values / factor) * factor


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one chart and the table behind it, from the round seed and the task conditions."""
    chart_type = str(conditions["chart_type"])
    n_series = int(conditions["n_series"])
    n_points = int(conditions["n_points"])
    style = float(conditions["style_complexity"])
    log_y = bool(conditions["log_y"])
    magnitude = int(conditions["magnitude"])

    drng = _task_rng(seed, index, "data")
    values = _round_values(drng, _make_values(drng, n_series, n_points, magnitude, log_y))

    lrng = _task_rng(seed, index, "labels")
    series_labels = _pick(lrng, _SERIES_WORDS, n_series)
    if chart_type in ("bar", "grouped_bar", "stacked_bar"):
        pool = _CATEGORY_WORDS if n_points <= len(_CATEGORY_WORDS) else _CATEGORY_WORDS * 2
        x_labels = _pick(lrng, pool, n_points)
        x_values = np.arange(n_points, dtype=np.float64)
    else:
        start = float(lrng.integers(0, 40))
        step = float(lrng.integers(1, 6))
        x_values = start + step * np.arange(n_points, dtype=np.float64)
        x_labels = [f"{v:g}" for v in x_values]

    png, y_limits = _render(
        _task_rng(seed, index, "style"), chart_type, series_labels, x_labels, x_values, values, style, log_y
    )

    return {
        "chart_type": chart_type,
        "series_labels": series_labels,
        "values": values,
        "x_labels": x_labels,
        "log_y": log_y,
        "y_limits": y_limits,
        "png": png,
        "n_series": n_series,
        "n_points": n_points,
    }


def _render(
    rng: np.random.Generator,
    chart_type: str,
    series_labels: list[str],
    x_labels: list[str],
    x_values: np.ndarray,
    values: np.ndarray,
    style: float,
    log_y: bool,
) -> tuple[bytes, tuple[float, float]]:
    """Draw the chart to a PNG. Style is varied so no fixed layout prior survives a round."""
    n_series, n_points = values.shape
    palette = _PALETTES[int(rng.integers(0, len(_PALETTES)))]
    font = _FONTS[int(rng.integers(0, len(_FONTS)))]
    base_fs = 8.0 + 5.0 * style * float(rng.uniform(0.4, 1.0))

    fig, ax = plt.subplots(figsize=(_RENDER_W / 100.0, _RENDER_H / 100.0), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f4f4" if rng.random() < 0.3 * style + 0.1 else "white")

    colors = [palette[i % len(palette)] for i in range(n_series)]

    if chart_type == "bar":
        ax.bar(x_values, values[0], color=colors[0], edgecolor="black" if rng.random() < style else "none")
    elif chart_type == "grouped_bar":
        width = 0.8 / n_series
        for s in range(n_series):
            ax.bar(x_values + (s - (n_series - 1) / 2) * width, values[s], width=width,
                   color=colors[s], label=series_labels[s])
    elif chart_type == "stacked_bar":
        # Stacked bars are drawn from cumulative sums; the ground truth stays the per-series
        # values, which is the harder and more useful thing to recover.
        bottom = np.zeros(n_points)
        for s in range(n_series):
            ax.bar(x_values, values[s], bottom=bottom, color=colors[s], label=series_labels[s])
            bottom = bottom + values[s]
    elif chart_type == "line":
        markers = ["o", "s", "^", "D", "v", ""]
        for s in range(n_series):
            ax.plot(x_values, values[s], color=colors[s], label=series_labels[s],
                    marker=markers[int(rng.integers(0, len(markers)))] if style > 0.3 else "",
                    linewidth=1.0 + 1.5 * rng.random(),
                    linestyle=["-", "--", "-."][int(rng.integers(0, 3))] if style > 0.6 else "-")
    else:  # scatter
        markers = ["o", "s", "^", "D", "v", "P"]
        for s in range(n_series):
            ax.scatter(x_values, values[s], color=colors[s], label=series_labels[s],
                       marker=markers[int(rng.integers(0, len(markers)))],
                       s=18 + 40 * rng.random())

    if log_y:
        ax.set_yscale("log")

    if chart_type in ("bar", "grouped_bar", "stacked_bar"):
        ax.set_xticks(x_values)
        ax.set_xticklabels(x_labels, rotation=[0, 30, 45, 90][int(rng.integers(0, 4))] if style > 0.4 else 0)

    if rng.random() < 0.5 + 0.4 * style:
        ax.grid(True, axis=["y", "both"][int(rng.integers(0, 2))], alpha=0.2 + 0.5 * rng.random(),
                linestyle=["-", "--", ":"][int(rng.integers(0, 3))])

    if style > 0.5 and rng.random() < 0.6:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}" if abs(v) >= 1 else f"{v:g}"))

    if rng.random() < 0.35 + 0.4 * style:
        ax.set_ylabel(["value", "amount", "count", "index", "units"][int(rng.integers(0, 5))], fontsize=base_fs)
    if rng.random() < 0.3 * style:
        ax.set_title(["summary", "overview", "monthly report", "results"][int(rng.integers(0, 4))], fontsize=base_fs + 2)

    if n_series > 1 and rng.random() < 0.9:
        if rng.random() < 0.3 * style:
            ax.legend(fontsize=base_fs - 1, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=rng.random() < 0.5)
        else:
            ax.legend(fontsize=base_fs - 1, loc=["best", "upper left", "lower right", "upper right"][int(rng.integers(0, 4))],
                      frameon=rng.random() < 0.7, ncol=1 + int(rng.random() < 0.3 * style))

    for item in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        item.set_fontsize(base_fs)
        item.set_fontname(font)

    if style > 0.7:
        for side in ("top", "right"):
            ax.spines[side].set_visible(rng.random() > 0.5)

    y_limits = tuple(float(v) for v in ax.get_ylim())
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue(), y_limits  # type: ignore[return-value]


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the rendered image and nothing else about the round."""
    return {
        "image_png_b64": base64.b64encode(instance["png"]).decode("ascii"),
        "image_format": "png",
    }


def normalise_table(response: Any) -> list[tuple[str, np.ndarray]] | str:
    """Turn a player response into [(label, values)], or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    if response is None:
        return "no response returned"
    if isinstance(response, dict):
        series = response.get("series")
    elif isinstance(response, list):
        series = response
    else:
        return f"response must be an object or a list, got {type(response).__name__}"

    if not isinstance(series, list):
        return "response.series must be a list"
    if len(series) > MAX_SERIES:
        return f"too many series: {len(series)} > {MAX_SERIES}"

    out: list[tuple[str, np.ndarray]] = []
    for entry in series:
        if not isinstance(entry, dict):
            return f"each series must be an object, got {type(entry).__name__}"
        label = entry.get("label", "")
        if isinstance(label, (bytes, bytearray)):
            return "series label must be a string"
        if not isinstance(label, str):
            label = str(label) if isinstance(label, (int, float)) and not isinstance(label, bool) else ""
        if len(label) > 128:
            label = label[:128]

        raw = entry.get("values")
        if raw is None:
            return "series is missing 'values'"
        if isinstance(raw, (str, bytes, int, float, bool)):
            return f"series values must be a sequence, got {type(raw).__name__}"
        try:
            array = np.asarray(raw)
        except Exception:
            return "series values could not be read as an array"
        # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
        # passes that test, then raises on the arithmetic below.
        if array.dtype.kind not in "biuf":
            return f"series values must be numeric, got dtype {array.dtype}"
        if array.ndim != 1:
            return f"series values must be 1-D, got shape {array.shape}"
        if array.size > MAX_POINTS:
            return f"series has too many points: {array.size} > {MAX_POINTS}"
        # Range-check before the cast: a float beyond the float64 range, or a uint64 near its
        # maximum, otherwise becomes a silently wrong finite number.
        values = array.astype(np.float64, casting="unsafe")
        if values.size and not np.all(np.isfinite(values)):
            return "series values contain NaN or infinity"
        if values.size and np.max(np.abs(values)) > 1e30:
            return "series values outside the representable range"
        out.append((label, values))
    return out


def _label_similarity(a: str, b: str) -> float:
    """Transcription-tolerant label agreement in [0, 1].

    Case, punctuation and spacing are not what the competition is about, so they are
    normalised away before comparing; what remains is whether the same word was read.
    """
    def norm(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    na, nb = norm(a), norm(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return float(difflib.SequenceMatcher(None, na, nb).ratio())


def _value_accuracy(true_values: np.ndarray, pred_values: np.ndarray, tol: float, log_y: bool) -> float:
    """Per-point numeric agreement in [0, 1], under a tolerance set by the axis span.

    Length disagreement is charged once, as a ratio, rather than by truncating silently:
    reporting four points for a six-point series is a partial answer, not a correct one.
    """
    n_t, n_p = true_values.size, pred_values.size
    if n_t == 0 or n_p == 0:
        return 0.0
    k = min(n_t, n_p)
    length_factor = k / max(n_t, n_p)
    t, p = true_values[:k], pred_values[:k]
    if log_y:
        # A log axis is read in decades; comparing raw magnitudes there would make the top
        # of the chart the only part that counted.
        t = np.log10(np.maximum(np.abs(t), 1e-12))
        p = np.log10(np.maximum(np.abs(p), 1e-12))
    err = np.abs(p - t)
    # Full credit inside half the tolerance, linear to zero at the tolerance.
    acc = np.clip(1.0 - np.maximum(0.0, err - 0.5 * tol) / (0.5 * tol), 0.0, 1.0)
    return float(length_factor * acc.mean())


def _shape_accuracy(true_values: np.ndarray, pred_values: np.ndarray, log_y: bool) -> float:
    """Scale-invariant agreement in [0, 1]: the same series up to an affine rescaling.

    This is the part of a series that survives not knowing what the axis says. It is worth
    real but minor credit, so recovering the picture of a series and recovering its numbers
    are separated by a wide margin rather than by a cliff. A series with no variance has no
    shape, so a constant answer earns nothing here however long it is.
    """
    n_t, n_p = true_values.size, pred_values.size
    k = min(n_t, n_p)
    if k < 3:
        return 0.0
    t = true_values[:k].astype(np.float64)
    p = pred_values[:k].astype(np.float64)
    if log_y:
        t = np.log10(np.maximum(np.abs(t), 1e-12))
        p = np.log10(np.maximum(np.abs(p), 1e-12))
    st, sp = float(t.std()), float(p.std())
    if st < 1e-12 or sp < 1e-12:
        return 0.0
    corr = float(np.clip(np.corrcoef(t, p)[0, 1], -1.0, 1.0))
    if not np.isfinite(corr) or corr <= 0.0:
        return 0.0
    length_factor = k / max(n_t, n_p)
    # Squared so a middling correlation is not nearly as good as a real one.
    return length_factor * corr * corr


def _assignment(cost_like: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximising assignment between true rows and predicted columns."""
    rows, cols = linear_sum_assignment(-cost_like)
    return rows, cols


def quality(instance: dict[str, Any], table: list[tuple[str, np.ndarray]]) -> dict[str, float]:
    """Score one extracted table against the chart's ground truth. Returns [0, 1] parts.

    Series are matched by optimal assignment on the pairwise match score, so the order the
    submission happens to list its series in never decides the outcome. The denominator is
    max(true series, predicted series), so inventing series costs exactly as much as missing
    them.
    """
    true_values = instance["values"]
    true_labels = instance["series_labels"]
    m = len(true_labels)
    k = len(table)
    if k == 0:
        return {"quality": 0.0, "structure": 0.0, "content": 0.0, "matched": 0.0}

    lo, hi = instance["y_limits"]
    if instance["log_y"]:
        span = abs(np.log10(max(hi, 1e-12)) - np.log10(max(lo, 1e-12)))
    else:
        span = abs(hi - lo)
    tol = max(TOL_FRACTION * span, 1e-12)

    points = np.zeros((m, k))
    labels = np.zeros((m, k))
    shapes = np.zeros((m, k))
    values = np.zeros((m, k))
    for i in range(m):
        for j in range(k):
            n_t, n_p = true_values[i].size, table[j][1].size
            points[i, j] = min(n_t, n_p) / max(n_t, n_p) if max(n_t, n_p) else 0.0
            labels[i, j] = _label_similarity(true_labels[i], table[j][0])
            shapes[i, j] = _shape_accuracy(true_values[i], table[j][1], instance["log_y"])
            values[i, j] = _value_accuracy(true_values[i], table[j][1], tol, instance["log_y"])

    pair = W_POINTS * points + W_LABEL * labels + W_SHAPE * shapes + W_VALUES * values
    rows, cols = _assignment(pair)

    denom = float(max(m, k))
    total = float(pair[rows, cols].sum()) / denom
    return {
        "quality": total,
        # Diagnostics only, never ranked on: how much of the answer was the table's outline
        # and how much was its contents.
        "structure": float(points[rows, cols].sum()) / denom,
        "content": float(values[rows, cols].sum()) / denom,
        "matched": float(len(rows)),
    }


def reference_table(seed: int, index: int, instance: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    """The yardstick every task is scored against: a deliberately imperfect extraction.

    It is built by degrading the ground truth rather than by reading the image, because no
    short, dependency-free extractor is a fair bar for this task in either direction — a
    weak one would put the ceiling within reach of a lookup table, and a strong one would be
    the competition. Degrading a known table gives a denominator that is stable round to
    round, reproducible from the seed, and tied to the same axis span the submission is
    judged on. It is a normaliser, not a target: see HANDOFF.md §4.
    """
    rng = _task_rng(seed, index, "reference")
    lo, hi = instance["y_limits"]
    if instance["log_y"]:
        span = abs(np.log10(max(hi, 1e-12)) - np.log10(max(lo, 1e-12)))
    else:
        span = abs(hi - lo)

    out: list[tuple[str, np.ndarray]] = []
    n = len(instance["series_labels"])
    drop = n >= 4 and rng.random() < 0.3
    for i, label in enumerate(instance["series_labels"]):
        if drop and i == n - 1:
            continue
        noisy_label = label
        if rng.random() < 0.45 and len(label) > 3:
            cut = int(rng.integers(0, len(label)))
            noisy_label = label[:cut] + label[cut + 1:]
        values = instance["values"][i].astype(np.float64)
        jitter = rng.normal(0.0, 0.022 * span, size=values.size)
        if instance["log_y"]:
            values = 10.0 ** (np.log10(np.maximum(np.abs(values), 1e-12)) + jitter)
        else:
            values = values + jitter
        if rng.random() < 0.2 and values.size > 3:
            values = values[: values.size - 1]
        out.append((noisy_label, values))
    return out


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class ChartDerenderingReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        scored = 0

        for index, task in enumerate(tasks):
            conditions = {
                k: task[k] for k in ("chart_type", "n_series", "n_points", "style_complexity", "log_y", "magnitude")
            }
            instance = build_instance(ctx.seed, index, conditions)
            ref_parts = quality(instance, reference_table(ctx.seed, index, instance))
            ref_quality = ref_parts["quality"]

            try:
                response = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                response, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection,
                # a decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                response, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_table(response) if not fault else fault
            if isinstance(outcome, str):
                reason, parts, ratio = (fault or outcome), {"quality": 0.0, "structure": 0.0, "content": 0.0}, 0.0
            else:
                try:
                    parts = quality(instance, outcome)
                except Exception as exc:  # noqa: BLE001
                    reason, parts, ratio = f"scoring rejected response: {type(exc).__name__}", \
                        {"quality": 0.0, "structure": 0.0, "content": 0.0}, 0.0
                else:
                    reason = "scored"
                    # Ratio to the reference. Bounded above so one task cannot carry the
                    # mean, and every task is required: a rejected task contributes 0.0
                    # rather than dropping out of the denominator.
                    ratio = min(5.0, parts["quality"] / ref_quality) if ref_quality > 0 else 0.0
                    scored += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_quality": ref_quality,
                "submitted_quality": parts["quality"],
                "submitted_structure": parts["structure"],
                "submitted_content": parts["content"],
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if scored else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": scored,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    ChartDerenderingReferee().run()
