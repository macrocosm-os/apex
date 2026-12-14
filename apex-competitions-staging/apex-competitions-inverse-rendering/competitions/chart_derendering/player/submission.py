"""Baseline submission for chart_derendering.

A deliberately crude starting point: it groups the strongly-coloured pixels of the image
into colour families, treats each family as a series, samples each family's vertical extent
across the width of the region it covers, and reports those samples as a percentage of the
region's height.

It recovers some of the shape of the table and almost none of its scale, because it never
looks at what is written on the axes. It is a floor to beat, not a design to follow.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

#: Returned table shape:
#:   {"series": [{"label": str, "values": [float, ...]}, ...]}
#: `values` are the series' y values in left-to-right order. Series order does not matter.


def _decode(observation: dict) -> np.ndarray:
    raw = base64.b64decode(observation["image_png_b64"])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)


def _colour_families(rgb: np.ndarray) -> list[np.ndarray]:
    """Masks of the image's dominant saturated colours, largest first."""
    arr = rgb.astype(np.int16)
    spread = arr.max(axis=2) - arr.min(axis=2)
    dark = arr.max(axis=2) < 110
    interesting = (spread > 45) | dark
    if interesting.sum() < 200:
        return []

    quant = (arr // 48).astype(np.int32)
    keys = quant[..., 0] * 64 + quant[..., 1] * 8 + quant[..., 2]
    values, counts = np.unique(keys[interesting], return_counts=True)
    order = np.argsort(-counts)
    total = counts.sum()

    masks = []
    for i in order[:6]:
        if counts[i] / total < 0.06:
            break
        masks.append(interesting & (keys == values[i]))
    return masks


def _series_from_mask(mask: np.ndarray) -> list[float]:
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    if cols.size < 4 or rows.size < 2:
        return []

    occupied = mask[:, cols[0] : cols[-1] + 1].any(axis=0)
    runs = int(np.count_nonzero(occupied[1:] & ~occupied[:-1])) + int(occupied[0])
    n_points = runs if 2 <= runs <= 24 else 7

    x_edges = np.linspace(cols[0], cols[-1] + 1, n_points + 1).astype(int)
    height = mask.shape[0]
    out = []
    for a, b in zip(x_edges[:-1], x_edges[1:]):
        band = mask[:, a : max(b, a + 1)]
        ys = np.flatnonzero(band.any(axis=1))
        if ys.size == 0:
            out.append(0.0)
        else:
            # Top of the painted area, as a percentage of the image height from the bottom.
            out.append(float(100.0 * (height - 1 - ys[0]) / max(1, height - 1)))
    return out


def solve(observation: dict) -> dict:
    """Recover the data table behind a rendered chart image.

    observation:
        image_png_b64  str   the chart, PNG bytes, base64-encoded
        image_format   str   "png"

    Returns {"series": [{"label": str, "values": [float, ...]}, ...]}.
    """
    try:
        rgb = _decode(observation)
    except Exception:
        return {"series": []}

    series = []
    for i, mask in enumerate(_colour_families(rgb)):
        values = _series_from_mask(mask)
        if values:
            series.append({"label": f"series {i + 1}", "values": values})
    return {"series": series}
