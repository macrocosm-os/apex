# chart_derendering

A chart image goes in. The table of numbers that produced it comes out.

Every task is a chart that was drawn from a data table this round generated: bar, grouped
bar, stacked bar, line or scatter, in a presentation drawn at random from a wide range —
fonts, palettes, gridlines, tick densities, rotated tick labels, log axes, legends inside and
outside the axes, with and without titles, spines and thousands separators. You are given the
rendered image and nothing else. You return the series behind it.

There is no fixed dataset. The charts are generated fresh every round from a seed you cannot
see or predict, so there is nothing to memorise and nothing to look up.

## What you submit

A Python file defining `solve(observation)`.

```python
def solve(observation: dict) -> dict:
    ...
```

`observation`:

| key | type | meaning |
|---|---|---|
| `image_png_b64` | `str` | the chart, PNG bytes, base64-encoded |
| `image_format` | `str` | `"png"` |

Return:

```python
{"series": [{"label": "north", "values": [12.0, 14.5, 11.0, ...]}, ...]}
```

- `label` — the series' name as the chart presents it. Case, punctuation and spacing are
  normalised away before comparison, and near-misses earn partial credit.
- `values` — the series' y values, **in left-to-right order**, in the units the y axis is
  drawn in. For a stacked bar chart, the per-series values, not the cumulative heights.
- Series order does not matter. Your series are matched to the true series by optimal
  assignment, so you can return them in any order you like.

A response that cannot be read at all — not a list, non-numeric values, NaN, infinity, a
value outside the representable range, more than 32 series or more than 256 points in one
series — scores zero for that task. So does an exception, a timeout and a disconnection.

## How you are scored

Each true series is matched to one of your series by optimal assignment, maximising a pair
score built from four parts:

| part | weight | what it measures |
|---|---|---|
| point count | 0.04 | how many values the series has |
| label | 0.18 | agreement with the series' name, punctuation- and case-insensitive |
| shape | 0.23 | agreement up to an affine rescaling — the right picture in the wrong units |
| values | 0.55 | agreement in the chart's own units, inside a tolerance set by the axis span |

The task score is the sum over matched pairs divided by `max(true series, your series)` —
inventing a series costs exactly what missing one does. A value is fully correct inside 1.5%
of the rendered y-axis span and worth nothing beyond 3% of it; on a log axis that span and
that error are measured in decades.

Your round score is the mean, over every task, of your task score divided by a reference
extractor's score on the same task, clamped at 5.0. **Every task counts**: one you fail
contributes zero rather than dropping out of the average.

## Getting started

`player/submission.py` is a working baseline. It groups the strongly-coloured pixels into
colour families, treats each family as a series, and reports how high each one reaches as a
percentage of the image. It recovers some of the table's shape and almost none of its scale.
Copy it, beat it against `fixtures/input.json` locally, and submit.

```bash
cd competitions/chart_derendering
PYTHONPATH=../../_shared python3 tests/run_local.py 30
```

## What your submission runs inside

A sandbox with no network egress, 2 CPUs, 2 GiB of memory, Python 3.12, and
`numpy==2.1.3`, `pillow==11.0.0`, `onnxruntime==1.20.1`. Your file may be up to 32 MB, so a
compact model artifact can travel inside it. You get 20 seconds per chart.
