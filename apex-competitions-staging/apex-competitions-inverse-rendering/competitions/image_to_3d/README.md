# image_to_3d

One or two rendered views of a small scene go in. A description of that scene comes out —
and it is judged by re-rendering it **from cameras you never saw**.

That is the whole point. A submission that reproduces the picture you were given can be
perfect from your camera and nonsense from every other angle. Scoring never looks at your
camera.

Every task is a scene generated fresh this round from a seed you cannot see or predict: two
to six primitives and simple stacked composites on a ground plane, with varied materials,
camera elevation and field of view. There is no fixed dataset and nothing to memorise.

## What you submit

A Python file defining `solve(observation)`.

```python
def solve(observation: dict) -> dict:
    ...
```

`observation`:

| key | type | meaning |
|---|---|---|
| `views` | `list` | one or two `{"camera": {...}, "image_png_b64": str}` |
| `image_size` | `[w, h]` | the views' resolution |
| `ground_color` | `[r, g, b]` | albedo of the plane `y = 0` |
| `background_color` | `[r, g, b]` | what a ray that hits nothing takes |
| `light_direction` | `[x, y, z]` | unit vector toward the light |
| `ambient` | `float` | the constant term in the shading |
| `scene_bounds` | `{"x": [...], "y": [...], "z": [...]}` | where objects live |
| `max_objects` | `int` | 64 |

A camera is `{"position": [x, y, z], "target": [x, y, z], "fov_deg": float}`, with `+Y` up.

Return:

```python
{"objects": [
    {"shape": "sphere",   "center": [x, y, z], "radius": r,                      "color": [r, g, b]},
    {"shape": "box",      "center": [x, y, z], "half_size": [a, b, c], "yaw": d, "color": [r, g, b]},
    {"shape": "cylinder", "center": [x, y, z], "radius": r, "height": h,         "color": [r, g, b]},
]}
```

Colours are linear RGB in `[0, 1]`. `yaw` is degrees about `+Y`. A cylinder's axis is `+Y`
and its `center` is its middle. The ground and the sky are fixed by the task and supplied to
the scorer for you — you neither gain nor lose anything by sending them.

Objects that cannot be read (unknown shape, non-numeric or non-finite fields, a non-positive
size) are dropped; geometry outside the scene bounds is clamped into them. A response with no
readable object at all, more than 64 objects, a structurally malformed body, an exception, a
timeout or a disconnection scores zero for that task.

## The rendering conventions

Published, because the task would otherwise be underdetermined. Knowing how a scene would be
drawn tells you nothing about which scene it was.

- Right-handed world, `+Y` up, ground is the plane `y = 0`.
- One directional light plus a constant ambient term. No shadows, no interreflection.
- Lambertian shading: `rgb = albedo * (ambient + (1 - ambient) * max(0, n · l))`.
- Rays that hit nothing take `background_color`.

## How you are scored

Your scene is re-rendered from **four held-out cameras**. Three of them sit at least 65°
around from every camera you were shown; the fourth looks down from above. For each one, your
frame is compared to the true scene's frame:

```
view score = IoU * (0.40 + 0.30 * colour agreement + 0.30 * depth agreement)
```

where IoU is over the object silhouette (ground and sky are free), and colour and depth are
measured only where both renders put an object. The task score is the mean over the four
cameras.

Your round score is the mean, over every task, of your task score divided by a reference
reconstruction's score on the same task, clamped at 5.0. **Every task counts**: one you fail
contributes zero rather than dropping out of the average.

## Getting started

`player/submission.py` is a working baseline: it finds colour blobs in the first view and
plants one sphere per blob along the ray through it, guessing the depth. It gets roughly the
right things in roughly the right directions and little else.

```bash
cd competitions/image_to_3d
PYTHONPATH=../../_shared python3 tests/run_local.py 8
```

`tests/adversarial/billboard.py` is the submission this competition is built to defeat — a
flat wall of coloured tiles that copies the input view. Run it and watch it score near zero.

## What your submission runs inside

A sandbox with no network egress, 2 CPUs, 2 GiB of memory, Python 3.12, and
`numpy==2.1.3`, `pillow==11.0.0`, `onnxruntime==1.20.1`. Your file may be up to 32 MB, so a
compact model artifact can travel inside it. You get 20 seconds per scene.
