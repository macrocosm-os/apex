"""Headroom probe: a real solver, not an oracle.

It sees exactly what a submission sees — the input view(s), their cameras, and the published
shading conventions — and nothing else. It proposes a scene, renders it from the INPUT
cameras with its own copy of the renderer, and hill-climbs the object parameters to reduce
the difference from the input image. No ground truth is read anywhere.

This is the method the competition is asking for, written badly and run for a few hundred
iterations, so the number it produces is a lower bound on what a serious attempt is worth
rather than an upper bound. It imports the referee's renderer only to avoid shipping a second
copy of arithmetic a miner would reimplement from the README; it does not touch the referee's
scenes, cameras or scores.
"""

from __future__ import annotations

import base64
import io
import math
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "referee")
from render import render  # noqa: E402

FIT_RES = 56
RESTARTS = 3
STEPS = 320


def _decode(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.float64) / 255.0


def _downsample(img: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize((size, size), Image.BILINEAR), dtype=np.float64) / 255.0


def _seed_objects(rgb: np.ndarray, observation: dict, camera: dict, rng) -> list[dict]:
    """Rough starting guess: one object per colour blob, on the ground under its ray."""
    ground = np.asarray(observation["ground_color"], dtype=np.float64)
    sky = np.asarray(observation["background_color"], dtype=np.float64)
    fg = (np.abs(rgb - ground).mean(axis=2) > 0.10) & (np.abs(rgb - sky).mean(axis=2) > 0.10)
    if fg.sum() < 20:
        return []

    eye = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    half = math.tan(math.radians(float(camera["fov_deg"])) * 0.5)

    quant = (rgb * 5).astype(int)
    keys = quant[..., 0] * 36 + quant[..., 1] * 6 + quant[..., 2]
    vals, counts = np.unique(keys[fg], return_counts=True)
    h, w, _ = rgb.shape

    objects = []
    for i in np.argsort(-counts)[:8]:
        if counts[i] < 0.015 * fg.sum():
            break
        mask = fg & (keys == vals[i])
        ys, xs = np.nonzero(mask)
        if xs.size < 12:
            continue
        # Aim at the bottom of the blob: that is roughly where it meets the ground.
        ndc_x = ((xs.mean()) / max(w - 1, 1)) * 2 - 1
        ndc_y = 1 - (ys.max() / max(h - 1, 1)) * 2
        d = forward + ndc_x * half * right + ndc_y * half * up
        d /= np.linalg.norm(d)
        t = (0.0 - eye[1]) / (d[1] if abs(d[1]) > 1e-6 else -1e-6)
        if not (0.5 < t < 40):
            continue
        foot = eye + d * t
        size = float(np.clip(math.sqrt(mask.sum() / (w * h)) * 2.0, 0.22, 0.8))
        shape = ("sphere", "box", "cylinder")[int(rng.integers(0, 3))]
        colour = np.clip(rgb[mask].mean(axis=0) / max(float(observation.get("ambient", 0.28)) + 0.5, 0.2), 0, 1)
        if shape == "sphere":
            obj = {"shape": "sphere", "center": [float(foot[0]), size, float(foot[2])], "radius": size}
        elif shape == "cylinder":
            obj = {"shape": "cylinder", "center": [float(foot[0]), size, float(foot[2])],
                   "radius": size * 0.6, "height": size * 2}
        else:
            obj = {"shape": "box", "center": [float(foot[0]), size, float(foot[2])],
                   "half_size": [size, size, size], "yaw": 0.0}
        obj["color"] = [float(c) for c in colour]
        objects.append(obj)
    return objects


def _params(objects):
    v = []
    for o in objects:
        v.extend(o["center"])
        v.extend(o["color"])
        if o["shape"] == "sphere":
            v.append(o["radius"])
        elif o["shape"] == "cylinder":
            v.extend([o["radius"], o["height"]])
        else:
            v.extend(o["half_size"])
            v.append(o["yaw"] / 90.0)
    return np.array(v, dtype=np.float64)


def _unpack(objects, vec):
    out, k = [], 0
    for o in objects:
        n = {"shape": o["shape"]}
        n["center"] = [float(x) for x in vec[k:k + 3]]; k += 3
        n["color"] = [float(np.clip(x, 0, 1)) for x in vec[k:k + 3]]; k += 3
        if o["shape"] == "sphere":
            n["radius"] = float(np.clip(vec[k], 0.08, 1.4)); k += 1
        elif o["shape"] == "cylinder":
            n["radius"] = float(np.clip(vec[k], 0.08, 1.2)); k += 1
            n["height"] = float(np.clip(vec[k], 0.1, 2.6)); k += 1
        else:
            n["half_size"] = [float(np.clip(x, 0.08, 1.2)) for x in vec[k:k + 3]]; k += 3
            n["yaw"] = float(vec[k] * 90.0); k += 1
        out.append(n)
    return out


def solve(observation: dict) -> dict:
    views = observation.get("views") or []
    if not views:
        return {"objects": []}
    targets = [(_downsample(_decode(v["image_png_b64"]), FIT_RES), v["camera"]) for v in views]
    fixed = {"ground_color": observation["ground_color"], "background_color": observation["background_color"]}

    def loss(objects):
        total = 0.0
        scene = dict(fixed, objects=objects)
        for img, cam in targets:
            total += float(np.abs(render(scene, cam, FIT_RES, FIT_RES)["rgb"] - img).mean())
        return total / len(targets)

    best_objects, best_loss = [], float("inf")
    for restart in range(RESTARTS):
        rng = np.random.default_rng(restart)
        objects = _seed_objects(targets[0][0], observation, targets[0][1], rng)
        if not objects:
            continue
        vec = _params(objects)
        current = loss(_unpack(objects, vec))
        scale = 0.22
        for step in range(STEPS):
            trial = vec + rng.normal(0.0, scale, size=vec.size) * (rng.random(vec.size) < 0.4)
            value = loss(_unpack(objects, trial))
            if value < current:
                vec, current = trial, value
            if step % 30 == 29:
                scale *= 0.65
        if current < best_loss:
            best_loss, best_objects = current, _unpack(objects, vec)

    return {"objects": best_objects}
