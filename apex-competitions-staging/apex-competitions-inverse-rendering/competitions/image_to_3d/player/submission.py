"""Baseline submission for image_to_3d.

A deliberately crude starting point. It finds the pixels in the first view that are neither
sky nor ground, splits them into a few blobs by colour, and for each blob plants one sphere
on the ground along the ray through the blob's centre, sized from how much of the frame the
blob covers.

It gets roughly the right number of things in roughly the right directions and almost
nothing else — depth along the ray is a guess, and shape is always a sphere. It is a floor
to beat, not a design to follow.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

#: Returned scene shape:
#:   {"objects": [
#:       {"shape": "sphere",   "center": [x, y, z], "radius": r,            "color": [r, g, b]},
#:       {"shape": "box",      "center": [x, y, z], "half_size": [a, b, c],
#:        "yaw": degrees, "color": [r, g, b]},
#:       {"shape": "cylinder", "center": [x, y, z], "radius": r, "height": h, "color": [r, g, b]},
#:   ]}
#: Colours are linear RGB in [0, 1]. The ground is the plane y = 0 and is not yours to send.


def _decode(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float64) / 255.0


def _camera_basis(camera: dict):
    eye = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-12)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, forward)
    return eye, forward, right, up


def solve(observation: dict) -> dict:
    """Recover a scene description from one or more rendered views.

    observation:
        views             list of {"camera": {...}, "image_png_b64": str}
        image_size        [width, height]
        ground_color      [r, g, b]      the plane y = 0
        background_color  [r, g, b]      what a ray that hits nothing takes
        light_direction   [x, y, z]      unit vector toward the light
        ambient           float          constant term in the shading
        scene_bounds      {"x": [...], "y": [...], "z": [...]}
        max_objects       int

    Returns {"objects": [...]}.
    """
    try:
        view = observation["views"][0]
        rgb = _decode(view["image_png_b64"])
        camera = view["camera"]
    except Exception:
        return {"objects": []}

    h, w, _ = rgb.shape
    ground = np.asarray(observation.get("ground_color", [0.5, 0.5, 0.5]), dtype=np.float64)
    sky = np.asarray(observation.get("background_color", [0.9, 0.9, 0.95]), dtype=np.float64)

    d_ground = np.abs(rgb - ground).mean(axis=2)
    d_sky = np.abs(rgb - sky).mean(axis=2)
    foreground = (d_ground > 0.10) & (d_sky > 0.10)
    if foreground.sum() < 20:
        return {"objects": []}

    quant = (rgb * 5.0).astype(np.int32)
    keys = quant[..., 0] * 36 + quant[..., 1] * 6 + quant[..., 2]
    values, counts = np.unique(keys[foreground], return_counts=True)
    order = np.argsort(-counts)

    eye, forward, right, up = _camera_basis(camera)
    half = math.tan(math.radians(float(camera["fov_deg"])) * 0.5)

    objects = []
    for i in order[:6]:
        if counts[i] < 0.02 * foreground.sum():
            break
        mask = foreground & (keys == values[i])
        ys, xs = np.nonzero(mask)
        if xs.size < 15:
            continue
        cx, cy = xs.mean(), ys.mean()
        ndc_x = (cx / max(w - 1, 1)) * 2.0 - 1.0
        ndc_y = 1.0 - (cy / max(h - 1, 1)) * 2.0
        direction = forward + ndc_x * half * right + ndc_y * half * up
        direction /= max(np.linalg.norm(direction), 1e-12)

        # No depth information is used: put the object where that ray crosses the height a
        # typical object's middle sits at.
        y_target = 0.5
        denom = direction[1] if abs(direction[1]) > 1e-6 else -1e-6
        t = (y_target - eye[1]) / denom
        if not (0.5 < t < 40.0):
            t = float(np.linalg.norm(eye)) * 0.9
        centre = eye + direction * t

        coverage = mask.sum() / float(w * h)
        radius = float(np.clip(math.sqrt(coverage) * 2.2, 0.22, 0.8))
        colour = rgb[mask].mean(axis=0) / max(float(observation.get("ambient", 0.28)) + 0.5, 0.2)
        objects.append({
            "shape": "sphere",
            "center": [float(centre[0]), radius, float(centre[2])],
            "radius": radius,
            "color": [float(c) for c in np.clip(colour, 0.0, 1.0)],
        })

    return {"objects": objects}
