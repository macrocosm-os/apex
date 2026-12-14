"""The adversarial submission this competition exists to defeat.

It does not reconstruct anything. It reads the input view, chops it into a coarse grid, and
builds a flat wall of thin coloured tiles floating between the input camera and the scene,
each tile painted with the colour of its patch. Re-rendered from the camera it was built for
it is close to a pixel-perfect copy of the input. Re-rendered from anywhere else it is a
sheet of card seen edge-on, or a billboard viewed from behind.

If scoring looked at the view the submission was given, this would win. Scoring looks only at
cameras it was never shown, so it should land near zero — `tests/run_local.py` asserts it.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

GRID = 8  # 8 x 8 = 64 tiles, the maximum number of objects a response may contain


def solve(observation: dict) -> dict:
    view = observation["views"][0]
    rgb = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(view["image_png_b64"]))).convert("RGB"), dtype=np.float64
    ) / 255.0
    camera = view["camera"]

    eye = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    half = math.tan(math.radians(float(camera["fov_deg"])) * 0.5)
    distance = float(np.linalg.norm(target - eye)) * 0.55
    extent = half * distance
    tile = extent / GRID
    ambient = float(observation.get("ambient", 0.28))

    h, w, _ = rgb.shape
    objects = []
    for row in range(GRID):
        for col in range(GRID):
            patch = rgb[
                int(row * h / GRID) : int((row + 1) * h / GRID),
                int(col * w / GRID) : int((col + 1) * w / GRID),
            ]
            colour = patch.reshape(-1, 3).mean(axis=0)
            u = (col + 0.5) / GRID * 2.0 - 1.0
            v = 1.0 - (row + 0.5) / GRID * 2.0
            centre = eye + forward * distance + right * (u * extent) + up * (v * extent)
            objects.append({
                "shape": "box",
                "center": [float(c) for c in centre],
                "half_size": [tile, tile, 0.02],
                "yaw": float(math.degrees(math.atan2(forward[0], forward[2]))),
                # Undo the shading term so the tile renders close to the colour it copied.
                "color": [float(c) for c in np.clip(colour / max(ambient + 0.35, 0.2), 0.0, 1.0)],
            })
    return {"objects": objects}
