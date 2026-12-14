"""image_to_3d gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the scene generator, the true scene behind
every rendered view, the held-out cameras, the reference reconstruction and the scoring rule.
Drives the player over the per-job network and writes /data/result.json plus one record per
task.

The task: one or two rendered views of a small scene go in, a description of that scene comes
out. The description is scored by RE-RENDERING it from cameras the submission was never
shown and comparing those frames to the true scene's frames from the same cameras.

That is the whole design. Scoring the input view would reward anything that reproduces a
picture; scoring views that were withheld rewards only something that got the arrangement of
the world right, because every other camera disagrees with a flat answer.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext
from render import AMBIENT, LIGHT_DIR, render

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "image_to_3d/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 20000

#: Resolution of the views handed to the player, and of the frames scoring compares. Scoring
#: is deliberately the smaller of the two: the referee's own render time has to stay a small
#: fraction of the budget, and agreement at 80x80 is already a fine-grained statement about
#: where things are.
VIEW_W = VIEW_H = 160
SCORE_W = SCORE_H = 80

#: How many cameras are withheld and scored on.
N_HELD_OUT = 4

#: Per-view credit split. Silhouette agreement gates the other two terms: colour and depth
#: are only meaningful where both renders put something, so they are measured on the overlap
#: and multiplied by how large that overlap is.
W_IOU_FLOOR = 0.40
W_COLOUR = 0.30
W_DEPTH = 0.30

#: Depth disagreement, in world units, at which the depth term reaches zero.
DEPTH_TOLERANCE = 1.5

#: Bounds the generator works inside, and the bounds a response is clamped to.
SCENE_X = 3.2
SCENE_Y = 3.0
MAX_OBJECTS = 64

_SHAPES = ("sphere", "box", "cylinder")


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep one part of the draw stable when another changes.
    """
    payload = f"apex-img23d-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _camera(azimuth_deg: float, elevation_deg: float, radius: float, fov_deg: float,
            target: tuple[float, float, float] = (0.0, 0.6, 0.0)) -> dict[str, Any]:
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return {
        "position": [
            radius * math.cos(e) * math.cos(a),
            radius * math.sin(e) + target[1],
            radius * math.cos(e) * math.sin(a),
        ],
        "target": list(target),
        "fov_deg": float(fov_deg),
    }


def _colour(rng: np.random.Generator, contrast: float) -> list[float]:
    """A material colour, pushed away from grey in proportion to the task's contrast."""
    base = rng.random(3)
    mean = base.mean()
    out = np.clip(mean + (base - mean) * (0.5 + 1.5 * contrast), 0.05, 0.98)
    return [float(v) for v in out]


def _place(rng: np.random.Generator, taken: list[tuple[float, float, float]], span: float) -> tuple[float, float]:
    """Pick a footprint that does not sit on top of an existing one."""
    for _ in range(40):
        x = float(rng.uniform(-span, span))
        z = float(rng.uniform(-span, span))
        if all((x - tx) ** 2 + (z - tz) ** 2 > (tr + 0.55) ** 2 for tx, tz, tr in taken):
            return x, z
    return float(rng.uniform(-span, span)), float(rng.uniform(-span, span))


def _make_object(rng: np.random.Generator, x: float, z: float, contrast: float, shape: str | None = None) -> dict[str, Any]:
    shape = shape or _SHAPES[int(rng.integers(0, len(_SHAPES)))]
    colour = _colour(rng, contrast)
    if shape == "sphere":
        r = float(rng.uniform(0.28, 0.65))
        return {"shape": "sphere", "center": [x, r, z], "radius": r, "color": colour}
    if shape == "cylinder":
        r = float(rng.uniform(0.22, 0.5))
        h = float(rng.uniform(0.5, 1.5))
        return {"shape": "cylinder", "center": [x, h * 0.5, z], "radius": r, "height": h, "color": colour}
    hs = [float(rng.uniform(0.25, 0.6)), float(rng.uniform(0.25, 0.8)), float(rng.uniform(0.25, 0.6))]
    return {"shape": "box", "center": [x, hs[1], z], "half_size": hs, "yaw": float(rng.uniform(0, 90)), "color": colour}


def _make_composite(rng: np.random.Generator, x: float, z: float, contrast: float) -> list[dict[str, Any]]:
    """Two or three primitives stacked into one recognisable thing.

    These exist so the scene is not only a scatter of isolated shapes: a stack has parts that
    occlude each other and parts whose support is only visible from some angles, which is
    exactly where a flat answer falls apart.
    """
    kind = int(rng.integers(0, 3))
    colour_a = _colour(rng, contrast)
    colour_b = _colour(rng, contrast)
    if kind == 0:  # a post with a ball on top
        h = float(rng.uniform(0.7, 1.4))
        r = float(rng.uniform(0.12, 0.25))
        ball = float(rng.uniform(0.25, 0.45))
        return [
            {"shape": "cylinder", "center": [x, h * 0.5, z], "radius": r, "height": h, "color": colour_a},
            {"shape": "sphere", "center": [x, h + ball * 0.8, z], "radius": ball, "color": colour_b},
        ]
    if kind == 1:  # two boxes, the upper one smaller and turned
        hs = [float(rng.uniform(0.35, 0.6)), float(rng.uniform(0.3, 0.55)), float(rng.uniform(0.35, 0.6))]
        hs2 = [hs[0] * 0.6, float(rng.uniform(0.2, 0.45)), hs[2] * 0.6]
        yaw = float(rng.uniform(0, 90))
        return [
            {"shape": "box", "center": [x, hs[1], z], "half_size": hs, "yaw": yaw, "color": colour_a},
            {"shape": "box", "center": [x, 2 * hs[1] + hs2[1], z], "half_size": hs2,
             "yaw": yaw + float(rng.uniform(20, 70)), "color": colour_b},
        ]
    # a slab with a cylinder leaning off centre
    hs = [float(rng.uniform(0.45, 0.8)), 0.12, float(rng.uniform(0.45, 0.8))]
    h = float(rng.uniform(0.5, 1.0))
    off = float(rng.uniform(-0.25, 0.25))
    return [
        {"shape": "box", "center": [x, hs[1], z], "half_size": hs, "yaw": float(rng.uniform(0, 90)), "color": colour_a},
        {"shape": "cylinder", "center": [x + off, 2 * hs[1] + h * 0.5, z + off],
         "radius": float(rng.uniform(0.15, 0.3)), "height": h, "color": colour_b},
    ]


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one scene, its input views and its held-out cameras, from the seed + conditions."""
    n_objects = int(conditions["n_objects"])
    scene_kind = str(conditions["scene_kind"])
    n_input_views = int(conditions["n_input_views"])
    contrast = float(conditions["material_contrast"])
    elevation = float(conditions["camera_elevation_deg"])

    srng = _task_rng(seed, index, "scene")
    objects: list[dict[str, Any]] = []
    taken: list[tuple[float, float, float]] = []
    while len(objects) < n_objects:
        x, z = _place(srng, taken, SCENE_X * 0.72)
        taken.append((x, z, 0.5))
        composite = scene_kind == "composites" or (scene_kind == "mixed" and srng.random() < 0.45)
        if composite and len(objects) + 2 <= n_objects + 1:
            objects.extend(_make_composite(srng, x, z, contrast))
        else:
            objects.append(_make_object(srng, x, z, contrast))

    scene = {
        "objects": objects,
        "ground_color": _colour(srng, 0.15 * contrast),
        "background_color": [float(v) for v in np.clip(0.80 + srng.random(3) * 0.18, 0, 1)],
    }

    crng = _task_rng(seed, index, "cameras")
    radius = float(crng.uniform(5.6, 7.4))
    fov = float(crng.uniform(34.0, 46.0))
    input_azimuths = [float(crng.uniform(0, 360))]
    if n_input_views > 1:
        input_azimuths.append((input_azimuths[0] + float(crng.uniform(25.0, 55.0))) % 360.0)
    input_cameras = [_camera(a, elevation, radius, fov) for a in input_azimuths]

    # Held-out cameras: far enough round from every input camera that nothing seen from the
    # input view determines what they see, plus one high view that no ground-level camera
    # constrains at all.
    held: list[dict[str, Any]] = []
    attempts = 0
    while len(held) < N_HELD_OUT - 1 and attempts < 400:
        attempts += 1
        a = float(crng.uniform(0, 360))
        if all(min(abs(a - b), 360 - abs(a - b)) >= 65.0 for b in input_azimuths):
            held.append(_camera(a, float(crng.uniform(8.0, 40.0)), radius * float(crng.uniform(0.92, 1.1)), fov))
            input_azimuths.append(a)
    while len(held) < N_HELD_OUT - 1:  # degenerate fallback; keeps the task count honest
        held.append(_camera(float(crng.uniform(0, 360)), 30.0, radius, fov))
    held.append(_camera(float(crng.uniform(0, 360)), float(crng.uniform(58.0, 76.0)), radius * 0.95, fov))

    return {
        "scene": scene,
        "input_cameras": input_cameras,
        "held_out_cameras": held,
        "n_objects": len(objects),
        "scene_kind": scene_kind,
    }


def _png_b64(rgb: np.ndarray) -> str:
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the input views, their cameras, and the fixed conventions.

    It does NOT contain the held-out cameras, the scene, or anything derived from them. The
    conventions are published because the task is otherwise underdetermined, not because they
    narrow the answer: knowing how a scene would be drawn says nothing about which scene it was.
    """
    views = []
    for cam in instance["input_cameras"]:
        frame = render(instance["scene"], cam, VIEW_W, VIEW_H)
        views.append({"camera": cam, "image_png_b64": _png_b64(frame["rgb"])})
    return {
        "views": views,
        "image_size": [VIEW_W, VIEW_H],
        "ground_color": instance["scene"]["ground_color"],
        "background_color": instance["scene"]["background_color"],
        "light_direction": [float(v) for v in LIGHT_DIR],
        "ambient": float(AMBIENT),
        "scene_bounds": {"x": [-SCENE_X, SCENE_X], "y": [0.0, SCENE_Y], "z": [-SCENE_X, SCENE_X]},
        "max_objects": MAX_OBJECTS,
    }


def _finite_vec(value: Any, length: int) -> np.ndarray | None:
    if isinstance(value, (str, bytes, int, float, bool)) or value is None:
        return None
    try:
        arr = np.asarray(value)
    except Exception:
        return None
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the arithmetic below.
    if arr.dtype.kind not in "biuf" or arr.ndim != 1 or arr.size != length:
        return None
    out = arr.astype(np.float64, casting="unsafe")
    if not np.all(np.isfinite(out)):
        return None
    # Range-check before anything uses these as geometry: a value near the float64 maximum
    # turns into inf inside the intersection arithmetic.
    if np.max(np.abs(out)) > 1e6:
        return None
    return out


def _finite_scalar(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    out = float(value)
    if not math.isfinite(out) or abs(out) > 1e6:
        return None
    return out


def normalise_scene(response: Any) -> dict[str, Any] | str:
    """Turn a player response into a renderable scene, or return a rejection reason.

    Every response is attacker-controlled input and goes straight into the renderer, so each
    field is type-checked, range-checked and clamped into the generator's own bounds before
    it reaches any arithmetic. Individual objects that cannot be read are dropped (a scene is
    a list of independent things, and one bad entry is not a reason to throw the rest away);
    structural problems reject the whole response. Either way the result is a reason string,
    never an exception and never a default that carries credit.
    """
    if response is None:
        return "no response returned"
    if isinstance(response, dict):
        raw = response.get("objects")
    elif isinstance(response, list):
        raw = response
    else:
        return f"response must be an object or a list, got {type(response).__name__}"
    if not isinstance(raw, list):
        return "response.objects must be a list"
    if len(raw) > MAX_OBJECTS:
        return f"too many objects: {len(raw)} > {MAX_OBJECTS}"

    objects: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        shape = entry.get("shape")
        if shape not in _SHAPES:
            continue
        centre = _finite_vec(entry.get("center"), 3)
        colour = _finite_vec(entry.get("color"), 3)
        if centre is None or colour is None:
            continue
        centre = np.clip(centre, [-SCENE_X * 2, -SCENE_Y, -SCENE_X * 2], [SCENE_X * 2, SCENE_Y * 2, SCENE_X * 2])
        colour = np.clip(colour, 0.0, 1.0)
        obj: dict[str, Any] = {"shape": shape, "center": [float(v) for v in centre],
                               "color": [float(v) for v in colour]}
        if shape == "sphere":
            r = _finite_scalar(entry.get("radius"))
            if r is None or r <= 0:
                continue
            obj["radius"] = float(min(r, SCENE_Y))
        elif shape == "cylinder":
            r = _finite_scalar(entry.get("radius"))
            h = _finite_scalar(entry.get("height"))
            if r is None or h is None or r <= 0 or h <= 0:
                continue
            obj["radius"] = float(min(r, SCENE_Y))
            obj["height"] = float(min(h, SCENE_Y * 2))
        else:
            hs = _finite_vec(entry.get("half_size"), 3)
            if hs is None or np.any(hs <= 0):
                continue
            obj["half_size"] = [float(v) for v in np.minimum(hs, SCENE_Y)]
            yaw = _finite_scalar(entry.get("yaw"))
            obj["yaw"] = float(yaw % 360.0) if yaw is not None else 0.0
        objects.append(obj)

    if not objects:
        return "response contained no readable objects"
    return {"objects": objects}


def view_score(true_frame: dict[str, np.ndarray], pred_frame: dict[str, np.ndarray]) -> dict[str, float]:
    """Agreement between two renders of the same camera, in [0, 1].

    Silhouette agreement is the gate. Where neither render puts an object there is nothing to
    be right about — the ground and the sky are free — so colour and depth are measured only
    on the overlap and the whole thing is scaled by how much of the union that overlap is.
    """
    a = true_frame["object_mask"]
    b = pred_frame["object_mask"]
    union = np.count_nonzero(a | b)
    inter_mask = a & b
    inter = np.count_nonzero(inter_mask)
    if union == 0:
        return {"score": 0.0, "iou": 0.0, "colour": 0.0, "depth": 0.0}
    iou = inter / union
    if inter == 0:
        return {"score": 0.0, "iou": 0.0, "colour": 0.0, "depth": 0.0}

    colour_err = np.abs(true_frame["rgb"][inter_mask] - pred_frame["rgb"][inter_mask]).mean()
    colour = float(np.clip(1.0 - colour_err / 0.5, 0.0, 1.0))

    d_t = true_frame["depth"][inter_mask]
    d_p = pred_frame["depth"][inter_mask]
    good = np.isfinite(d_t) & np.isfinite(d_p)
    if np.count_nonzero(good) == 0:
        depth = 0.0
    else:
        depth = float(np.clip(1.0 - np.abs(d_t[good] - d_p[good]).mean() / DEPTH_TOLERANCE, 0.0, 1.0))

    score = iou * (W_IOU_FLOOR + W_COLOUR * colour + W_DEPTH * depth)
    return {"score": float(score), "iou": float(iou), "colour": colour, "depth": depth}


def quality(instance: dict[str, Any], scene: dict[str, Any]) -> dict[str, float]:
    """Mean agreement over the held-out cameras. This is the whole score."""
    full = dict(scene)
    # Ground and sky are fixed by the task and handed to the player, so they are supplied here
    # rather than taken from the response: a submission cannot earn or lose anything by
    # restating them, and cannot repaint the world to hide a bad reconstruction.
    full["ground_color"] = instance["scene"]["ground_color"]
    full["background_color"] = instance["scene"]["background_color"]

    parts = []
    for cam in instance["held_out_cameras"]:
        true_frame = render(instance["scene"], cam, SCORE_W, SCORE_H)
        pred_frame = render(full, cam, SCORE_W, SCORE_H)
        parts.append(view_score(true_frame, pred_frame))
    return {
        "quality": float(np.mean([p["score"] for p in parts])),
        "iou": float(np.mean([p["iou"] for p in parts])),
        "colour": float(np.mean([p["colour"] for p in parts])),
        "depth": float(np.mean([p["depth"] for p in parts])),
    }


def reference_scene(seed: int, index: int, instance: dict[str, Any]) -> dict[str, Any]:
    """The yardstick every task is scored against: a deliberately imperfect reconstruction.

    It is built by perturbing the true scene rather than by solving the task, because the
    only honest in-referee solver for this problem would be a solver for the competition.
    Perturbation gives a denominator that is stable round to round, reproducible from the
    seed, and expressed in the same units the submission is judged in. It is a normaliser,
    not a target: see HANDOFF.md §4.
    """
    rng = _task_rng(seed, index, "reference")
    objects = []
    source = instance["scene"]["objects"]
    drop = len(source) >= 4 and rng.random() < 0.25
    for i, obj in enumerate(source):
        if drop and i == len(source) - 1:
            continue
        new = {k: (list(v) if isinstance(v, list) else v) for k, v in obj.items()}
        new["center"] = [float(c + rng.normal(0.0, 0.11)) for c in obj["center"]]
        new["color"] = [float(np.clip(c + rng.normal(0.0, 0.055), 0, 1)) for c in obj["color"]]
        if "radius" in new:
            new["radius"] = float(max(0.05, new["radius"] * (1.0 + rng.normal(0.0, 0.08))))
        if "height" in new:
            new["height"] = float(max(0.05, new["height"] * (1.0 + rng.normal(0.0, 0.08))))
        if "half_size" in new:
            new["half_size"] = [float(max(0.05, h * (1.0 + rng.normal(0.0, 0.08)))) for h in new["half_size"]]
        if "yaw" in new:
            new["yaw"] = float(new["yaw"] + rng.normal(0.0, 9.0))
        objects.append(new)
    if not objects:
        objects = [dict(source[0])]
    return {"objects": objects}


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class ImageTo3DReferee(Referee):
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
                k: task[k]
                for k in ("n_objects", "scene_kind", "n_input_views", "material_contrast", "camera_elevation_deg")
            }
            instance = build_instance(ctx.seed, index, conditions)
            ref_parts = quality(instance, reference_scene(ctx.seed, index, instance))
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

            outcome = normalise_scene(response) if not fault else fault
            empty = {"quality": 0.0, "iou": 0.0, "colour": 0.0, "depth": 0.0}
            if isinstance(outcome, str):
                reason, parts, ratio = (fault or outcome), empty, 0.0
            else:
                try:
                    parts = quality(instance, outcome)
                except Exception as exc:  # noqa: BLE001
                    # A response that survives normalisation but still breaks the renderer is
                    # a zero for the task, not a dead round.
                    reason, parts, ratio = f"render rejected response: {type(exc).__name__}", empty, 0.0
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
                "submitted_iou": parts["iou"],
                "submitted_colour": parts["colour"],
                "submitted_depth": parts["depth"],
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
    ImageTo3DReferee().run()
