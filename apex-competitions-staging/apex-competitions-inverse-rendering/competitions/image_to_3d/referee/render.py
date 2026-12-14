"""A small analytic ray tracer, vectorised over rays with numpy.

Why this and not a DCC application or a GL-backed renderer: the referee image has to build
reproducibly in CI and render a few hundred small frames inside a time budget. Blender,
MuJoCo, pyrender and friends all drag in either a large binary or an OSMesa/EGL stack whose
behaviour depends on the host's graphics libraries — a renderer whose output can shift with
the base image is not a scorer. This module intersects rays with three primitives and a
ground plane in closed form; it depends on numpy and nothing else, and the same scene
produces the same pixels on any machine. See HANDOFF.md §6.

Conventions (documented in the competition README, because a submission has to be able to
predict them):
  - Right-handed world. +Y is up. The ground is the plane y = 0.
  - A camera is (position, target, fov_deg); up is +Y.
  - One directional light plus a constant ambient term; no shadows, no interreflection.
  - Shading is Lambertian: rgb = albedo * (AMBIENT + (1 - AMBIENT) * max(0, n . l)).
  - Rays that hit nothing take the background colour.
"""

from __future__ import annotations

from typing import Any

import numpy as np

AMBIENT = 0.28
LIGHT_DIR = np.array([0.45, 0.80, 0.40], dtype=np.float64)
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
FAR = 1e9


def camera_rays(camera: dict[str, Any], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin[3], directions[H*W, 3]) for a pinhole camera."""
    eye = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    fov = float(camera["fov_deg"])

    forward = target - eye
    forward = forward / max(np.linalg.norm(forward), 1e-12)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    half = np.tan(np.radians(fov) * 0.5)
    ys, xs = np.meshgrid(
        np.linspace(1.0, -1.0, height), np.linspace(-1.0, 1.0, width), indexing="ij"
    )
    dirs = (
        forward[None, None, :]
        + (xs * half)[..., None] * right[None, None, :]
        + (ys * half)[..., None] * up[None, None, :]
    )
    dirs = dirs.reshape(-1, 3)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return eye, dirs


def _hit_sphere(origin, dirs, centre, radius):
    oc = origin - centre
    b = dirs @ oc
    c = float(oc @ oc) - radius * radius
    disc = b * b - c
    t = np.full(dirs.shape[0], FAR)
    ok = disc > 0.0
    if not ok.any():
        return t, np.zeros_like(dirs)
    sq = np.sqrt(disc[ok])
    t0 = -b[ok] - sq
    t1 = -b[ok] + sq
    tt = np.where(t0 > 1e-4, t0, t1)
    tt = np.where(tt > 1e-4, tt, FAR)
    t[ok] = tt
    normals = np.zeros_like(dirs)
    live = t < FAR
    if live.any():
        p = origin + dirs[live] * t[live][:, None]
        n = (p - centre) / radius
        normals[live] = n
    return t, normals


def _hit_box(origin, dirs, centre, half_size, yaw_deg):
    """Slab test in the box's own frame (a yaw rotation about +Y)."""
    a = np.radians(yaw_deg)
    ca, sa = np.cos(a), np.sin(a)
    # World -> local is the inverse (transpose) of the yaw rotation.
    rot = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]])
    o = (origin - centre) @ rot.T
    d = dirs @ rot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t0 = (-half_size - o) * inv
        t1 = (half_size - o) * inv
    tmin = np.nanmax(np.minimum(t0, t1), axis=1)
    tmax = np.nanmin(np.maximum(t0, t1), axis=1)
    t = np.full(dirs.shape[0], FAR)
    ok = (tmax >= np.maximum(tmin, 1e-4)) & np.isfinite(tmin)
    t[ok] = np.where(tmin[ok] > 1e-4, tmin[ok], tmax[ok])
    t[t <= 1e-4] = FAR

    normals = np.zeros_like(dirs)
    live = t < FAR
    if live.any():
        p = o + d[live] * t[live][:, None]
        rel = p / np.maximum(half_size, 1e-9)
        axis = np.argmax(np.abs(rel), axis=1)
        local_n = np.zeros((live.sum(), 3))
        local_n[np.arange(local_n.shape[0]), axis] = np.sign(
            rel[np.arange(local_n.shape[0]), axis]
        )
        normals[live] = local_n @ rot
    return t, normals


def _hit_cylinder(origin, dirs, centre, radius, height):
    """A capped cylinder with its axis along +Y, `centre` at its middle."""
    y_lo, y_hi = centre[1] - height * 0.5, centre[1] + height * 0.5
    ox, oz = origin[0] - centre[0], origin[2] - centre[2]
    dx, dz = dirs[:, 0], dirs[:, 2]

    a = dx * dx + dz * dz
    b = ox * dx + oz * dz
    c = ox * ox + oz * oz - radius * radius
    disc = b * b - a * c

    t = np.full(dirs.shape[0], FAR)
    normals = np.zeros_like(dirs)

    ok = (disc > 0.0) & (a > 1e-12)
    if ok.any():
        sq = np.sqrt(disc[ok])
        for root in (-1.0, 1.0):
            tt = (-b[ok] + root * sq) / a[ok]
            y = origin[1] + dirs[ok, 1] * tt
            good = (tt > 1e-4) & (y >= y_lo) & (y <= y_hi)
            idx = np.flatnonzero(ok)[good]
            better = tt[good] < t[idx]
            sel = idx[better]
            t[sel] = tt[good][better]
            p = origin + dirs[sel] * t[sel][:, None]
            n = np.stack([p[:, 0] - centre[0], np.zeros(sel.size), p[:, 2] - centre[2]], axis=1)
            normals[sel] = n / max(radius, 1e-9)

    # Caps.
    with np.errstate(divide="ignore", invalid="ignore"):
        for y_plane, ny in ((y_lo, -1.0), (y_hi, 1.0)):
            tt = (y_plane - origin[1]) / dirs[:, 1]
            p_x = origin[0] + dirs[:, 0] * tt - centre[0]
            p_z = origin[2] + dirs[:, 2] * tt - centre[2]
            good = (tt > 1e-4) & (p_x * p_x + p_z * p_z <= radius * radius) & (tt < t)
            good = np.nan_to_num(good, nan=False).astype(bool)
            t[good] = tt[good]
            normals[good] = np.array([0.0, ny, 0.0])
    return t, normals


def _hit_ground(origin, dirs):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (0.0 - origin[1]) / dirs[:, 1]
    t = np.where(np.isfinite(t) & (t > 1e-4), t, FAR)
    # Keep the ground finite so a grazing ray does not paint the horizon.
    t = np.where(t > 200.0, FAR, t)
    normals = np.zeros_like(dirs)
    normals[t < FAR] = np.array([0.0, 1.0, 0.0])
    return t, normals


def render(scene: dict[str, Any], camera: dict[str, Any], width: int, height: int) -> dict[str, np.ndarray]:
    """Render a scene. Returns rgb[H,W,3] in [0,1], depth[H,W] and object_mask[H,W]."""
    origin, dirs = camera_rays(camera, width, height)
    n = dirs.shape[0]

    best_t = np.full(n, FAR)
    best_n = np.zeros((n, 3))
    best_albedo = np.zeros((n, 3))
    is_object = np.zeros(n, dtype=bool)

    ground_colour = np.asarray(scene.get("ground_color", [0.55, 0.55, 0.58]), dtype=np.float64)
    t_g, n_g = _hit_ground(origin, dirs)
    closer = t_g < best_t
    best_t[closer] = t_g[closer]
    best_n[closer] = n_g[closer]
    best_albedo[closer] = ground_colour

    for obj in scene.get("objects", []):
        shape = obj["shape"]
        centre = np.asarray(obj["center"], dtype=np.float64)
        if shape == "sphere":
            t_o, n_o = _hit_sphere(origin, dirs, centre, float(obj["radius"]))
        elif shape == "box":
            t_o, n_o = _hit_box(
                origin, dirs, centre, np.asarray(obj["half_size"], dtype=np.float64), float(obj.get("yaw", 0.0))
            )
        elif shape == "cylinder":
            t_o, n_o = _hit_cylinder(origin, dirs, centre, float(obj["radius"]), float(obj["height"]))
        else:
            continue
        closer = t_o < best_t
        if not closer.any():
            continue
        best_t[closer] = t_o[closer]
        best_n[closer] = n_o[closer]
        best_albedo[closer] = np.asarray(obj["color"], dtype=np.float64)
        is_object[closer] = True

    lambert = np.clip(best_n @ LIGHT_DIR, 0.0, 1.0)
    shade = AMBIENT + (1.0 - AMBIENT) * lambert
    rgb = np.clip(best_albedo * shade[:, None], 0.0, 1.0)

    background = np.asarray(scene.get("background_color", [0.86, 0.90, 0.95]), dtype=np.float64)
    miss = best_t >= FAR
    rgb[miss] = background
    depth = np.where(miss, np.nan, best_t)

    return {
        "rgb": rgb.reshape(height, width, 3),
        "depth": depth.reshape(height, width),
        "object_mask": is_object.reshape(height, width),
    }
