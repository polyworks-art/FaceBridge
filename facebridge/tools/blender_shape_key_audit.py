"""Blender shape-key audit for FaceBridge/Faceit rigs.

Run this inside Blender with the character mesh selected:

    Text Editor > Open this file > Run Script

It iterates all shape keys, sets each one to 1.0, optionally captures a
screenshot, measures geometric deformation against Basis, and writes:

    facebridge_shape_audit/audit_report.json
    facebridge_shape_audit/facebridge_profile_limits.json

Copy the generated "limit" values into FaceBridge's profile JSON, or merge the
JSON programmatically. If APPLY_SLIDER_LIMITS is True, the script also lowers
Blender's shape-key slider_max for flagged shapes.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import bpy


TAKE_SCREENSHOTS = True
APPLY_SLIDER_LIMITS = False
CLOSE_BLENDER_WHEN_DONE = True
OUTPUT_DIR_NAME = "facebridge_shape_audit"

# Conservative default. A value of 0.08 means "one shape key moves at least one
# vertex by 8% of the neutral mesh diagonal", which is already large for most
# facial correctives.
MAX_DISPLACEMENT_NORM = 0.08
MAX_BBOX_GROWTH = 0.18
MIN_RECOMMENDED_LIMIT = 20.0


ARKIT_BLENDSHAPES = {
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawRight",
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft",
    "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
}


def active_mesh_object():
    obj = bpy.context.object
    if obj and obj.type == "MESH" and obj.data.shape_keys:
        return obj

    for candidate in bpy.context.selected_objects:
        if candidate.type == "MESH" and candidate.data.shape_keys:
            return candidate

    for candidate in bpy.context.scene.objects:
        if candidate.type == "MESH" and candidate.data.shape_keys:
            bpy.context.view_layer.objects.active = candidate
            candidate.select_set(True)
            return candidate

    raise RuntimeError("No mesh object with shape keys found in the scene.")


def arkit_name_from_blender(name: str) -> str | None:
    if name in ARKIT_BLENDSHAPES:
        return name

    cleaned = name.split(".")[-1].split(":")[-1]
    if cleaned in ARKIT_BLENDSHAPES:
        return cleaned

    if cleaned.endswith("_L"):
        candidate = cleaned[:-2] + "Left"
    elif cleaned.endswith("_R"):
        candidate = cleaned[:-2] + "Right"
    else:
        candidate = cleaned

    return candidate if candidate in ARKIT_BLENDSHAPES else None


def vector_len(v) -> float:
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def bounds(coords):
    min_x = min(v.x for v in coords)
    min_y = min(v.y for v in coords)
    min_z = min(v.z for v in coords)
    max_x = max(v.x for v in coords)
    max_y = max(v.y for v in coords)
    max_z = max(v.z for v in coords)
    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def diag_from_bounds(b) -> float:
    lo, hi = b
    dx = hi[0] - lo[0]
    dy = hi[1] - lo[1]
    dz = hi[2] - lo[2]
    return max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)


def bbox_growth(basis_bounds, shape_bounds) -> float:
    basis_diag = diag_from_bounds(basis_bounds)
    shape_diag = diag_from_bounds(shape_bounds)
    return max(0.0, (shape_diag - basis_diag) / basis_diag)


def recommended_limit(max_disp_norm: float, growth: float) -> float:
    limit = 100.0
    if max_disp_norm > MAX_DISPLACEMENT_NORM:
        limit = min(limit, 100.0 * MAX_DISPLACEMENT_NORM / max_disp_norm)
    if growth > MAX_BBOX_GROWTH:
        limit = min(limit, 100.0 * MAX_BBOX_GROWTH / growth)
    return max(MIN_RECOMMENDED_LIMIT, min(100.0, limit))


def reset_shape_keys(obj):
    for key in obj.data.shape_keys.key_blocks:
        key.value = 0.0


def screenshot(filepath: Path):
    if not TAKE_SCREENSHOTS:
        return
    try:
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        bpy.ops.screen.screenshot(filepath=str(filepath))
    except Exception as exc:
        print(f"[FaceBridge audit] Screenshot failed: {exc}")


def main():
    obj = active_mesh_object()
    keys = obj.data.shape_keys.key_blocks
    basis = keys[0]
    basis_coords = [p.co.copy() for p in basis.data]
    basis_bounds = bounds(basis_coords)
    basis_diag = diag_from_bounds(basis_bounds)

    output_dir = Path(bpy.path.abspath("//")) / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir = output_dir / "screenshots"
    if TAKE_SCREENSHOTS:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "object": obj.name,
        "basis": basis.name,
        "basis_diag": basis_diag,
        "shape_keys": [],
    }
    facebridge_limits = {}

    reset_shape_keys(obj)
    screenshot(output_dir / "neutral.png")

    for key in keys[1:]:
        reset_shape_keys(obj)
        key.value = 1.0
        bpy.context.view_layer.update()

        shape_coords = [p.co.copy() for p in key.data]
        displacements = [
            vector_len(shape_coords[i] - basis_coords[i])
            for i in range(min(len(shape_coords), len(basis_coords)))
        ]
        max_disp_norm = (max(displacements) if displacements else 0.0) / basis_diag
        mean_disp_norm = (
            sum(displacements) / max(len(displacements), 1)
        ) / basis_diag
        growth = bbox_growth(basis_bounds, bounds(shape_coords))
        limit = recommended_limit(max_disp_norm, growth)
        flagged = limit < 99.5
        arkit_name = arkit_name_from_blender(key.name)

        if TAKE_SCREENSHOTS:
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in key.name)
            screenshot(screenshots_dir / f"{safe_name}.png")

        if flagged and APPLY_SLIDER_LIMITS:
            key.slider_max = min(key.slider_max, limit / 100.0)

        entry = {
            "blender_name": key.name,
            "arkit_name": arkit_name,
            "max_displacement_norm": round(max_disp_norm, 6),
            "mean_displacement_norm": round(mean_disp_norm, 6),
            "bbox_growth": round(growth, 6),
            "recommended_limit": round(limit, 2),
            "flagged": flagged,
        }
        report["shape_keys"].append(entry)

        if flagged and arkit_name:
            facebridge_limits[arkit_name] = {"limit": round(limit, 2)}

        print(
            f"[FaceBridge audit] {key.name}: limit={limit:.1f} "
            f"max={max_disp_norm:.3f} growth={growth:.3f}"
        )

    reset_shape_keys(obj)
    bpy.context.view_layer.update()

    with open(output_dir / "audit_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(output_dir / "facebridge_profile_limits.json", "w", encoding="utf-8") as fh:
        json.dump(facebridge_limits, fh, indent=2)
    with open(output_dir / "audit_done.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "status": "ok",
                "object": obj.name,
                "limits_count": len(facebridge_limits),
            },
            fh,
            indent=2,
        )

    print(f"[FaceBridge audit] Wrote {output_dir}")
    print("[FaceBridge audit] Merge facebridge_profile_limits.json into profiles/default_profile.json")

    if CLOSE_BLENDER_WHEN_DONE:
        bpy.ops.wm.quit_blender()


if __name__ == "__main__":
    main()
