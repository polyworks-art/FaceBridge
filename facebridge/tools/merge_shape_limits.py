"""Merge Blender shape-key audit limits into a FaceBridge profile.

Usage from the repository root:

    python facebridge/tools/merge_shape_limits.py path/to/facebridge_profile_limits.json

By default it updates facebridge/profiles/default_profile.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def default_profile_path() -> Path:
    return Path(__file__).resolve().parents[1] / "profiles" / "default_profile.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("limits_json", type=Path)
    parser.add_argument("--profile", type=Path, default=default_profile_path())
    args = parser.parse_args()

    with open(args.limits_json, "r", encoding="utf-8") as fh:
        limits = json.load(fh)
    with open(args.profile, "r", encoding="utf-8") as fh:
        profile = json.load(fh)

    changed = 0
    for name, settings in limits.items():
        if name not in profile or not isinstance(settings, dict):
            continue
        if "limit" not in settings:
            continue
        profile[name]["limit"] = float(settings["limit"])
        changed += 1

    with open(args.profile, "w", encoding="utf-8") as fh:
        json.dump(profile, fh, indent=2)

    print(f"Merged {changed} shape limits into {args.profile}")


if __name__ == "__main__":
    main()
