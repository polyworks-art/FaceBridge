"""Calibration profile + per-shape value remapping.

The CalibrationMapper turns raw MediaPipe blendshape values (0..1) into the
final 0..100 values sent to Faceit, using a per-shape calibration profile that
captures each user's neutral face and expression ranges. This makes webcam
tracking feel far more stable and expressive without physical markers.

Pipeline per shape (see `apply`):
    raw -> neutral/max remap -> deadzone -> gamma -> gain -> clamp
        -> per-shape attack/release smoothing -> *100
Then cross-shape conflict corrections run on the final 0..100 values.

Profiles are plain JSON so they're easy to inspect and hand-edit:
    profiles/default_profile.json
"""

from __future__ import annotations

import json
import os

from utils.adaptive_range import AdaptiveNormalizer
from utils.arkit_names import ARKIT_BLENDSHAPES

# Per-shape settings and their safe fallback defaults. A freshly created
# profile uses these for every shape; calibration fills in neutral/max.
DEFAULT_SETTINGS: dict[str, float] = {
    "neutral": 0.0,
    "max": 1.0,
    "gain": 1.0,
    "deadzone": 0.02,
    "smoothing": 0.3,
    "attack": 0.6,    # alpha when value is rising (higher = snappier)
    "release": 0.35,  # alpha when value is falling (lower = smoother)
    "curve_gamma": 1.0,
    "limit": 100.0,   # final outgoing cap in 0..100
    "disabled": 0.0,  # 1.0 forces the outgoing value to zero
}

# Blinks need to be decisive (no constant half-blink), so they get a stronger
# threshold curve and fast attack/release. These override the defaults.
BLINK_SHAPES = {"eyeBlinkLeft", "eyeBlinkRight"}
BLINK_SETTINGS: dict[str, float] = {
    "deadzone": 0.0,
    "attack": 0.9,
    "release": 0.9,
    "curve_gamma": 1.0,
}

# Hard output caps for shapes that tend to overdrive Faceit rigs. These run
# after calibration, so users can still tune the profile without accidentally
# producing destructive 100% mouth poses on a stylised character.
OUTPUT_LIMITS: dict[str, float] = {
    "mouthSmileLeft": 55.0,
    "mouthSmileRight": 55.0,
    "mouthDimpleLeft": 35.0,
    "mouthDimpleRight": 35.0,
    "cheekSquintLeft": 35.0,
    "cheekSquintRight": 35.0,
    "mouthStretchLeft": 35.0,
    "mouthStretchRight": 35.0,
}

# Which shapes each calibration step should capture a peak ("max") for.
# The Neutral step captures the median of ALL shapes for "neutral".
EXPRESSION_GROUPS: dict[str, list[str]] = {
    "Open Mouth": [
        "jawOpen", "mouthFunnel", "mouthClose",
        "mouthLowerDownLeft", "mouthLowerDownRight",
    ],
    "Show Teeth": [
        "mouthUpperUpLeft", "mouthUpperUpRight",
        "mouthLowerDownLeft", "mouthLowerDownRight",
        "mouthRollUpper", "mouthRollLower",
    ],
    "Smile": [
        "mouthSmileLeft", "mouthSmileRight",
        "cheekSquintLeft", "cheekSquintRight",
        "mouthDimpleLeft", "mouthDimpleRight",
    ],
    "Frown": [
        "mouthFrownLeft", "mouthFrownRight",
        "browDownLeft", "browDownRight",
    ],
    "Raise Brows": [
        "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
        "eyeWideLeft", "eyeWideRight",
    ],
    "Blink Left": ["eyeBlinkLeft"],
    "Blink Right": ["eyeBlinkRight"],
    "Squint": [
        "eyeSquintLeft", "eyeSquintRight",
        "cheekSquintLeft", "cheekSquintRight",
    ],
    "Puff Cheeks": ["cheekPuff"],
    "Pucker / Kiss Mouth": [
        "mouthPucker", "mouthFunnel",
        "mouthPressLeft", "mouthPressRight",
    ],
    "Left View": [
        "jawLeft", "mouthLeft",
        "eyeLookOutLeft", "eyeLookInRight",
    ],
    "Right View": [
        "jawRight", "mouthRight",
        "eyeLookInLeft", "eyeLookOutRight",
    ],
}


def default_profile_path() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "profiles", "default_profile.json")


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def make_default_profile() -> dict[str, dict[str, float]]:
    """A full profile with safe fallback values for every ARKit shape."""
    profile: dict[str, dict[str, float]] = {}
    for name in ARKIT_BLENDSHAPES:
        settings = dict(DEFAULT_SETTINGS)
        if name in BLINK_SHAPES:
            settings.update(BLINK_SETTINGS)
        profile[name] = settings
    return profile


class CalibrationMapper:
    """Loads a profile and maps raw blendshapes (0..1) to Faceit 0..100."""

    def __init__(self):
        self.profile: dict[str, dict[str, float]] = make_default_profile()
        # Live global controls (driven by the UI sliders).
        self.global_gain = 1.0          # expression strength multiplier
        self.smoothing_strength = 0.0   # 0..~0.85, extra global smoothing
        # Optional adaptive range layer: corrects neutral drift and rescales the
        # span live so expressions neither overdrive nor under-reach. Off by
        # default so it can be A/B tested against the static calibration.
        self.adaptive_enabled = False
        self.adaptive = AdaptiveNormalizer()
        # Per-shape smoothing state (previous normalised 0..1 value).
        self._state: dict[str, float] = {}

    # ------------------------------------------------------------- profile I/O
    def ensure_default(self, path: str | None = None) -> str:
        """Create the default profile file on disk if it doesn't exist."""
        path = path or default_profile_path()
        if not os.path.isfile(path):
            self.profile = make_default_profile()
            self.save(path)
        return path

    def load(self, path: str | None = None) -> None:
        path = path or default_profile_path()
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # Merge onto a full default so missing shapes/keys stay valid.
        profile = make_default_profile()
        for name, settings in data.items():
            if name in profile and isinstance(settings, dict):
                profile[name].update(
                    {k: float(v) for k, v in settings.items()
                     if k in DEFAULT_SETTINGS}
                )
        self.profile = profile
        self._state.clear()
        self.adaptive.reset()

    def save(self, path: str | None = None) -> None:
        path = path or default_profile_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.profile, fh, indent=2)

    def reset(self) -> None:
        """Reset the whole profile to safe defaults (does not write to disk)."""
        self.profile = make_default_profile()
        self._state.clear()
        self.adaptive.reset()

    def reset_state(self) -> None:
        """Clear only the per-shape smoothing history (keeps the profile)."""
        self._state.clear()
        self.adaptive.reset()

    # ----------------------------------------------------- calibration setters
    def set_neutral(self, neutral_per_shape: dict[str, float]) -> None:
        for name, value in neutral_per_shape.items():
            if name in self.profile:
                self.profile[name]["neutral"] = float(value)

    def set_max(self, max_per_shape: dict[str, float]) -> None:
        for name, value in max_per_shape.items():
            if name in self.profile:
                n = self.profile[name]["neutral"]
                # Keep a sane gap so the remap never divides by ~0.
                self.profile[name]["max"] = max(float(value), n + 0.05)

    # ------------------------------------------------------------------- apply
    def apply(self, raw: dict[str, float], smooth: bool = True) -> dict[str, float]:
        """Map raw blendshapes (0..1) to calibrated Faceit values (0..100).

        ``smooth`` toggles the per-shape attack/release temporal smoothing. The
        live capture loop keeps it on; the offline take processor turns it off
        because lookahead smoothing already handles the time axis (re-applying
        the causal EMA there would just add lag back).
        """
        out: dict[str, float] = {}
        for name in ARKIT_BLENDSHAPES:
            s = self.profile.get(name, DEFAULT_SETTINGS)
            raw_v = raw.get(name, 0.0)

            # 1) Remap neutral..max -> 0..1. The adaptive layer (when enabled)
            #    replaces the static calibration neutral/max with live-tracked
            #    values; blinks keep their static range and decisive curve.
            if self.adaptive_enabled and name not in BLINK_SHAPES:
                neutral, max_v = self.adaptive.update(
                    name, raw_v, s["neutral"], s["max"]
                )
            else:
                neutral, max_v = s["neutral"], s["max"]
            span = max_v - neutral
            if span < 0.001:
                span = 0.001
            n = _clamp01((raw_v - neutral) / span)

            if name in BLINK_SHAPES:
                # 2b) Decisive blink curve instead of deadzone/gamma.
                n = _blink_curve(n)
            else:
                # 2) Deadzone, then re-expand the remaining range to 0..1.
                dz = s["deadzone"]
                if n < dz:
                    n = 0.0
                elif dz < 1.0:
                    n = (n - dz) / (1.0 - dz)
                # 3) Gamma curve.
                gamma = s["curve_gamma"]
                if gamma != 1.0 and n > 0.0:
                    n = n ** gamma

            # 4) Gain (per-shape * global) and clamp.
            n = _clamp01(n * s["gain"] * self.global_gain)

            # 5) Per-shape attack/release smoothing (asymmetric EMA).
            if smooth:
                n = self._smooth(name, s, n)

            out[name] = n * 100.0

        self._apply_output_limits(out)
        self._apply_conflicts(out)
        self._apply_disabled_overrides(out)
        return out

    def _smooth(self, name: str, s: dict[str, float], value: float) -> float:
        prev = self._state.get(name, value)
        alpha = s["attack"] if value >= prev else s["release"]
        # Global smoothing slider drags alpha down (more smoothing).
        alpha *= (1.0 - self.smoothing_strength)
        if alpha < 0.03:
            alpha = 0.03
        smoothed = prev + alpha * (value - prev)
        self._state[name] = smoothed
        return smoothed

    def _apply_output_limits(self, out: dict[str, float]) -> None:
        """Keep known overactive shapes inside a rig-friendly range."""
        for name, value in list(out.items()):
            profile_limit = self.profile.get(name, DEFAULT_SETTINGS).get("limit", 100.0)
            hard_limit = OUTPUT_LIMITS.get(name, 100.0)
            limit = max(0.0, min(float(profile_limit), hard_limit, 100.0))
            if value > limit:
                out[name] = limit

    def set_shape_disabled(self, name: str, disabled: bool) -> None:
        if name not in self.profile:
            return
        self.profile[name]["disabled"] = 1.0 if disabled else 0.0
        self._state.pop(name, None)
        self.adaptive.forget(name)

    def is_shape_disabled(self, name: str) -> bool:
        return bool(self.profile.get(name, {}).get("disabled", 0.0) >= 0.5)

    def disabled_shapes(self) -> list[str]:
        return [
            name for name in ARKIT_BLENDSHAPES
            if self.is_shape_disabled(name)
        ]

    def _apply_disabled_overrides(self, out: dict[str, float]) -> None:
        for name in self.disabled_shapes():
            if name in out:
                out[name] = 0.0

    @staticmethod
    def _apply_conflicts(out: dict[str, float]) -> None:
        """Cross-shape corrections to avoid impossible combinations."""
        jaw = out.get("jawOpen", 0.0)
        if jaw > 0.0 and "mouthClose" in out:
            out["mouthClose"] *= (1.0 - jaw / 100.0)

        for side in ("Left", "Right"):
            smile = out.get(f"mouthSmile{side}", 0.0)
            frown = out.get(f"mouthFrown{side}", 0.0)
            smile_factor = smile / 100.0

            # A strong smile in MediaPipe often arrives with dimple, cheek
            # squint, stretch, press, funnel or pucker. On many Faceit rigs the
            # combination creates a carved, Joker-like mouth, so only smile gets
            # to dominate that expression family.
            for shape in (
                f"mouthDimple{side}",
                f"mouthStretch{side}",
                f"mouthPress{side}",
            ):
                if smile > 0.0 and shape in out:
                    out[shape] *= (1.0 - 0.75 * smile_factor)

            cheek = f"cheekSquint{side}"
            if smile > 0.0 and cheek in out:
                out[cheek] *= (1.0 - 0.55 * smile_factor)

            if smile > frown:
                out[f"mouthFrown{side}"] = frown * (1.0 - smile / 100.0)
            elif frown > smile:
                out[f"mouthSmile{side}"] = smile * (1.0 - frown / 100.0)

            blink = out.get(f"eyeBlink{side}", 0.0)
            if blink > 0.0 and f"eyeWide{side}" in out:
                out[f"eyeWide{side}"] *= (1.0 - blink / 100.0)

        smile_total = max(out.get("mouthSmileLeft", 0.0), out.get("mouthSmileRight", 0.0))
        if smile_total > 0.0:
            smile_factor = smile_total / 100.0
            for shape in ("mouthFunnel", "mouthPucker", "mouthClose"):
                if shape in out:
                    out[shape] *= (1.0 - 0.8 * smile_factor)


def _blink_curve(n: float) -> float:
    """Stronger threshold for blinks: <0.25 -> 0, >0.75 -> ~1, smooth between."""
    if n < 0.25:
        return 0.0
    if n > 0.75:
        return 1.0
    t = (n - 0.25) / 0.5
    # smoothstep for a soft but decisive transition
    return t * t * (3.0 - 2.0 * t)
