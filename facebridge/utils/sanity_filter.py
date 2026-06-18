"""Plausibility filter for outgoing ARKit blendshape values.

This is a lightweight real-time guard between calibration and Faceit. It is not
ML, but it behaves like a small "common sense" layer: clamp ranges, reduce
mutually impossible combinations, and prevent one-frame spikes from hammering a
rig with implausible values.
"""

from __future__ import annotations

from utils.arkit_names import ARKIT_BLENDSHAPES


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return lo if value < lo else hi if value > hi else value


class ExpressionSanityFilter:
    """Stateful real-time plausibility filter for 0..100 blendshape values."""

    def __init__(self):
        self._prev: dict[str, float] = {}

    def reset(self) -> None:
        self._prev.clear()

    def apply(self, values: dict[str, float]) -> dict[str, float]:
        out = {name: _clamp(values.get(name, 0.0)) for name in ARKIT_BLENDSHAPES}
        self._suppress_opposites(out)
        self._suppress_combo_artifacts(out)
        out = self._limit_spikes(out)
        self._prev = dict(out)
        return out

    def _suppress_opposites(self, out: dict[str, float]) -> None:
        for side in ("Left", "Right"):
            self._keep_dominant_pair(out, f"eyeLookUp{side}", f"eyeLookDown{side}")
            self._keep_dominant_pair(out, f"eyeLookIn{side}", f"eyeLookOut{side}")
            self._keep_dominant_pair(out, f"mouthSmile{side}", f"mouthFrown{side}")

            blink = out.get(f"eyeBlink{side}", 0.0)
            if blink > 20.0:
                factor = 1.0 - min(blink / 100.0, 1.0)
                out[f"eyeWide{side}"] *= factor

        self._keep_dominant_pair(out, "jawLeft", "jawRight")
        self._keep_dominant_pair(out, "mouthLeft", "mouthRight")

    @staticmethod
    def _keep_dominant_pair(out: dict[str, float], a: str, b: str) -> None:
        av = out.get(a, 0.0)
        bv = out.get(b, 0.0)
        if av <= 0.0 or bv <= 0.0:
            return
        if av >= bv:
            out[b] *= 1.0 - min(av / 100.0, 1.0)
        else:
            out[a] *= 1.0 - min(bv / 100.0, 1.0)

    def _suppress_combo_artifacts(self, out: dict[str, float]) -> None:
        jaw = out.get("jawOpen", 0.0)
        if jaw > 15.0:
            jaw_factor = min(jaw / 100.0, 1.0)
            for shape in ("mouthClose", "mouthPressLeft", "mouthPressRight"):
                out[shape] *= 1.0 - jaw_factor

        smile = max(out.get("mouthSmileLeft", 0.0), out.get("mouthSmileRight", 0.0))
        pucker = max(out.get("mouthPucker", 0.0), out.get("mouthFunnel", 0.0))
        if smile > 10.0 and pucker > 10.0:
            if smile >= pucker:
                factor = 1.0 - min(smile / 100.0, 1.0)
                out["mouthPucker"] *= factor
                out["mouthFunnel"] *= factor
            else:
                factor = 1.0 - min(pucker / 100.0, 1.0)
                out["mouthSmileLeft"] *= factor
                out["mouthSmileRight"] *= factor

        self._limit_pair_imbalance(out, "mouthSmileLeft", "mouthSmileRight", 35.0)
        self._limit_pair_imbalance(out, "eyeWideLeft", "eyeWideRight", 45.0)

    @staticmethod
    def _limit_pair_imbalance(
        out: dict[str, float],
        left: str,
        right: str,
        max_gap: float,
    ) -> None:
        lv = out.get(left, 0.0)
        rv = out.get(right, 0.0)
        if abs(lv - rv) <= max_gap:
            return
        if lv > rv:
            out[left] = rv + max_gap
        else:
            out[right] = lv + max_gap

    def _limit_spikes(self, out: dict[str, float]) -> dict[str, float]:
        if not self._prev:
            return out

        limited: dict[str, float] = {}
        for name in ARKIT_BLENDSHAPES:
            value = out[name]
            prev = self._prev.get(name, value)
            max_delta = self._max_frame_delta(name)
            limited[name] = _clamp(value, prev - max_delta, prev + max_delta)
        return limited

    @staticmethod
    def _max_frame_delta(name: str) -> float:
        if name.startswith("eyeBlink"):
            return 55.0
        if name.startswith("eyeLook"):
            return 24.0
        if name.startswith("jaw"):
            return 24.0
        if name.startswith("mouth"):
            return 18.0
        if name.startswith("brow"):
            return 16.0
        return 14.0
