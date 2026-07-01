"""Offline cleanup pass for recorded takes.

Live tracking has to be causal: it can only smooth using past frames, which
forces a trade-off between lag and jitter. A recorded take has no such limit, so
this pass uses the *whole* signal (past and future) to clean it far harder than
live ever could, without adding latency:

  1. Hampel despike   — replace single-frame outliers with the local median
                        (uses neighbours on both sides), removing spikes before
                        they can bias the smoother.
  2. Savitzky-Golay   — zero-phase smoothing that kills noise while preserving
                        expression peaks (a centred polynomial fit, so unlike an
                        EMA it introduces no lag and doesn't round off peaks).
  3. Blink rebuild    — snap detected blinks to clean full-closure pulses and
                        suppress partial/noise blinks between them.

The cleaned raw channels are then mapped through the calibration profile in
*static* mode (no causal attack/release smoothing — the lookahead pass already
owns the time axis). The result is a list of final 0..100 frames ready to be
replayed to Faceit at the original timing.

Implementation is numpy-only (no SciPy dependency).
"""

from __future__ import annotations

import numpy as np

from utils.arkit_names import ARKIT_BLENDSHAPES
from utils.calibration_mapper import BLINK_SHAPES
from utils.eye_coupling import average_eye_pairs


# ----------------------------------------------------------------- math helpers
def _odd(n: int) -> int:
    n = int(round(n))
    if n < 3:
        return 3
    return n if n % 2 == 1 else n + 1


def _savgol_coeffs(window: int, polyorder: int) -> np.ndarray:
    """Smoothing (value-at-centre) Savitzky-Golay coefficients."""
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    # Vandermonde of the local polynomial basis; the centre-value smoothing
    # weights are the first row of its pseudo-inverse.
    a = np.vander(x, polyorder + 1, increasing=True)
    return np.linalg.pinv(a)[0]


def _savgol_filter(y: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    n = len(y)
    if n < 3:
        return y.copy()
    window = _odd(min(window, n if n % 2 == 1 else n - 1))
    if window <= polyorder:
        return y.copy()
    coeffs = _savgol_coeffs(window, polyorder)  # symmetric for value smoothing
    half = window // 2
    padded = np.pad(y, half, mode="reflect")
    return np.convolve(padded, coeffs, mode="valid")


def _hampel(
    y: np.ndarray,
    window: int,
    n_sigma: float = 3.0,
    mad_floor: float = 0.03,
) -> np.ndarray:
    n = len(y)
    if n < 3:
        return y.copy()
    window = _odd(min(window, n if n % 2 == 1 else n - 1))
    half = window // 2
    padded = np.pad(y, half, mode="reflect")
    out = y.copy()
    for i in range(n):
        seg = padded[i:i + window]
        med = np.median(seg)
        mad = np.median(np.abs(seg - med))
        # Floor the scale: on a flat signal MAD collapses to 0, which would make
        # a lone spike undetectable. The floor sets a minimum jump (~n_sigma *
        # mad_floor in 0..1 units) that still counts as an outlier.
        sigma = max(1.4826 * mad, mad_floor)
        if abs(y[i] - med) > n_sigma * sigma:
            out[i] = med
    return out


def _reconstruct_blinks(
    y: np.ndarray,
    on: float = 0.20,
    full: float = 0.40,
) -> np.ndarray:
    """Rebuild blinks as clean full-closure pulses; suppress partials/noise.

    A real blink crosses `full`; it is rescaled so its peak reaches 1.0 (people
    fully close their eyes), keeping the smooth envelope. Anything that only
    reaches between `on` and `full` is treated as noise and zeroed, which kills
    the constant half-blink flicker webcams produce.
    """
    n = len(y)
    out = np.zeros(n)
    i = 0
    while i < n:
        if y[i] <= on:
            i += 1
            continue
        j = i
        while j < n and y[j] > on:
            j += 1
        seg = y[i:j]
        peak = float(seg.max())
        if peak >= full and peak > 0.0:
            out[i:j] = np.clip(seg / peak, 0.0, 1.0)
        i = j
    return out


# ----------------------------------------------------------------- public entry
def estimate_fps(frames: list[dict]) -> float:
    if len(frames) < 2:
        return 30.0
    duration = float(frames[-1]["t"]) - float(frames[0]["t"])
    if duration <= 0.0:
        return 30.0
    return (len(frames) - 1) / duration


def process_take(
    frames: list[dict],
    mapper,
    smooth_strength: float = 1.0,
) -> list[dict]:
    """Clean a raw take and map it to final 0..100 frames.

    `frames` are raw take frames ({"t", "bs", "hr", "ht"}); `mapper` is the
    app's CalibrationMapper. `smooth_strength` scales the lookahead smoothing
    window applied to every (non-blink) channel: 1.0 = the ~150 ms default,
    2.0 = twice as smooth, etc. 0 disables smoothing (despike only). Returns
    frames as {"t", "values", "hr", "ht"}.
    """
    if not frames:
        return []

    fps = estimate_fps(frames)
    # Base ~150 ms window, scaled by the requested smoothing strength.
    smooth_win = _odd(max(5, round(fps * 0.15 * max(0.0, smooth_strength))))
    spike_win = _odd(max(5, round(fps * 0.12)))

    # Per-channel cleanup on the raw 0..1 signals.
    cleaned_channels: dict[str, np.ndarray] = {}
    for name in ARKIT_BLENDSHAPES:
        y = np.array([float(f["bs"].get(name, 0.0)) for f in frames], dtype=float)
        y = _hampel(y, spike_win)
        if name in BLINK_SHAPES:
            y = _reconstruct_blinks(y)
        elif smooth_strength > 0.0:
            y = _savgol_filter(y, smooth_win, polyorder=2)
        cleaned_channels[name] = np.clip(y, 0.0, 1.0)

    # Map each frame statically: no causal smoothing, no adaptive range (both
    # are live-only concerns; the cleanup already produced a stable signal).
    prev_adaptive = mapper.adaptive_enabled
    mapper.adaptive_enabled = False
    try:
        out_frames: list[dict] = []
        for idx, f in enumerate(frames):
            raw = {name: float(cleaned_channels[name][idx]) for name in ARKIT_BLENDSHAPES}
            values = mapper.apply(raw, smooth=False)
            out_frames.append({
                "t": float(f["t"]),
                "values": average_eye_pairs(values),
                "hr": f.get("hr", [0.0, 0.0, 0.0]),
                "ht": f.get("ht", [0.0, 0.0, 0.0]),
            })
    finally:
        mapper.adaptive_enabled = prev_adaptive
    return out_frames
