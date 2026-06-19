"""Per-shape adaptive range normalization (a kind of AGC for blendshapes).

Webcam tracking conditions drift during a session (lighting, head distance,
posture), so a single static calibration neutral/max slowly becomes wrong:

  * the resting value creeps up   -> shapes show activity while you're neutral
  * the real max sits below the calibrated max -> full expressions under-reach
  * the real max sits above it     -> expressions slam to 100% and look carved

This layer tracks, per shape, a slowly adapting neutral floor and a slowly
decaying observed peak, and hands the mapper an *effective* (neutral, max) to
remap against instead of the static calibration values.

The calibration profile stays the anchor, with two safety rails:

  * the effective span can never collapse below a fraction of the calibrated
    span (so an unused shape can't amplify rest noise up to 100%), and
  * the neutral can only drift a bounded distance away from the calibrated
    neutral (so it can't slowly learn an expression as "rest").

It is deliberately conservative, fully resettable, and an optional layer the
mapper switches on via ``adaptive_enabled``. Blink shapes are intentionally not
fed through it (they use their own decisive curve and baseline logic).
"""

from __future__ import annotations

# How readily the neutral follows the resting value. Only applied while the
# shape is near rest (see REST_ACTIVITY), so it corrects creep without chasing
# brief lulls between expressions.
NEUTRAL_ALPHA = 0.03
# Only adapt the neutral while the value sits in the lower part of the
# *calibrated* span (i.e. the shape really looks at rest). Gating against the
# fixed calibrated span — not the live, shrinking span — avoids a feedback loop
# where a steady low-level creep keeps reading as "activity" and never gets
# absorbed. Keeps real expressions from being learned as neutral.
REST_ACTIVITY = 0.30
# The neutral may stray at most this * calibrated span from the calibrated
# neutral in either direction.
DRIFT_MARGIN = 0.5

# Effective span floor as a fraction of the calibrated span. This is the main
# guard against over-amplifying noise on shapes that are barely used.
MIN_SPAN_FACTOR = 0.55
# Absolute span floor so a near-zero calibrated span can't divide by ~0.
ABS_MIN_SPAN = 0.04

# Peak rises fairly quickly to capture a new high, then decays slowly back
# toward the floor so the learned range reflects sustained behaviour, not a
# single spike.
PEAK_RISE = 0.10
PEAK_FALL = 0.004


class AdaptiveNormalizer:
    """Tracks a drift-corrected neutral and a decaying peak per shape."""

    def __init__(self) -> None:
        # name -> {"neutral": float, "peak": float}
        self._state: dict[str, dict[str, float]] = {}

    def reset(self) -> None:
        self._state.clear()

    def forget(self, name: str) -> None:
        self._state.pop(name, None)

    def update(
        self,
        name: str,
        raw: float,
        cal_neutral: float,
        cal_max: float,
    ) -> tuple[float, float]:
        """Advance the estimator one frame and return effective (neutral, max).

        ``raw`` is the current raw blendshape value (0..1). The returned values
        are meant to replace the static neutral/max in the mapper's remap step.
        """
        cal_span = max(cal_max - cal_neutral, ABS_MIN_SPAN)
        min_span = max(MIN_SPAN_FACTOR * cal_span, ABS_MIN_SPAN)

        st = self._state.get(name)
        if st is None:
            st = {"neutral": cal_neutral, "peak": cal_neutral + cal_span}
            self._state[name] = st

        neutral = st["neutral"]
        peak = st["peak"]

        # 1) Drift correction: nudge the neutral toward the resting value, but
        #    only while the shape looks at rest (measured against the fixed
        #    calibrated span), and never beyond a bounded window around the
        #    calibrated neutral.
        rest_activity = (raw - neutral) / cal_span
        if rest_activity < REST_ACTIVITY:
            neutral += NEUTRAL_ALPHA * (raw - neutral)
            lo = cal_neutral - DRIFT_MARGIN * cal_span
            hi = cal_neutral + DRIFT_MARGIN * cal_span
            neutral = lo if neutral < lo else hi if neutral > hi else neutral

        # 2) Peak tracking: rise to genuine new highs, decay slowly toward the
        #    min-span floor. This both compresses over-driving shapes (peak >
        #    cal_max) and re-expands under-reaching ones (peak < cal_max).
        floor = neutral + min_span
        target = raw if raw > floor else floor
        alpha = PEAK_RISE if target > peak else PEAK_FALL
        peak += alpha * (target - peak)
        if peak < floor:
            peak = floor

        st["neutral"] = neutral
        st["peak"] = peak
        return neutral, peak
