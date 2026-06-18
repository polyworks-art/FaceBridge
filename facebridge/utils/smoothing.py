"""Per-blendshape smoothing.

Webcam-based blendshape estimation is noisy frame-to-frame, which shows up as
visible jitter in Blender. Two smoothers live here:

1) ExponentialSmoother - simple EMA (kept for reference / fallback).
2) OneEuroSmoother - the One Euro Filter (Casiez et al. 2012), the standard
   for interactive mocap. It is ADAPTIVE: it smooths hard when the signal is
   slow (kills resting jitter) and barely smooths when the signal moves fast
   (keeps latency low during expressions). This fixes the EMA trade-off where
   you had to choose between "calm" and "responsive".
"""

import math
import time

DEFAULT_SMOOTHING_FACTOR = 0.45

# One Euro defaults tuned for 0..100 blendshape signals at ~30 fps:
#   min_cutoff lower  -> calmer at rest (more jitter removed)
#   beta       higher -> snappier on fast motion (less lag)
# These two are the only knobs you normally touch. Defaults are deliberately
# calm/conservative; raise beta if it feels laggy.
DEFAULT_MIN_CUTOFF = 1.0
DEFAULT_BETA = 0.01
DEFAULT_D_CUTOFF = 1.0


class ExponentialSmoother:
    """Keeps the previous smoothed value for each blendshape name."""

    def __init__(self, factor: float = DEFAULT_SMOOTHING_FACTOR):
        # `factor` is intentionally a public attribute so the UI / code can
        # tweak it live. Keep it in [0.0, 1.0).
        self.factor = factor
        self._previous: dict[str, float] = {}

    def reset(self) -> None:
        """Forget all stored history (e.g. when tracking restarts)."""
        self._previous.clear()

    def smooth(self, values: dict[str, float]) -> dict[str, float]:
        """Return a new dict of smoothed values for the given raw values."""
        out: dict[str, float] = {}
        f = self.factor
        for name, value in values.items():
            prev = self._previous.get(name, value)
            smoothed = f * prev + (1.0 - f) * value
            self._previous[name] = smoothed
            out[name] = smoothed
        return out


def _alpha(t_e: float, cutoff: float) -> float:
    """One Euro smoothing factor for a given time step and cutoff (Hz)."""
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


class _OneEuroChannel:
    """One Euro Filter state for a single scalar signal."""

    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x_prev", "_dx_prev", "_t_prev")

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev = 0.0

    def filter(self, t: float, x: float) -> float:
        if self._x_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x
        t_e = t - self._t_prev
        if t_e <= 0.0:
            t_e = 1e-3
        # Filter the derivative, then use its magnitude to widen the cutoff.
        a_d = _alpha(t_e, self.d_cutoff)
        dx = (x - self._x_prev) / t_e
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(t_e, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class OneEuroSmoother:
    """One Euro Filter applied per blendshape name.

    Drop-in replacement for ExponentialSmoother: same smooth()/reset() API.
    Tune `min_cutoff` (calm at rest) and `beta` (snappy on motion) live.
    """

    def __init__(
        self,
        min_cutoff: float = DEFAULT_MIN_CUTOFF,
        beta: float = DEFAULT_BETA,
        d_cutoff: float = DEFAULT_D_CUTOFF,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._channels: dict[str, _OneEuroChannel] = {}

    def reset(self) -> None:
        self._channels.clear()

    def smooth(self, values: dict[str, float]) -> dict[str, float]:
        t = time.monotonic()
        out: dict[str, float] = {}
        for name, value in values.items():
            ch = self._channels.get(name)
            if ch is None:
                ch = _OneEuroChannel(self.min_cutoff, self.beta, self.d_cutoff)
                self._channels[name] = ch
            else:
                # Keep live-tunable params in sync.
                ch.min_cutoff = self.min_cutoff
                ch.beta = self.beta
            out[name] = ch.filter(t, value)
        return out
