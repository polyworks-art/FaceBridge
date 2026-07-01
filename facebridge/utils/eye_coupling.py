"""Helpers for coupling left/right eye output channels."""

from __future__ import annotations


EYE_PAIR_BASES = (
    "eyeBlink",
    "eyeLookDown",
    "eyeLookUp",
    "eyeSquint",
    "eyeWide",
)

HORIZONTAL_GAZE_PAIRS = (
    ("eyeLookInLeft", "eyeLookOutRight"),
    ("eyeLookOutLeft", "eyeLookInRight"),
)


def average_eye_pairs(values: dict[str, float]) -> dict[str, float]:
    """Return values with matching eye channels set to their mean.

    Tracking and calibration can still use both sides independently. This only
    couples the final output channels so Faceit receives matching movement for
    both eyes.

    Horizontal gaze is coupled as conjugate movement: left-eye inward movement
    matches right-eye outward movement, and vice versa. Averaging
    ``eyeLookInLeft`` with ``eyeLookInRight`` would drive both eyes inward at
    once and make the character look cross-eyed.
    """
    out = dict(values)
    for base in EYE_PAIR_BASES:
        left = f"{base}Left"
        right = f"{base}Right"
        if left not in out or right not in out:
            continue
        mean = (float(out[left]) + float(out[right])) * 0.5
        out[left] = mean
        out[right] = mean
    for left, right in HORIZONTAL_GAZE_PAIRS:
        if left not in out or right not in out:
            continue
        mean = (float(out[left]) + float(out[right])) * 0.5
        out[left] = mean
        out[right] = mean
    return out
