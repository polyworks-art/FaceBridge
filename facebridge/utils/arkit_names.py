"""ARKit / iFacialMocap blendshape name definitions and mapping helpers.

iFacialMocap (and Apple ARKit) use a fixed set of 52 blendshape names.
MediaPipe's Face Landmarker produces 52 blendshape categories whose names
mostly match the ARKit names already (it is intentionally ARKit-compatible),
with one notable difference: MediaPipe includes a "_neutral" category that
ARKit does not, and MediaPipe does NOT produce a "tongueOut" value.

This module is the single source of truth for the names so the rest of the
app does not hard-code strings everywhere.
"""

# The canonical 52 ARKit-style blendshape names, in a stable order.
# This is the list Faceit / iFacialMocap expects.
ARKIT_BLENDSHAPES = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
]

# MediaPipe blendshape names that we deliberately ignore because they are not
# part of the ARKit set used by iFacialMocap / Faceit.
MEDIAPIPE_IGNORED = {"_neutral"}

# Names that exist in ARKit but that MediaPipe does NOT currently output.
# We still send these (as 0) so the payload always has the full 52 shapes.
# FUTURE IMPROVEMENT: drive tongueOut from a custom estimator if needed.
MEDIAPIPE_MISSING = {"tongueOut"}


def empty_blendshape_dict() -> dict[str, float]:
    """Return a dict of all 52 ARKit blendshapes initialised to 0.0."""
    return {name: 0.0 for name in ARKIT_BLENDSHAPES}
