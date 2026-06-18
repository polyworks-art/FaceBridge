"""iFacialMocap-compatible UDP sender.

This is the COMPATIBILITY LAYER between FaceBridge and Blender Faceit.

Faceit's "Live Recorder" with App = iFacialMocap listens for UDP packets on a
port (default 49983). iFacialMocap (the iPhone app) broadcasts a single ASCII
string per frame. The exact string format is not officially documented, so the
format below is based on the widely-used community format and MAY NEED TUNING
to make Faceit happy.

==> If Faceit receives the connection but values look wrong, EDIT
==> `build_ifacialmocap_payload` below. That single function is the only place
==> the wire format lives.

Observed iFacialMocap string format (community / reverse-engineered):

    name1-value1|name2-value2|...|=head#rx,ry,rz,px,py,pz|rightEye#rx,ry,rz|leftEye#rx,ry,rz|

Where:
  * blendshape values are INTEGERS 0..100
  * head is rotation (degrees) + position (cm)
  * rightEye / leftEye are rotation (degrees)
"""

from __future__ import annotations

import socket

# Neutral pose used when no head data is supplied (e.g. the test sweep).
PLACEHOLDER_HEAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # rx, ry, rz, px, py, pz
PLACEHOLDER_EYE = (0.0, 0.0, 0.0)                   # rx, ry, rz

# --- Head rotation compatibility tuning (EDIT HERE if head moves wrong way) ---
# MediaPipe gives (pitch, yaw, roll) in degrees. Faceit's head block is
# rx,ry,rz. These let you remap/flip axes without touching the math:
#   HEAD_ROTATION_SIGN  flips a given axis (e.g. mirror yaw)
#   HEAD_ROTATION_ORDER reorders (pitch,yaw,roll) -> (rx,ry,rz)
HEAD_ROTATION_SIGN = (1.0, -1.0, -1.0)   # yaw+roll flipped so it mirrors the user
HEAD_ROTATION_ORDER = (0, 1, 2)          # identity: rx=pitch, ry=yaw, rz=roll
# Head translation is usually small/optional; scale it down and it can be
# flipped here too. Set to 0.0 to disable head position entirely.
HEAD_TRANSLATION_SCALE = (0.0, 0.0, 0.0)


def _map_head_rotation(rotation_deg):
    """Apply the tunable sign/axis remap to a (pitch, yaw, roll) tuple."""
    reordered = [rotation_deg[HEAD_ROTATION_ORDER[i]] for i in range(3)]
    return tuple(reordered[i] * HEAD_ROTATION_SIGN[i] for i in range(3))


def _clamp_0_100(value: float) -> int:
    """Clamp to 0..100 and return as an int (iFacialMocap uses integers)."""
    if value < 0.0:
        value = 0.0
    elif value > 100.0:
        value = 100.0
    return int(round(value))


# ARKit names that iFacialMocap/Faceit keep in camelCase instead of "_L"/"_R".
# Verified against Faceit's reference list (core/arkit_shapes.py FACECAP):
# almost everything is "_L"/"_R", BUT these four directional shapes stay as the
# plain ARKit name. Sending "jaw_L" makes Faceit's shape_reference.index() throw
# and the ENTIRE frame is dropped -> nothing moves.
_KEEP_CAMELCASE = {"jawLeft", "jawRight", "mouthLeft", "mouthRight"}


def arkit_to_ifm_name(name: str) -> str:
    """Translate an ARKit blendshape name to the exact name Faceit expects.

    Rules (matching Faceit's FACECAP reference list):
        mouthSmileRight -> mouthSmile_R
        eyeLookOutLeft  -> eyeLookOut_L
        browDownLeft    -> browDown_L
    EXCEPT the four directional shapes which stay camelCase:
        jawLeft, jawRight, mouthLeft, mouthRight  (NOT jaw_L / mouth_L)
    Names without a side (jawOpen, browInnerUp, mouthClose, tongueOut, cheekPuff)
    are sent unchanged.

    Every name we emit MUST exist in Faceit's list or the whole packet is
    rejected, so this mapping is exact, not best-effort.
    """
    if name in _KEEP_CAMELCASE:
        return name
    if name.endswith("Left"):
        return name[:-4] + "_L"
    if name.endswith("Right"):
        return name[:-5] + "_R"
    return name


def build_ifacialmocap_payload(
    blendshapes: dict[str, float],
    head_rotation: tuple[float, float, float] | None = None,
    head_translation: tuple[float, float, float] | None = None,
) -> str:
    """Build the iFacialMocap UDP payload string.

    ===================================================================
    THIS IS THE FACEIT / iFACIALMOCAP COMPATIBILITY LAYER.
    If Faceit misbehaves, tweak the formatting HERE and nowhere else.
    ===================================================================

    `blendshapes` MUST contain exactly the 52 ARKit shapes (values already in
    the 0..100 range; we clamp defensively).

    The layout below matches Faceit's ACTUAL installed parser
    (mocap/decode_ifacialmocap.py, superhive build):

        data = packet.split('|')
        input_shapes = {s.split('-')[0]: float(s.split('-')[1])/100
                        for s in data[:54]}     # FIRST 54 must be "name-value"
        # shapes looked up BY NAME via input_shapes.get(name, 0)
        head     = data[54].split('#')[1]...    # index 54
        leftEye  = data[55].split('#')[1]...    # index 55
        rightEye = data[56].split('#')[1]...    # index 56

    CRITICAL: every one of the first 54 segments must contain a "-", or
    `s.split('-')[1]` raises IndexError and the receiver thread DIES (its
    try/except only catches ValueError/KeyError). So we emit our 52 shapes plus
    2 padding "name-value" segments (ignored by Faceit's .get(name, 0)), which
    also pushes the head block to the required index 54.
    """
    # 1) 52 real blendshape pairs "ifmName-value", names translated.
    parts = []
    for name, value in blendshapes.items():
        parts.append(f"{arkit_to_ifm_name(name)}-{_clamp_0_100(value)}")

    # 2) Pad to exactly 54 "name-value" segments (indices 0..53). The padding
    #    names aren't in Faceit's reference list, so they're harmlessly ignored;
    #    their only job is to make head/eyes land on indices 54/55/56.
    parts.append("pad0-0")
    parts.append("pad1-0")
    blendshape_str = "|".join(parts)

    # 3) Head + eyes blocks. Head uses real pose when supplied, else neutral.
    if head_rotation is None:
        hrx, hry, hrz, hpx, hpy, hpz = PLACEHOLDER_HEAD
    else:
        hrx, hry, hrz = _map_head_rotation(head_rotation)
        tx, ty, tz = head_translation or (0.0, 0.0, 0.0)
        hpx = tx * HEAD_TRANSLATION_SCALE[0]
        hpy = ty * HEAD_TRANSLATION_SCALE[1]
        hpz = tz * HEAD_TRANSLATION_SCALE[2]
    # Eyes: MediaPipe has no eye-rotation; eye gaze is driven by the eyeLook*
    # blendshapes we already send, so leave these neutral.
    lex, ley, lez = PLACEHOLDER_EYE
    rex, rey, rez = PLACEHOLDER_EYE

    head_str = (
        f"=head#{hrx:.4f},{hry:.4f},{hrz:.4f},{hpx:.4f},{hpy:.4f},{hpz:.4f}"
    )
    left_eye_str = f"leftEye#{lex},{ley},{lez}"
    right_eye_str = f"rightEye#{rex},{rey},{rez}"

    # 4) Assembly: indices -> 0..51 shapes, 52..53 padding, 54 head,
    #    55 leftEye, 56 rightEye. No trailing "|" needed.
    payload = f"{blendshape_str}|{head_str}|{left_eye_str}|{right_eye_str}"
    return payload


class IFacialMocapSender:
    """Sends iFacialMocap UDP packets to a target host:port.

    Keep this class isolated: the network/socket concerns live here, the wire
    format lives in `build_ifacialmocap_payload`. Swapping protocols later
    should only touch these two things.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 49983):
        self.host = host
        self.port = port
        # UDP socket. We don't connect() so host/port can change at runtime.
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last_error: str | None = None

    def set_target(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    def send(
        self,
        blendshapes: dict[str, float],
        head_rotation: tuple[float, float, float] | None = None,
        head_translation: tuple[float, float, float] | None = None,
    ) -> bool:
        """Send one packet. Returns True on success, False on failure.

        Never raises: a failed send must not crash the capture loop.
        """
        try:
            payload = build_ifacialmocap_payload(
                blendshapes, head_rotation, head_translation
            )
            self._sock.sendto(payload.encode("utf-8"), (self.host, self.port))
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001 - we intentionally swallow all
            # Log but keep running. The UI can surface last_error if it wants.
            self.last_error = str(exc)
            print(f"[iFacialMocap] UDP send failed: {exc}")
            return False

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass
