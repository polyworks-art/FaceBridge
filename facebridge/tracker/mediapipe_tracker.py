"""MediaPipe Face Landmarker wrapper.

Wraps MediaPipe Tasks Vision Face Landmarker so the rest of the app only deals
with a simple "give me a frame, get back blendshapes" interface.

The model file is NOT bundled with this repo (it is a few MB). Download it and
place it in a `models/` folder next to the app. See the README for the link.
Expected default path: facebridge/models/face_landmarker.task
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

# MediaPipe is imported lazily-ish here. If the import fails we raise a clear
# error so the UI can tell the user to install requirements.
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from utils.arkit_names import (
    ARKIT_BLENDSHAPES,
    MEDIAPIPE_IGNORED,
    empty_blendshape_dict,
)


class ModelMissingError(FileNotFoundError):
    """Raised when the MediaPipe model file cannot be found."""


# MediaPipe Face Mesh eye landmark groups. Names follow ARKit subject-side
# convention: Left is the performer's left eye, Right is the performer's right.
_EYE_LANDMARKS = {
    "Left": {
        "horizontal": (362, 263),
        "vertical": ((386, 374), (385, 380), (387, 373)),
    },
    "Right": {
        "horizontal": (33, 133),
        "vertical": ((159, 145), (160, 144), (158, 153)),
    },
}


# Default location: facebridge/models/face_landmarker.task
def default_model_path() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "models", "face_landmarker.task")


class FaceTracker:
    """Thin wrapper around MediaPipe FaceLandmarker in VIDEO mode.

    Usage:
        tracker = FaceTracker()          # may raise ModelMissingError
        result = tracker.process(frame)  # frame is a BGR numpy array (OpenCV)
        if result.face_detected:
            blendshapes = result.blendshapes  # dict[name -> 0.0..1.0]
    """

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or default_model_path()

        if not os.path.isfile(self.model_path):
            raise ModelMissingError(
                f"MediaPipe model not found at:\n{self.model_path}\n\n"
                "Download 'face_landmarker.task' and place it in the "
                "'models' folder. See the README for the download link."
            )

        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            # VIDEO mode: we feed frames in order with monotonically
            # increasing timestamps. This is the right mode for webcam capture
            # driven by our own loop (as opposed to LIVE_STREAM callbacks).
            running_mode=mp_vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            # We don't need the transform matrix yet, but enabling it is where
            # real head-pose data would come from. FUTURE IMPROVEMENT below.
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._start_time = time.time()
        self._open_eye_ear: dict[str, float] = {}
        self._neutral_metrics: dict[str, float] = {}

    def _timestamp_ms(self) -> int:
        # VIDEO mode requires strictly increasing integer millisecond stamps.
        return int((time.time() - self._start_time) * 1000)

    def process(self, frame_bgr: np.ndarray) -> "TrackResult":
        """Run the landmarker on a single BGR frame.

        Returns a TrackResult. Never raises on a missing face; instead
        `face_detected` will be False and blendshapes will all be 0.
        """
        # MediaPipe expects RGB; OpenCV gives BGR.
        rgb = frame_bgr[:, :, ::-1]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms())

        blendshapes = empty_blendshape_dict()
        landmarks: list[tuple[float, float]] = []
        landmarks_3d: list[tuple[float, float, float]] = []
        face_detected = False

        if result.face_blendshapes:
            face_detected = True
            for category in result.face_blendshapes[0]:
                name = category.category_name
                if name in MEDIAPIPE_IGNORED:
                    continue
                # Only keep names we know about. MediaPipe names already match
                # ARKit names, so this is mostly a direct copy. Unknown names
                # are dropped silently (keeps us robust to model changes).
                if name in blendshapes:
                    blendshapes[name] = float(category.score)

        # Normalised face landmarks. 2D is used for the video overlay; the 3D
        # preview copy is converted into a single coordinate scale so the side
        # rig preview can cancel head rotation without stretching the mesh.
        if result.face_landmarks:
            frame_h, frame_w = frame_bgr.shape[:2]
            y_scale = frame_h / max(frame_w, 1)
            landmarks = [(lm.x, lm.y) for lm in result.face_landmarks[0]]
            landmarks_3d = [
                (lm.x, lm.y * y_scale, lm.z)
                for lm in result.face_landmarks[0]
            ]
            self._apply_landmark_blinks(landmarks, blendshapes)
            self._apply_weak_shape_estimators(landmarks, blendshapes)

        # Head pose from the 4x4 facial transformation matrix (rotation in
        # degrees, translation in the model's units ~cm).
        head_rotation = (0.0, 0.0, 0.0)
        head_translation = (0.0, 0.0, 0.0)
        head_rotation_matrix = None
        if result.facial_transformation_matrixes:
            m = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
            head_rotation_matrix = m[:3, :3]
            head_rotation = _matrix_to_euler_degrees(m[:3, :3])
            head_translation = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))

        return TrackResult(
            face_detected=face_detected,
            blendshapes=blendshapes,
            landmarks=landmarks,
            landmarks_3d=landmarks_3d,
            head_rotation=head_rotation,
            head_translation=head_translation,
            head_rotation_matrix=head_rotation_matrix,
        )

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def _apply_landmark_blinks(
        self,
        landmarks: list[tuple[float, float]],
        blendshapes: dict[str, float],
    ) -> None:
        """Fuse MediaPipe blink blendshapes with landmark eye aspect ratio.

        The Face Landmarker blink categories can be weak on webcams. Eye aspect
        ratio directly measures eyelid closure from the mesh and gives blinks a
        cleaner full-range signal. The open-eye baseline adapts slowly while the
        eye is likely open, so users should not need a fresh calibration just to
        get usable blinks.
        """
        if len(landmarks) < 468:
            return

        for side in ("Left", "Right"):
            blink_name = f"eyeBlink{side}"
            ear = _eye_aspect_ratio(landmarks, side)
            if ear is None:
                continue

            mp_blink = blendshapes.get(blink_name, 0.0)
            open_ear = self._update_open_eye_baseline(side, ear, mp_blink)
            landmark_blink = _blink_from_ear(ear, open_ear)
            blendshapes[blink_name] = max(mp_blink, landmark_blink)

    def _update_open_eye_baseline(self, side: str, ear: float, mp_blink: float) -> float:
        fallback_open_ear = 0.26
        open_ear = self._open_eye_ear.get(side)
        if open_ear is None:
            open_ear = max(ear, fallback_open_ear)
        elif mp_blink < 0.25 and ear > open_ear * 0.68:
            # Adapt upward quickly when the eye opens wider, downward slowly for
            # natural variation. Avoid learning a closed eye as the baseline.
            alpha = 0.12 if ear > open_ear else 0.02
            open_ear = open_ear + alpha * (ear - open_ear)

        self._open_eye_ear[side] = open_ear
        return open_ear

    def _apply_weak_shape_estimators(
        self,
        landmarks: list[tuple[float, float]],
        blendshapes: dict[str, float],
    ) -> None:
        """Add landmark-based fallbacks for weak MediaPipe blendshape channels."""
        cheek_puff = self._estimate_cheek_puff(landmarks, blendshapes)
        if cheek_puff is not None:
            blendshapes["cheekPuff"] = max(blendshapes.get("cheekPuff", 0.0), cheek_puff)

    def _estimate_cheek_puff(
        self,
        landmarks: list[tuple[float, float]],
        blendshapes: dict[str, float],
    ) -> float | None:
        if len(landmarks) < 468:
            return None

        face_width = _point_distance(landmarks[234], landmarks[454])
        if face_width < 1e-6:
            return None

        # Cheek puff makes the cheek/mid-mouth area expand sideways. Normalize
        # by outer cheek width so camera distance does not dominate the metric.
        left_cheek = _point_distance(landmarks[205], landmarks[6])
        right_cheek = _point_distance(landmarks[425], landmarks[6])
        cheek_metric = (left_cheek + right_cheek) / (2.0 * face_width)

        mouth_open = blendshapes.get("jawOpen", 0.0)
        if mouth_open < 0.18:
            neutral = self._update_neutral_metric("cheekPuff", cheek_metric)
        else:
            neutral = self._neutral_metrics.get("cheekPuff", cheek_metric)

        if neutral <= 1e-6:
            return None

        expansion = (cheek_metric - neutral) / neutral
        if expansion <= 0.025:
            return 0.0

        # A puff is much more plausible with a closed or pressed mouth. Keep it
        # conservative when jawOpen is high so wide smiles/open mouths do not
        # fake cheekPuff.
        closed_mouth_gate = 1.0 - min(max((mouth_open - 0.08) / 0.30, 0.0), 1.0)
        lip_gate = max(
            0.55,
            min(
                1.0,
                blendshapes.get("mouthPressLeft", 0.0)
                + blendshapes.get("mouthPressRight", 0.0)
                + blendshapes.get("mouthPucker", 0.0)
                + 0.55,
            ),
        )
        return _clamp01(((expansion - 0.025) / 0.10) * closed_mouth_gate * lip_gate)

    def _update_neutral_metric(self, name: str, value: float) -> float:
        neutral = self._neutral_metrics.get(name)
        if neutral is None:
            neutral = value
        else:
            neutral = neutral + 0.015 * (value - neutral)
        self._neutral_metrics[name] = neutral
        return neutral


def _matrix_to_euler_degrees(r: np.ndarray) -> tuple[float, float, float]:
    """Decompose a 3x3 rotation matrix into (pitch, yaw, roll) in degrees.

    pitch = X rotation (nodding), yaw = Y rotation (turning),
    roll = Z rotation (tilting). Sign/axis conventions for Faceit are applied
    later in the sender (the compatibility layer), so this stays pure math.
    """
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal-lock fallback
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def _eye_aspect_ratio(
    landmarks: list[tuple[float, float]],
    side: str,
) -> float | None:
    eye = _EYE_LANDMARKS[side]
    h0, h1 = eye["horizontal"]
    width = _point_distance(landmarks[h0], landmarks[h1])
    if width < 1e-6:
        return None

    heights = [
        _point_distance(landmarks[top], landmarks[bottom])
        for top, bottom in eye["vertical"]
    ]
    return (sum(heights) / len(heights)) / width


def _blink_from_ear(ear: float, open_ear: float) -> float:
    # Closed thresholds scale with the user's current open-eye baseline. The
    # small dead bands keep normal looking/squinting from becoming half-blinks.
    closed_ear = open_ear * 0.58
    open_threshold = open_ear * 0.86
    if ear >= open_threshold:
        return 0.0
    if ear <= closed_ear:
        return 1.0

    t = (open_threshold - ear) / max(open_threshold - closed_ear, 1e-6)
    return t * t * (3.0 - 2.0 * t)


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def _point_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class TrackResult:
    """Result of processing one frame."""

    __slots__ = (
        "face_detected",
        "blendshapes",
        "landmarks",
        "landmarks_3d",
        "head_rotation",
        "head_translation",
        "head_rotation_matrix",
    )

    def __init__(
        self,
        face_detected: bool,
        blendshapes: dict[str, float],
        landmarks: list[tuple[float, float]] | None = None,
        landmarks_3d: list[tuple[float, float, float]] | None = None,
        head_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        head_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        head_rotation_matrix: np.ndarray | None = None,
    ):
        self.face_detected = face_detected
        self.blendshapes = blendshapes
        # Normalised (x, y) face-mesh landmarks, or [] when no face.
        self.landmarks = landmarks or []
        # Normalised (x, y, z) face-mesh landmarks for front-facing rig preview.
        self.landmarks_3d = landmarks_3d or []
        # Head pose: rotation in degrees (pitch, yaw, roll), translation ~cm.
        self.head_rotation = head_rotation
        self.head_translation = head_translation
        self.head_rotation_matrix = head_rotation_matrix
