"""Records raw tracking takes for offline post-processing.

A "take" is the unprocessed tracker output captured over time: raw MediaPipe
blendshapes (0..1), head pose, and a timestamp per frame. Storing the *raw*
signal (not the calibrated 0..100 values) means calibration, tuning and the
cleanup pass can all be changed and re-run without recording again.

The on-disk format is JSONL (one JSON object per line): a header line followed
by one line per frame. JSONL is append-friendly, so a long take never has to be
held fully in memory while recording, and it stays trivially inspectable.

    {"type": "facebridge_take", "version": 1, "created": 1718800000.0}
    {"t": 0.000, "bs": {"jawOpen": 0.01, ...}, "hr": [0,0,0], "ht": [0,0,0]}
    {"t": 0.033, "bs": {"jawOpen": 0.02, ...}, "hr": [0,0,0], "ht": [0,0,0]}
"""

from __future__ import annotations

import json
import os
import time


TAKE_TYPE = "facebridge_take"
TAKE_VERSION = 1


def default_takes_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "takes")


def new_take_path(takes_dir: str | None = None) -> str:
    takes_dir = takes_dir or default_takes_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(takes_dir, f"take_{stamp}.jsonl")


class TakeRecorder:
    """Appends raw frames to a JSONL take file while tracking runs."""

    def __init__(self) -> None:
        self._fh = None
        self.path: str | None = None
        self.frame_count = 0
        self._t0 = 0.0

    @property
    def is_recording(self) -> bool:
        return self._fh is not None

    def start(self, path: str | None = None) -> str:
        """Open a new take file and write the header. Returns the path."""
        if self._fh is not None:
            self.stop()
        path = path or new_take_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "w", encoding="utf-8")
        self.path = path
        self.frame_count = 0
        self._t0 = time.monotonic()
        header = {"type": TAKE_TYPE, "version": TAKE_VERSION, "created": time.time()}
        self._fh.write(json.dumps(header) + "\n")
        return path

    def add(
        self,
        blendshapes: dict[str, float],
        head_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        head_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Append one frame. No-op if not currently recording."""
        if self._fh is None:
            return
        frame = {
            "t": round(time.monotonic() - self._t0, 4),
            "bs": {k: round(float(v), 4) for k, v in blendshapes.items()},
            "hr": [round(float(v), 4) for v in head_rotation],
            "ht": [round(float(v), 4) for v in head_translation],
        }
        self._fh.write(json.dumps(frame) + "\n")
        self.frame_count += 1

    def stop(self) -> str | None:
        """Close the file and return its path (or None if nothing was open)."""
        if self._fh is None:
            return None
        path = self.path
        try:
            self._fh.flush()
            self._fh.close()
        finally:
            self._fh = None
        return path


def load_take(path: str) -> tuple[dict, list[dict]]:
    """Load a take file. Returns (header, frames).

    Tolerates a missing/foreign header line (treats every valid object with a
    "t" key as a frame).
    """
    header: dict = {}
    frames: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == TAKE_TYPE:
                header = obj
            elif "t" in obj and "bs" in obj:
                frames.append(obj)
    return header, frames
