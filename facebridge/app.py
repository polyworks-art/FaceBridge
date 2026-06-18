"""FaceBridge entry point.

Run with:  python app.py   (from inside the facebridge/ folder)

FaceBridge captures your webcam, estimates ARKit-style facial blendshapes with
MediaPipe, and streams them over UDP in an iFacialMocap-compatible format so
Blender's Faceit add-on can record your facial expressions.
"""

from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

# Make sibling packages (tracker/, streaming/, ui/, utils/) importable when
# running `python app.py` directly. This also keeps things PyInstaller-friendly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.main_window import MainWindow  # noqa: E402  (after sys.path tweak)


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
