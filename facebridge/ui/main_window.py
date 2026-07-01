"""FaceBridge main window (PySide6).

A single-window desktop app:
  webcam preview + camera selector + start/stop + calibrate + Faceit streaming.

The capture loop is driven by a QTimer (simple and good enough for a
prototype). Each tick: grab a frame, run the tracker, scale + smooth +
calibrate the blendshapes, optionally send them to Faceit, and update the UI.
"""

from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from streaming.ifacialmocap_sender import IFacialMocapSender
from tracker.mediapipe_tracker import FaceTracker, ModelMissingError
from ui.calibration_wizard import CalibrationWizard
from ui.face_wireframe import draw_mesh_on_frame, mask_around_face
from utils.arkit_names import ARKIT_BLENDSHAPES
from utils.blender_launcher import start_shape_key_audit
from utils.calibration_mapper import CalibrationMapper, default_profile_path
from utils.eye_coupling import average_eye_pairs
from utils.sanity_filter import ExpressionSanityFilter
from utils.smoothing import OneEuroSmoother
from utils.take_recorder import TakeRecorder, load_take, new_take_path
from utils.take_processor import process_take

# How many camera indices to probe when populating the dropdown.
MAX_CAMERAS_TO_PROBE = 5

DEFAULT_IP = "127.0.0.1"
DEFAULT_PORT = 49983

# Head rotation is computed by the tracker but NOT sent by default: Faceit's
# iFacialMocap head handling is buggy and made the result worse. Set this to
# True to re-enable streaming head pose (and tune the signs in the sender).
SEND_HEAD_ROTATION = False

# --- Refined Dark "Pro-Tool" palette -------------------------------------
# Semantic colours referenced from code (status cards etc.) live here so the
# runtime states stay in sync with the stylesheet below.
COL_BG = "#0e0f12"          # window background (near-black)
COL_SURFACE = "#16181d"     # cards / group boxes
COL_RAISED = "#1d2027"      # buttons / popovers
COL_BORDER = "#23262f"      # subtle separators
COL_TEXT = "#e6e8ec"        # primary text
COL_MUTED = "#8b9099"       # secondary text
COL_FAINT = "#5c616b"       # placeholder / faint text
COL_ACCENT = "#e6e8ec"      # monochrome accent (white / near-white)
COL_SUCCESS = "#e6e8ec"     # active state (white) — streaming / face ok
COL_DANGER = "#8b9099"      # inactive / error state (gray). Red is reserved
#                             only for the Stop and Reset buttons (#danger).

# Whole-window stylesheet. One string so the look stays consistent, including
# in the calibration wizard and dialogs (which reuse it).
DARK_QSS = """
* { outline: 0; }

QWidget {
    background: #0e0f12;
    color: #e6e8ec;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 13px;
}

QToolTip {
    background: #1a1d23; color: #e6e8ec;
    border: 1px solid #333842; border-radius: 3px;
    padding: 6px 9px;
}

/* Panels / sections — crisp edges, defined borders */
QGroupBox {
    background: #15171c;
    border: 1px solid #2b2f38;
    border-radius: 4px;
    margin-top: 18px;
    padding: 15px 13px 13px 13px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px; top: 3px; padding: 0 6px;
    color: #7d828b; font-size: 11px; font-weight: 700;
}

QLabel { background: transparent; color: #e6e8ec; }

/* Buttons */
QPushButton {
    background: #1c1f26;
    border: 1px solid #313640;
    border-radius: 3px;
    padding: 9px 14px;
    color: #e6e8ec;
    font-weight: 600;
}
QPushButton:hover { background: #23272f; border-color: #3d434e; }
QPushButton:pressed { background: #15171c; }
QPushButton:disabled { background: #131519; color: #4d525b; border-color: #20242b; }

/* Primary = emphasised but still monochrome: dark fill, bright border, light
   text. Light-on-dark stays readable regardless of platform quirks (a white
   fill risked the text colour not applying and going white-on-white). */
QPushButton#primary {
    background: #2e333d; border: 1px solid #e6e8ec; color: #ffffff;
    font-weight: 700;
}
QPushButton#primary:hover { background: #3a3f49; border-color: #ffffff; }
QPushButton#primary:pressed { background: #23272f; }
QPushButton#primary:disabled { background: #16181d; border-color: #3a3f49; color: #5c616b; }

QPushButton#danger { background: #281a1f; border: 1px solid #3f262d; color: #f0708a; }
QPushButton#danger:hover { background: #38232b; border-color: #50303a; }
QPushButton#danger:pressed { background: #211519; }
QPushButton#danger:disabled { background: #171315; color: #6b4750; border-color: #241a1e; }

/* Inputs */
QComboBox, QLineEdit {
    background: #0d0e11;
    border: 1px solid #313640;
    border-radius: 3px;
    padding: 8px 11px;
    color: #e6e8ec;
    selection-background-color: #3a3f49;
    selection-color: #ffffff;
}
QComboBox:hover, QLineEdit:hover { border-color: #3d434e; }
QComboBox:focus, QLineEdit:focus { border: 1px solid #c2c7cf; }
QComboBox::drop-down { border: 0; width: 24px; }
QComboBox QAbstractItemView {
    background: #1a1d23;
    border: 1px solid #333842;
    border-radius: 3px;
    padding: 3px;
    selection-background-color: #3a3f49;
    selection-color: #ffffff;
    outline: 0;
}

/* List widgets (take editor channel/region lists) — monochrome selection */
QListWidget {
    background: #0d0e11; border: 1px solid #2b2f38;
    border-radius: 3px; outline: 0; padding: 2px;
}
QListWidget::item { padding: 5px 7px; border-radius: 2px; color: #c2c7cf; }
QListWidget::item:hover { background: #1c1f26; }
QListWidget::item:selected { background: #2e333d; color: #ffffff; }

/* Checkboxes — square, technical indicator */
QCheckBox { spacing: 9px; color: #c2c7cf; }
QCheckBox::indicator {
    width: 17px; height: 17px; border-radius: 2px;
    border: 1px solid #41464f; background: #0d0e11;
}
QCheckBox::indicator:hover { border-color: #8b9099; }
QCheckBox::indicator:checked { background: #e6e8ec; border: 1px solid #e6e8ec; }

/* Sliders — thin track, squared fader handle */
QSlider::groove:horizontal { height: 4px; background: #23262f; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #cfd3d9; border-radius: 1px; }
QSlider::add-page:horizontal { background: #23262f; border-radius: 1px; }
QSlider::handle:horizontal {
    background: #e6e8ec; width: 8px; height: 18px;
    margin: -7px 0; border-radius: 2px; border: 1px solid #8b9099;
}
QSlider::handle:horizontal:hover { background: #ffffff; }

/* Scrollbars */
QScrollBar:vertical { background: transparent; width: 11px; margin: 2px; }
QScrollBar::handle:vertical { background: #2e333d; border-radius: 2px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #3d434e; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 2px; }
QScrollBar::handle:horizontal { background: #2e333d; border-radius: 2px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #3d434e; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QDialog { background: #0e0f12; }
"""


def list_available_cameras(max_probe: int = MAX_CAMERAS_TO_PROBE) -> list[int]:
    """Probe camera indices and return those that open successfully.

    OpenCV has no portable device enumeration, so we just try to open each
    index. We use CAP_DSHOW on Windows which opens faster and more reliably.
    """
    available = []
    for index in range(max_probe):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            available.append(index)
            cap.release()
    return available


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceBridge — Webcam → Faceit (iFacialMocap)")
        self.resize(1100, 720)
        self.setMinimumSize(920, 470)

        # --- runtime state ---
        self.capture: cv2.VideoCapture | None = None
        self.tracker: FaceTracker | None = None
        self.sender = IFacialMocapSender(DEFAULT_IP, DEFAULT_PORT)

        # Calibration profile mapper: raw blendshapes -> calibrated 0..100.
        self.profile_path = default_profile_path()
        self.mapper = CalibrationMapper()
        self.sanity_filter = ExpressionSanityFilter()
        try:
            self.mapper.ensure_default(self.profile_path)
            self.mapper.load(self.profile_path)
        except Exception as exc:  # noqa: BLE001 - fall back to in-memory defaults
            print(f"[FaceBridge] Could not load profile, using defaults: {exc}")

        # Separate smoother for head pose (only used if head sending is enabled).
        self.head_smoother = OneEuroSmoother()
        self.neutral_head: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.last_head_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
        # Latest raw blendshapes (0..1) — sampled by the calibration wizard.
        self.last_raw: dict[str, float] = {}

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_frame)
        self.blender_audit_timer = QTimer(self)
        self.blender_audit_timer.setInterval(1000)
        self.blender_audit_timer.timeout.connect(self._check_blender_audit_finished)
        self._blender_audit_process = None
        self._blender_audit_limits_path: str | None = None
        self._blender_audit_report_path: str | None = None
        self._blender_audit_done_path: str | None = None

        # FPS tracking
        self._last_fps_time = time.time()
        self._frame_count = 0

        # Send diagnostics
        self._packets_sent = 0

        # --- Take recording / offline post-process / replay ---
        self.recorder = TakeRecorder()
        self._last_take_path: str | None = None   # raw take just recorded/loaded
        self._cleaned_frames: list[dict] = []     # processed frames ready to replay
        self.replay_timer = QTimer(self)
        self.replay_timer.timeout.connect(self._on_replay_tick)
        self._replay_index = 0
        self._replay_t0 = 0.0
        self._timer_was_running_before_replay = False

        self.setStyleSheet(DARK_QSS)
        self._build_ui()
        self._refresh_cameras()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(18)

        # The webcam preview is the flexible main view and grows with the
        # window (stretch). The control sidebar is a fixed-width column.
        root.addLayout(self._build_left_panel(), stretch=1)

        # The sidebar holds more controls than fit on short windows, so it lives
        # in a scroll area: every label stays fully readable and the window can
        # shrink vertically without clipping controls (the old fixed layout
        # squeezed and cut text). Its width is pinned so the panels always have
        # room for their content instead of being squeezed by the main view.
        sidebar = QWidget()
        sidebar.setLayout(self._build_right_panel())
        scroll = QScrollArea()
        scroll.setWidget(sidebar)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(500)
        scroll.setMaximumWidth(620)
        scroll.viewport().setStyleSheet("background: transparent;")
        root.addWidget(scroll, stretch=0)

    def _build_left_panel(self) -> QVBoxLayout:
        left = QVBoxLayout()
        left.setSpacing(14)

        # Header: accent bar + wordmark, with a small "live" subtitle.
        header = QHBoxLayout()
        header.setSpacing(12)
        bar = QFrame()
        bar.setFixedSize(3, 40)
        bar.setStyleSheet("background:#e6e8ec; border-radius:0;")
        header.addWidget(bar)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("FaceBridge")
        title.setStyleSheet(
            "font-size:23px; font-weight:800; color:#f4f5f7; letter-spacing:0.3px;"
        )
        subtitle = QLabel("Webcam → Blender Faceit  ·  iFacialMocap")
        subtitle.setStyleSheet("color:#8b9099; font-size:12px;")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        left.addLayout(header)

        # Video preview with a framed, rounded look.
        self.preview = QLabel("Press  “Start Tracking”")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(360, 260)
        self.preview.setStyleSheet(
            "background:#0a0b0d; color:#5c616b; border:1px solid #2b2f38;"
            "border-radius:4px; font-size:14px;"
        )
        left.addWidget(self.preview, stretch=1)

        # Status cards row.
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.fps_label = self._status_card("FPS", "--")
        self.face_label = self._status_card("Face", "No", COL_DANGER)
        self.send_status = self._status_card("Streaming", "Off", COL_MUTED)
        cards.addWidget(self.fps_label["box"])
        cards.addWidget(self.face_label["box"])
        cards.addWidget(self.send_status["box"], stretch=1)
        left.addLayout(cards)
        return left

    def _status_card(self, title: str, value: str, color: str = COL_TEXT) -> dict:
        """A small framed card with a title and a coloured value label."""
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background:#15171c; border:1px solid #2b2f38;"
            "border-radius:4px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(14, 10, 14, 11)
        lay.setSpacing(3)
        t = QLabel(title.upper())
        t.setStyleSheet(
            "color:#6f747d; font-size:10px; font-weight:700; letter-spacing:0.6px;"
        )
        v = QLabel(value)
        v.setStyleSheet(f"color:{color}; font-size:16px; font-weight:700;")
        lay.addWidget(t)
        lay.addWidget(v)
        return {"box": box, "value": v}

    def _set_card(self, card: dict, text: str, color: str = COL_TEXT) -> None:
        card["value"].setText(text)
        card["value"].setStyleSheet(
            f"color:{color}; font-size:16px; font-weight:700;"
        )

    def _build_right_panel(self) -> QVBoxLayout:
        right = QVBoxLayout()
        right.setSpacing(12)

        # --- Camera & streaming target ---
        conn = QGroupBox("Connection")
        grid = QGridLayout(conn)
        grid.setSpacing(8)
        grid.addWidget(QLabel("Camera"), 0, 0)
        self.camera_combo = QComboBox()
        grid.addWidget(self.camera_combo, 0, 1)
        self.refresh_btn = QPushButton("↻")
        self.refresh_btn.setFixedWidth(38)
        self.refresh_btn.setToolTip("Re-scan cameras")
        self.refresh_btn.clicked.connect(self._refresh_cameras)
        grid.addWidget(self.refresh_btn, 0, 2)
        grid.addWidget(QLabel("Faceit IP"), 1, 0)
        self.ip_input = QLineEdit(DEFAULT_IP)
        grid.addWidget(self.ip_input, 1, 1, 1, 2)
        grid.addWidget(QLabel("Port"), 2, 0)
        self.port_input = QLineEdit(str(DEFAULT_PORT))
        grid.addWidget(self.port_input, 2, 1, 1, 2)
        right.addWidget(conn)

        # --- Tracking controls ---
        track = QGroupBox("Tracking")
        tv = QVBoxLayout(track)
        tv.setSpacing(8)
        self.start_btn = QPushButton("●  Start Tracking")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start_tracking)
        tv.addWidget(self.start_btn)

        self.stop_btn = QPushButton("■  Stop Tracking")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop_tracking)
        self.stop_btn.setEnabled(False)
        tv.addWidget(self.stop_btn)

        self.send_check = QCheckBox("Send to Faceit")
        self.send_check.stateChanged.connect(self._on_send_toggled)
        tv.addWidget(self.send_check)

        # 2x2 grid (not a single row) so the labels never force the sidebar to
        # a huge minimum width — that was clipping the panels on narrow windows.
        opts = QGridLayout()
        opts.setHorizontalSpacing(10)
        opts.setVerticalSpacing(8)
        self.mirror_check = QCheckBox("Mirror")
        self.mirror_check.setChecked(True)
        self.overlay_check = QCheckBox("Mesh overlay")
        self.overlay_check.setChecked(True)
        self.sanity_check = QCheckBox("Sanity filter")
        self.sanity_check.setChecked(True)
        self.adaptive_check = QCheckBox("Adaptive range")
        self.adaptive_check.setToolTip(
            "Live-correct neutral drift and rescale each shape's range so "
            "expressions stop over-driving or under-reaching (beta)."
        )
        self.adaptive_check.stateChanged.connect(self._on_adaptive_toggled)
        self.mask_check = QCheckBox("Black background")
        self.mask_check.setToolTip(
            "Black out everything around the detected face in the preview."
        )
        opts.addWidget(self.mirror_check, 0, 0)
        opts.addWidget(self.overlay_check, 0, 1)
        opts.addWidget(self.sanity_check, 1, 0)
        opts.addWidget(self.adaptive_check, 1, 1)
        opts.addWidget(self.mask_check, 2, 0, 1, 2)
        opts.setColumnStretch(2, 1)
        tv.addLayout(opts)

        self.record_btn = QPushButton("⏺  Record Take")
        self.record_btn.setToolTip(
            "Record raw tracking to a take file for offline cleanup, then "
            "replay the cleaned result to Faceit."
        )
        self.record_btn.clicked.connect(self.toggle_recording)
        self.record_btn.setEnabled(False)  # needs tracking running
        tv.addWidget(self.record_btn)
        right.addWidget(track)

        # --- Expression calibration / profile management ---
        calib = QGroupBox("Expression Calibration")
        cv = QVBoxLayout(calib)
        cv.setSpacing(8)
        self.calibrate_btn = QPushButton("✦  Run Calibration")
        self.calibrate_btn.setObjectName("primary")
        self.calibrate_btn.setToolTip("Guided neutral + expression calibration")
        self.calibrate_btn.clicked.connect(self.run_calibration)
        self.calibrate_btn.setEnabled(False)  # needs tracking running
        cv.addWidget(self.calibrate_btn)

        prow = QHBoxLayout()
        prow.setSpacing(8)
        self.save_profile_btn = QPushButton("Save")
        self.save_profile_btn.clicked.connect(self.save_profile)
        self.load_profile_btn = QPushButton("Load")
        self.load_profile_btn.clicked.connect(self.load_profile)
        self.reset_profile_btn = QPushButton("Reset")
        self.reset_profile_btn.setObjectName("danger")
        self.reset_profile_btn.clicked.connect(self.reset_profile)
        prow.addWidget(self.save_profile_btn)
        prow.addWidget(self.load_profile_btn)
        prow.addWidget(self.reset_profile_btn)
        cv.addLayout(prow)

        self.shape_overrides_btn = QPushButton("Shape Overrides...")
        self.shape_overrides_btn.clicked.connect(self.open_shape_overrides)
        cv.addWidget(self.shape_overrides_btn)
        self._refresh_shape_override_button()

        self.blender_audit_btn = QPushButton("Run Blender Shape Audit")
        self.blender_audit_btn.clicked.connect(self.run_blender_shape_audit)
        cv.addWidget(self.blender_audit_btn)

        right.addWidget(calib)

        # --- Live tuning sliders ---
        tune = QGroupBox("Tuning")
        tg = QVBoxLayout(tune)
        tg.setSpacing(12)
        self.smooth_value_lbl = QLabel()
        tg.addLayout(self._slider_row(
            "Smoothing", 0, 100, 25, self._on_smoothing_changed,
            self.smooth_value_lbl))
        self.expr_value_lbl = QLabel()
        tg.addLayout(self._slider_row(
            "Expression", 50, 200, 100, self._on_expression_changed,
            self.expr_value_lbl))
        right.addWidget(tune)

        # --- Offline post-process + replay ---
        post = QGroupBox("Post-Process")
        pg = QVBoxLayout(post)
        pg.setSpacing(8)
        self.post_status = QLabel("Record a take, then clean it up.")
        self.post_status.setWordWrap(True)
        self.post_status.setStyleSheet("color:#8b9099; font-size:12px;")
        pg.addWidget(self.post_status)

        self.process_btn = QPushButton("Process Last Take")
        self.process_btn.setToolTip(
            "Lookahead smoothing, spike removal and blink reconstruction on the "
            "recorded take (offline — cleaner than live)."
        )
        self.process_btn.clicked.connect(self.process_last_take)
        self.process_btn.setEnabled(False)

        # Smoothing strength multiplier applied to all channels at process time.
        self.smooth_mult_combo = QComboBox()
        for label, mult in (("Off", 0.0), ("1×", 1.0), ("2×", 2.0),
                            ("3×", 3.0), ("4×", 4.0)):
            self.smooth_mult_combo.addItem(label, mult)
        self.smooth_mult_combo.setCurrentIndex(1)  # 1×
        self.smooth_mult_combo.setFixedWidth(64)
        self.smooth_mult_combo.setToolTip("Smoothing strength applied to all channels when processing.")

        proc_row = QHBoxLayout()
        proc_row.setSpacing(8)
        proc_row.addWidget(self.process_btn, stretch=1)
        proc_row.addWidget(self.smooth_mult_combo)
        pg.addLayout(proc_row)

        self.load_take_btn = QPushButton("Load Take...")
        self.load_take_btn.setToolTip("Load a previously recorded take file.")
        self.load_take_btn.clicked.connect(self.load_take_file)
        pg.addWidget(self.load_take_btn)

        self.edit_take_btn = QPushButton("Edit Take...")
        self.edit_take_btn.setToolTip(
            "Open the curve editor: view shape curves and mark where each shape "
            "is active on the timeline."
        )
        self.edit_take_btn.clicked.connect(self.edit_take)
        self.edit_take_btn.setEnabled(False)
        pg.addWidget(self.edit_take_btn)

        self.replay_btn = QPushButton("▶  Replay to Faceit")
        self.replay_btn.setObjectName("primary")
        self.replay_btn.setToolTip(
            "Stream the cleaned take to Faceit at the original timing. Arm "
            "Faceit's recorder first."
        )
        self.replay_btn.clicked.connect(self.toggle_replay)
        self.replay_btn.setEnabled(False)
        pg.addWidget(self.replay_btn)
        right.addWidget(post)

        # The live face mesh is already visible as the overlay on the webcam
        # preview, so the sidebar rig-preview panel was dropped to keep all
        # controls readable without scrolling. `wireframe` stays None and the
        # per-frame update guards on it.
        self.wireframe = None

        right.addStretch(1)
        return right

    def _slider_row(self, label, lo, hi, val, on_change, value_label) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(7)
        head = QHBoxLayout()
        name = QLabel(label)
        name.setStyleSheet("color:#c2c7cf; font-weight:600;")
        value_label.setStyleSheet(
            "color:#e6e8ec; font-weight:700; font-size:13px;"
        )
        head.addWidget(name)
        head.addStretch(1)
        head.addWidget(value_label)
        col.addLayout(head)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(val)
        slider.valueChanged.connect(on_change)
        col.addWidget(slider)
        on_change(val)  # initialise label + value
        return col

    # -------------------------------------------------------------- cameras
    def _refresh_cameras(self) -> None:
        self.camera_combo.clear()
        cameras = list_available_cameras()
        if not cameras:
            self.camera_combo.addItem("No camera found", -1)
            self.camera_combo.setEnabled(False)
            self.start_btn.setEnabled(False)
        else:
            for idx in cameras:
                self.camera_combo.addItem(f"Camera {idx}", idx)
            self.camera_combo.setEnabled(True)
            self.start_btn.setEnabled(True)

    # ------------------------------------------------------------- tracking
    def start_tracking(self) -> None:
        cam_index = self.camera_combo.currentData()
        if cam_index is None or cam_index < 0:
            self._error("No camera selected", "No usable camera was found.")
            return

        # Open the camera.
        self.capture = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture = None
            self._error(
                "Camera error",
                f"Could not open camera {cam_index}. It may be in use by "
                "another application.",
            )
            return

        # Request a higher resolution for sharper landmarks. The camera falls
        # back to its nearest supported mode if 1280x720 isn't available.
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_FPS, 30)

        # Create the tracker (may fail if the model file is missing).
        try:
            self.tracker = FaceTracker()
        except ModelMissingError as exc:
            self.capture.release()
            self.capture = None
            self._error("MediaPipe model missing", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.capture.release()
            self.capture = None
            self._error(
                "Tracker failed to start",
                f"Could not initialise MediaPipe:\n{exc}\n\n"
                "Make sure dependencies are installed (see requirements.txt).",
            )
            return

        self.mapper.reset_state()
        self.sanity_filter.reset()
        self.head_smoother.reset()
        self._update_sender_target()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.calibrate_btn.setEnabled(True)
        self.record_btn.setEnabled(True)
        self.camera_combo.setEnabled(False)

        # ~60 FPS tick; actual rate is limited by camera + MediaPipe.
        self._last_fps_time = time.time()
        self._frame_count = 0
        self.timer.start(16)

    def stop_tracking(self) -> None:
        if self.recorder.is_recording:
            self._finish_recording()
        self.timer.stop()
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.calibrate_btn.setEnabled(False)
        self.record_btn.setEnabled(False)
        self.camera_combo.setEnabled(True)
        self._set_card(self.face_label, "No", COL_DANGER)
        self._set_card(self.fps_label, "--")
        self._set_card(self.send_status, "Off", COL_MUTED)
        self.preview.setText("Press “Start Tracking”")

    # ------------------------------------------- take record / process / replay
    def toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self._finish_recording()
            return
        try:
            path = self.recorder.start(new_take_path())
        except Exception as exc:  # noqa: BLE001
            self._error("Could not start recording", str(exc))
            return
        self._last_take_path = path
        self.record_btn.setText("⏹  Stop Recording  (0)")
        self.post_status.setText("Recording… perform your expressions, then stop.")

    def _finish_recording(self) -> None:
        path = self.recorder.stop()
        self.record_btn.setText("⏺  Record Take")
        if not path or self.recorder.frame_count == 0:
            self.post_status.setText("Recording was empty — nothing captured.")
            return
        self._last_take_path = path
        self.process_btn.setEnabled(True)
        self.post_status.setText(
            f"Recorded {self.recorder.frame_count} frames.\n"
            f"{os.path.basename(path)} — now Process it."
        )

    def load_take_file(self) -> None:
        from utils.take_recorder import default_takes_dir
        start_dir = default_takes_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "Load take", start_dir, "Take files (*.jsonl);;All files (*)"
        )
        if not path:
            return
        self._last_take_path = path
        self._cleaned_frames = []
        self.replay_btn.setEnabled(False)
        self.edit_take_btn.setEnabled(False)
        self.process_btn.setEnabled(True)
        self.post_status.setText(f"Loaded {os.path.basename(path)} — now Process it.")

    def process_last_take(self) -> None:
        if not self._last_take_path:
            self._error("No take", "Record or load a take first.")
            return
        try:
            _header, frames = load_take(self._last_take_path)
        except Exception as exc:  # noqa: BLE001
            self._error("Could not read take", str(exc))
            return
        if not frames:
            self._error("Empty take", "The take file has no frames.")
            return

        strength = float(self.smooth_mult_combo.currentData())
        self.post_status.setText(
            f"Processing {len(frames)} frames (smoothing {self.smooth_mult_combo.currentText()})…"
        )
        self.process_btn.setEnabled(False)
        QApplication.processEvents()  # let the label repaint before the work
        try:
            self._cleaned_frames = process_take(frames, self.mapper, strength)
        except Exception as exc:  # noqa: BLE001
            self._error("Processing failed", str(exc))
            self.post_status.setText("Processing failed.")
            self.process_btn.setEnabled(True)
            return

        duration = self._cleaned_frames[-1]["t"] - self._cleaned_frames[0]["t"]
        self.process_btn.setEnabled(True)
        self.replay_btn.setEnabled(True)
        self.edit_take_btn.setEnabled(True)
        self.post_status.setText(
            f"Cleaned {len(self._cleaned_frames)} frames ({duration:.1f}s).\n"
            "Edit or arm Faceit's recorder, then Replay."
        )

    def edit_take(self) -> None:
        if not self._cleaned_frames:
            self._error("Nothing to edit", "Process a take first.")
            return
        from ui.take_editor import TakeEditorDialog
        dialog = TakeEditorDialog(self._cleaned_frames, self.mapper, parent=self)
        dialog.setStyleSheet(DARK_QSS)
        if dialog.exec():
            self._cleaned_frames = dialog.edited_frames()
            self.post_status.setText(
                f"Edited take — {len(self._cleaned_frames)} frames ready to Replay."
            )

    def toggle_replay(self) -> None:
        if self.replay_timer.isActive():
            self._stop_replay("Replay stopped.")
            return
        if not self._cleaned_frames:
            self._error("Nothing to replay", "Process a take first.")
            return
        self._update_sender_target()
        # Pause the live capture loop so live frames don't interleave with the
        # replayed stream. Remember whether it was running to restore it after.
        self._timer_was_running_before_replay = self.timer.isActive()
        if self._timer_was_running_before_replay:
            self.timer.stop()

        self._replay_index = 0
        self._replay_t0 = time.monotonic()
        self.replay_btn.setText("⏹  Stop Replay")
        self.process_btn.setEnabled(False)
        self._set_card(self.send_status, "Replaying…", COL_SUCCESS)
        self.replay_timer.start(8)

    def _on_replay_tick(self) -> None:
        frames = self._cleaned_frames
        if not frames:
            self._stop_replay("Replay done.")
            return
        now = time.monotonic() - self._replay_t0
        base_t = frames[0]["t"]
        sent_any = False
        while self._replay_index < len(frames):
            f = frames[self._replay_index]
            if (f["t"] - base_t) > now:
                break
            self.sender.send(f["values"], None, None)
            self._replay_index += 1
            sent_any = True
        if sent_any:
            self._set_card(
                self.send_status,
                f"Replaying… {self._replay_index}/{len(frames)}",
                COL_SUCCESS,
            )
        if self._replay_index >= len(frames):
            self._stop_replay("Replay done.")

    def _stop_replay(self, message: str) -> None:
        self.replay_timer.stop()
        self.replay_btn.setText("▶  Replay to Faceit")
        self.process_btn.setEnabled(True)
        self._set_card(self.send_status, "Off", COL_MUTED)
        self.post_status.setText(message)
        # Restore the live capture loop if it was running before replay.
        if self._timer_was_running_before_replay and self.tracker is not None:
            self.timer.start(16)
        self._timer_was_running_before_replay = False

    # ----------------------------------------------- calibration & profiles
    def run_calibration(self) -> None:
        """Open the guided Expression Calibration wizard."""
        if self.tracker is None:
            self._error(
                "Start tracking first",
                "Calibration samples live tracking — press Start Tracking and "
                "make sure your face is detected, then run calibration.",
            )
            return
        wizard = CalibrationWizard(
            sample_fn=lambda: self.last_raw,
            mapper=self.mapper,
            profile_path=self.profile_path,
            parent=self,
        )
        wizard.setStyleSheet(DARK_QSS)  # dialog is its own window; theme it too
        wizard.exec()  # blocks; mapper is updated/saved inside on success

    def save_profile(self) -> None:
        try:
            self.mapper.save(self.profile_path)
            QMessageBox.information(
                self, "Profile saved", f"Saved to:\n{self.profile_path}"
            )
        except Exception as exc:  # noqa: BLE001
            self._error("Save failed", str(exc))

    def load_profile(self) -> None:
        try:
            self.mapper.load(self.profile_path)
            self._refresh_shape_override_button()
            QMessageBox.information(
                self, "Profile loaded", f"Loaded:\n{self.profile_path}"
            )
        except FileNotFoundError:
            self._error("No profile", "No saved profile found yet.")
        except Exception as exc:  # noqa: BLE001
            self._error("Load failed", str(exc))

    def reset_profile(self) -> None:
        if QMessageBox.question(
            self, "Reset profile?",
            "Reset all shapes to safe default calibration?",
        ) != QMessageBox.Yes:
            return
        self.mapper.reset()
        self.mapper.save(self.profile_path)
        self._refresh_shape_override_button()

    # ----------------------------------------------------------------- tuning
    def _on_smoothing_changed(self, value: int) -> None:
        """Slider 0..100 -> global extra smoothing strength (0 .. 0.85)."""
        self.mapper.smoothing_strength = (value / 100.0) * 0.85
        if hasattr(self, "smooth_value_lbl"):
            self.smooth_value_lbl.setText(f"{value}%")

    def _on_expression_changed(self, value: int) -> None:
        """Slider 50..200 -> global expression strength 0.5x .. 2.0x."""
        self.mapper.global_gain = value / 100.0
        if hasattr(self, "expr_value_lbl"):
            self.expr_value_lbl.setText(f"{self.mapper.global_gain:.2f}×")

    def _on_adaptive_toggled(self, _state: int) -> None:
        """Enable/disable the adaptive range layer and clear its history."""
        self.mapper.adaptive_enabled = self.adaptive_check.isChecked()
        self.mapper.adaptive.reset()

    # -------------------------------------------------------- shape overrides
    def _refresh_shape_override_button(self) -> None:
        if not hasattr(self, "shape_overrides_btn"):
            return
        count = len(self.mapper.disabled_shapes())
        if count:
            self.shape_overrides_btn.setText(f"Shape Overrides ({count} disabled)")
        else:
            self.shape_overrides_btn.setText("Shape Overrides...")

    def open_shape_overrides(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Shape Overrides")
        dialog.setMinimumWidth(360)
        dialog.setStyleSheet(DARK_QSS)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(10)

        shape_combo = QComboBox()
        for name in ARKIT_BLENDSHAPES:
            shape_combo.addItem(name, name)
        layout.addWidget(QLabel("Shape key"))
        layout.addWidget(shape_combo)

        disable_check = QCheckBox("Force selected shape to 0")
        layout.addWidget(disable_check)

        status_label = QLabel()
        status_label.setStyleSheet("color:#8b9099;")
        layout.addWidget(status_label)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        def refresh_dialog(*_args) -> None:
            name = shape_combo.currentData()
            disabled = bool(name and self.mapper.is_shape_disabled(name))
            disable_check.blockSignals(True)
            disable_check.setChecked(disabled)
            disable_check.blockSignals(False)

            disabled_shapes = self.mapper.disabled_shapes()
            if disabled_shapes:
                status_label.setText("Disabled: " + ", ".join(disabled_shapes))
            else:
                status_label.setText("No disabled shapes")
            self._refresh_shape_override_button()

        def set_override(_state: int) -> None:
            name = shape_combo.currentData()
            if not name:
                return
            self.mapper.set_shape_disabled(name, disable_check.isChecked())
            try:
                self.mapper.save(self.profile_path)
            except Exception as exc:  # noqa: BLE001
                self._error("Save failed", str(exc))
            refresh_dialog()

        shape_combo.currentIndexChanged.connect(refresh_dialog)
        disable_check.stateChanged.connect(set_override)
        refresh_dialog()
        dialog.exec()
        self._refresh_shape_override_button()

    def run_blender_shape_audit(self) -> None:
        launch = start_shape_key_audit()
        if not launch.ok:
            if "no .blend file was found" in launch.message:
                blend_file, _ = QFileDialog.getOpenFileName(
                    self,
                    "Select the open Blender scene",
                    "",
                    "Blender Files (*.blend)",
                )
                if blend_file:
                    launch = start_shape_key_audit(blend_file)
            if not launch.ok:
                self._error("Blender audit unavailable", launch.message)
                return

        self._blender_audit_process = launch.process
        self._blender_audit_limits_path = launch.limits_path
        self._blender_audit_report_path = launch.report_path
        self._blender_audit_done_path = launch.done_path
        self.blender_audit_btn.setEnabled(False)
        self.blender_audit_btn.setText("Blender Audit Running...")
        self.blender_audit_timer.start()

    def _check_blender_audit_finished(self) -> None:
        process = self._blender_audit_process
        if process is None:
            self.blender_audit_timer.stop()
            return

        if self._blender_audit_marker_exists():
            if process.poll() is None:
                try:
                    process.terminate()
                except Exception:
                    pass
            self._finish_blender_audit(success=True)
            return

        return_code = process.poll()
        if return_code is None:
            return

        self._finish_blender_audit(success=(return_code == 0), return_code=return_code)

    def _blender_audit_marker_exists(self) -> bool:
        return bool(
            self._blender_audit_done_path
            and self._blender_audit_limits_path
            and self._blender_audit_report_path
            and os.path.isfile(self._blender_audit_done_path)
            and os.path.isfile(self._blender_audit_limits_path)
            and os.path.isfile(self._blender_audit_report_path)
        )

    def _finish_blender_audit(
        self,
        success: bool,
        return_code: int | None = None,
    ) -> None:
        self.blender_audit_timer.stop()
        self._blender_audit_process = None
        self.blender_audit_btn.setEnabled(True)
        self.blender_audit_btn.setText("Run Blender Shape Audit")

        if not success:
            self._error(
                "Blender audit failed",
                f"Blender audit exited with code {return_code}.\n\n"
                "Check Blender's console for details.",
            )
            return

        self._show_blender_audit_results()

    def _show_blender_audit_results(self) -> None:
        path = self._blender_audit_limits_path
        if not path:
            self._error("Blender audit finished", "No result path was recorded.")
            return

        try:
            with open(path, "r", encoding="utf-8") as fh:
                limits = json.load(fh)
        except FileNotFoundError:
            self._error(
                "Blender audit finished",
                f"The audit finished, but no limits file was found:\n{path}",
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._error("Could not read audit results", str(exc))
            return

        if not limits:
            QMessageBox.information(
                self,
                "Blender audit results",
                "No shape keys needed limiting.\n\n"
                f"Report:\n{self._blender_audit_report_path or path}",
            )
            return

        rows = []
        for name in sorted(limits):
            limit = limits[name].get("limit", 100.0)
            rows.append(f"{name}: {limit:.1f}%")

        shown = "\n".join(rows[:30])
        if len(rows) > 30:
            shown += f"\n... and {len(rows) - 30} more"

        result = QMessageBox.question(
            self,
            "Blender audit results",
            "Recommended FaceBridge limits:\n\n"
            f"{shown}\n\n"
            f"Limits JSON:\n{path}\n\n"
            "Apply these limits to the current FaceBridge profile now?",
        )
        if result == QMessageBox.Yes:
            self._apply_blender_audit_limits(limits)

    def _apply_blender_audit_limits(self, limits: dict) -> None:
        changed = 0
        for name, settings in limits.items():
            if name not in self.mapper.profile or not isinstance(settings, dict):
                continue
            if "limit" not in settings:
                continue
            self.mapper.profile[name]["limit"] = float(settings["limit"])
            changed += 1

        try:
            self.mapper.save(self.profile_path)
            QMessageBox.information(
                self,
                "Limits applied",
                f"Applied {changed} shape-key limits to:\n{self.profile_path}",
            )
        except Exception as exc:  # noqa: BLE001
            self._error("Could not save profile", str(exc))

    # ------------------------------------------------------------- per-frame
    def _on_frame(self) -> None:
        if self.capture is None or self.tracker is None:
            return

        ok, frame = self.capture.read()
        if not ok or frame is None:
            # Transient read failure; skip this tick.
            return

        # Mirror horizontally so the preview feels like a mirror (toggleable).
        if self.mirror_check.isChecked():
            frame = cv2.flip(frame, 1)

        result = self.tracker.process(frame)

        # Update face-detected indicator.
        if result.face_detected:
            self._set_card(self.face_label, "Yes", COL_SUCCESS)
        else:
            self._set_card(self.face_label, "No", COL_DANGER)

        # 1) Keep the raw 0..1 values for the calibration wizard to sample.
        self.last_raw = result.blendshapes
        # 1b) Record the raw tracker output (pre-calibration) for offline
        #     post-processing. Head pose is captured raw too, regardless of the
        #     live SEND_HEAD_ROTATION setting.
        if self.recorder.is_recording:
            self.recorder.add(
                result.blendshapes,
                result.head_rotation,
                result.head_translation,
            )
            self.record_btn.setText(f"⏹  Stop Recording  ({self.recorder.frame_count})")
        # 2) Calibration mapper does it all: neutral/max remap, deadzone,
        #    gamma, gain, per-shape smoothing, blink curve, conflict fixes ->
        #    final 0..100 values. The Smoothing/Expression sliders feed it.
        outgoing = self.mapper.apply(result.blendshapes)
        outgoing = average_eye_pairs(outgoing)
        if self.sanity_check.isChecked():
            outgoing = self.sanity_filter.apply(outgoing)
        else:
            self.sanity_filter.reset()

        # 3) Head pose: smooth + calibrate, but only stream it when enabled
        #     (off by default — Faceit's head handling is buggy). When disabled
        #     we pass None so the sender uses a fixed neutral head.
        if SEND_HEAD_ROTATION:
            head_rot, head_trans = self._process_head(result)
        else:
            head_rot, head_trans = None, None

        # 5) Stream to Faceit if enabled.
        if self.send_check.isChecked():
            if self.sender.send(outgoing, head_rot, head_trans):
                self._packets_sent += 1
                self._set_card(
                    self.send_status,
                    f"{self.sender.host}:{self.sender.port}  ({self._packets_sent})",
                    COL_SUCCESS,
                )
            else:
                self._set_card(self.send_status, "Send failed", COL_DANGER)

        # 6) UI updates.
        if self.wireframe is not None:
            self.wireframe.set_data(
                result.landmarks,
                outgoing,
                result.face_detected,
                result.landmarks_3d,
                result.head_rotation_matrix,
            )
        # Optionally black out everything around the face (privacy / clean BG).
        # Done after tracking so it only affects the displayed preview, and
        # before the overlay so the mesh stays visible on the masked frame.
        if self.mask_check.isChecked():
            frame = mask_around_face(frame, result.landmarks)
        # Overlay the same mesh on the live video so tracking accuracy is
        # visible directly (drawn after tracking, before display).
        if self.overlay_check.isChecked() and result.landmarks:
            draw_mesh_on_frame(frame, result.landmarks)
        self._show_frame(frame)
        self._update_fps()

    def _process_head(self, result):
        """Smooth the head pose and apply neutral calibration to rotation.

        Returns (rotation, translation) tuples ready for the sender.
        """
        rx, ry, rz = result.head_rotation
        tx, ty, tz = result.head_translation
        sm = self.head_smoother.smooth(
            {"rx": rx, "ry": ry, "rz": rz, "tx": tx, "ty": ty, "tz": tz}
        )
        self.last_head_rotation = (sm["rx"], sm["ry"], sm["rz"])
        # Subtract neutral so "facing forward" after calibration reads as 0.
        nx, ny, nz = self.neutral_head
        rotation = (sm["rx"] - nx, sm["ry"] - ny, sm["rz"] - nz)
        translation = (sm["tx"], sm["ty"], sm["tz"])
        return rotation, translation

    # ----------------------------------------------------------------- utils
    def _update_sender_target(self) -> None:
        host = self.ip_input.text().strip() or DEFAULT_IP
        try:
            port = int(self.port_input.text().strip())
        except ValueError:
            port = DEFAULT_PORT
            self.port_input.setText(str(DEFAULT_PORT))
        self.sender.set_target(host, port)

    def _on_send_toggled(self, _state: int) -> None:
        # Refresh target whenever streaming is toggled on, so edits to the
        # IP/port fields take effect without restarting tracking.
        if self.send_check.isChecked():
            self._update_sender_target()
            self._packets_sent = 0
            self._set_card(
                self.send_status,
                f"{self.sender.host}:{self.sender.port} …",
                COL_SUCCESS,
            )
        else:
            self._set_card(self.send_status, "Off", COL_MUTED)

    def _show_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(image).scaled(
            self.preview.width(),
            self.preview.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.preview.setPixmap(pix)

    def _update_fps(self) -> None:
        self._frame_count += 1
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 0.5:
            fps = self._frame_count / elapsed
            self._set_card(self.fps_label, f"{fps:.0f}")
            self._frame_count = 0
            self._last_fps_time = now

    def _error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    # --------------------------------------------------------------- cleanup
    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.stop_tracking()
        self.sender.close()
        super().closeEvent(event)
