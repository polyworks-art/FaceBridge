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
    QSlider,
    QVBoxLayout,
    QWidget,
)

from streaming.ifacialmocap_sender import IFacialMocapSender
from tracker.mediapipe_tracker import FaceTracker, ModelMissingError
from ui.calibration_wizard import CalibrationWizard
from ui.face_wireframe import FaceWireframeWidget, draw_mesh_on_frame
from utils.calibration_mapper import CalibrationMapper, default_profile_path
from utils.arkit_names import ARKIT_BLENDSHAPES
from utils.blender_launcher import start_shape_key_audit
from utils.sanity_filter import ExpressionSanityFilter
from utils.smoothing import OneEuroSmoother

# How many camera indices to probe when populating the dropdown.
MAX_CAMERAS_TO_PROBE = 5

DEFAULT_IP = "127.0.0.1"
DEFAULT_PORT = 49983

# Head rotation is computed by the tracker but NOT sent by default: Faceit's
# iFacialMocap head handling is buggy and made the result worse. Set this to
# True to re-enable streaming head pose (and tune the signs in the sender).
SEND_HEAD_ROTATION = False

# Dark theme. Kept as one string so the whole window has a consistent look.
DARK_QSS = """
QWidget { background: #1e1f22; color: #e3e5e8;
          font-family: 'Segoe UI', sans-serif; font-size: 13px; }
QGroupBox { background: #2b2d31; border: 1px solid #3a3c41;
            border-radius: 8px; margin-top: 14px; padding: 10px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px;
                   color: #b6b9be; font-weight: 600; }
QLabel { background: transparent; }
QPushButton { background: #3a3c41; border: none; border-radius: 6px;
              padding: 8px 12px; color: #f2f3f5; }
QPushButton:hover { background: #45474d; }
QPushButton:disabled { background: #2a2b2e; color: #6b6d72; }
QPushButton#primary { background: #5865f2; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #6975f5; }
QPushButton#danger { background: #4a2b30; color: #f5a3ad; }
QPushButton#danger:hover { background: #5c343a; }
QComboBox, QLineEdit { background: #1e1f22; border: 1px solid #3a3c41;
                       border-radius: 6px; padding: 6px 8px; }
QComboBox:focus, QLineEdit:focus { border: 1px solid #5865f2; }
QComboBox QAbstractItemView { background: #2b2d31; selection-background-color: #5865f2; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px;
                       border: 1px solid #5a5c61; background: #1e1f22; }
QCheckBox::indicator:checked { background: #5865f2; border: 1px solid #5865f2; }
QSlider::groove:horizontal { height: 4px; background: #3a3c41; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #5865f2; border-radius: 2px; }
QSlider::handle:horizontal { background: #f2f3f5; width: 14px; height: 14px;
                             margin: -6px 0; border-radius: 7px; }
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
        self.resize(900, 640)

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

        self.setStyleSheet(DARK_QSS)
        self._build_ui()
        self._refresh_cameras()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        root.addLayout(self._build_left_panel(), stretch=2)
        root.addLayout(self._build_right_panel(), stretch=1)

    def _build_left_panel(self) -> QVBoxLayout:
        left = QVBoxLayout()
        left.setSpacing(10)

        title = QLabel("FaceBridge")
        title.setStyleSheet("font-size:20px; font-weight:700; color:#fff;")
        subtitle = QLabel("Webcam → Blender Faceit (iFacialMocap)")
        subtitle.setStyleSheet("color:#9a9da3;")
        left.addWidget(title)
        left.addWidget(subtitle)

        # Video preview with a framed, rounded look.
        self.preview = QLabel("Press “Start Tracking”")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet(
            "background:#111214; color:#6b6d72; border:1px solid #3a3c41;"
            "border-radius:10px;"
        )
        left.addWidget(self.preview, stretch=1)

        # Status cards row.
        cards = QHBoxLayout()
        cards.setSpacing(10)
        self.fps_label = self._status_card("FPS", "--")
        self.face_label = self._status_card("Face", "No", "#d83c3c")
        self.send_status = self._status_card("Streaming", "Off", "#9a9da3")
        cards.addWidget(self.fps_label["box"])
        cards.addWidget(self.face_label["box"])
        cards.addWidget(self.send_status["box"], stretch=1)
        left.addLayout(cards)
        return left

    def _status_card(self, title: str, value: str, color: str = "#e3e5e8") -> dict:
        """A small framed card with a title and a coloured value label."""
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background:#2b2d31; border:1px solid #3a3c41;"
            "border-radius:8px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        t = QLabel(title.upper())
        t.setStyleSheet("color:#8a8d93; font-size:10px; font-weight:600;")
        v = QLabel(value)
        v.setStyleSheet(f"color:{color}; font-size:15px; font-weight:600;")
        lay.addWidget(t)
        lay.addWidget(v)
        return {"box": box, "value": v}

    def _set_card(self, card: dict, text: str, color: str = "#e3e5e8") -> None:
        card["value"].setText(text)
        card["value"].setStyleSheet(
            f"color:{color}; font-size:15px; font-weight:600;"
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

        opts = QHBoxLayout()
        self.mirror_check = QCheckBox("Mirror")
        self.mirror_check.setChecked(True)
        self.overlay_check = QCheckBox("Mesh overlay")
        self.overlay_check.setChecked(True)
        self.sanity_check = QCheckBox("Sanity filter")
        self.sanity_check.setChecked(True)
        opts.addWidget(self.mirror_check)
        opts.addWidget(self.overlay_check)
        opts.addWidget(self.sanity_check)
        opts.addStretch(1)
        tv.addLayout(opts)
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
        tg.setSpacing(4)
        self.smooth_value_lbl = QLabel()
        tg.addLayout(self._slider_row(
            "Smoothing", 0, 100, 25, self._on_smoothing_changed,
            self.smooth_value_lbl))
        self.expr_value_lbl = QLabel()
        tg.addLayout(self._slider_row(
            "Expression", 50, 200, 100, self._on_expression_changed,
            self.expr_value_lbl))
        right.addWidget(tune)

        # --- Face rig preview ---
        prev = QGroupBox("Face Rig Preview")
        pv = QVBoxLayout(prev)
        self.wireframe = FaceWireframeWidget()
        pv.addWidget(self.wireframe)
        right.addWidget(prev, stretch=1)
        return right

    def _slider_row(self, label, lo, hi, val, on_change, value_label) -> QVBoxLayout:
        col = QVBoxLayout()
        head = QHBoxLayout()
        name = QLabel(label)
        value_label.setStyleSheet("color:#9a9da3;")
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
        self.camera_combo.setEnabled(False)

        # ~60 FPS tick; actual rate is limited by camera + MediaPipe.
        self._last_fps_time = time.time()
        self._frame_count = 0
        self.timer.start(16)

    def stop_tracking(self) -> None:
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
        self.camera_combo.setEnabled(True)
        self._set_card(self.face_label, "No", "#d83c3c")
        self._set_card(self.fps_label, "--")
        self._set_card(self.send_status, "Off", "#9a9da3")
        self.preview.setText("Press “Start Tracking”")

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
        status_label.setStyleSheet("color:#9a9da3;")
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
            self._set_card(self.face_label, "Yes", "#3ba55d")
        else:
            self._set_card(self.face_label, "No", "#d83c3c")

        # 1) Keep the raw 0..1 values for the calibration wizard to sample.
        self.last_raw = result.blendshapes
        # 2) Calibration mapper does it all: neutral/max remap, deadzone,
        #    gamma, gain, per-shape smoothing, blink curve, conflict fixes ->
        #    final 0..100 values. The Smoothing/Expression sliders feed it.
        outgoing = self.mapper.apply(result.blendshapes)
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
                    "#3ba55d",
                )
            else:
                self._set_card(self.send_status, "Send failed", "#d83c3c")

        # 6) UI updates.
        self.wireframe.set_data(
            result.landmarks,
            outgoing,
            result.face_detected,
            result.landmarks_3d,
            result.head_rotation_matrix,
        )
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
                "#3ba55d",
            )
        else:
            self._set_card(self.send_status, "Off", "#9a9da3")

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
