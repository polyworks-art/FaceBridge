"""Take editor: curve graph with brush sculpting, smoothing and region gating.

Opens on the *cleaned* frames produced by ``take_processor.process_take`` (each
frame is {"t", "values": {shape: 0..100}, ...}). It shows every active shape as
a curve over the timeline and lets you reshape the selected curve directly:

  * Sculpt — drag on the curve to pull it toward the cursor; nearby samples
             follow with a soft brush falloff, so the curve deforms dynamically.
  * Smooth — drag to locally average out jitter (plus a one-click whole-channel
             smooth).
  * Region — drag to mark where a shape is ACTIVE; outside its regions the
             value fades to 0 (a shape with no regions is left untouched).

Editing is direct on the dense per-frame curve (no sparse keyframes); values are
clamped to each shape's output cap. On accept it returns the reshaped/gated
frames, ready to replay to Faceit.
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from utils.arkit_names import ARKIT_BLENDSHAPES
from utils.calibration_mapper import OUTPUT_LIMITS
from utils.take_processor import _savgol_filter, _odd

ACTIVE_THRESHOLD = 2.0   # shapes peaking above this (0..100) are listed/editable
EDGE_FADE_S = 0.05       # region gate ramp at edges, seconds
UNDO_LIMIT = 60


def shape_cap(mapper, name: str) -> float:
    """Effective output cap (0..100) for a shape, matching the live limiter."""
    profile_limit = mapper.profile.get(name, {}).get("limit", 100.0)
    hard_limit = OUTPUT_LIMITS.get(name, 100.0)
    return max(0.0, min(float(profile_limit), float(hard_limit), 100.0))


def gate_factor(t: float, regions: list[list[float]], fade: float = EDGE_FADE_S) -> float:
    """0..1 gate for time t given active regions, with linear edge fades."""
    if not regions:
        return 1.0
    best = 0.0
    for a, b in regions:
        if a <= t <= b:
            f = 1.0
        elif a - fade < t < a:
            f = (t - (a - fade)) / fade
        elif b < t < b + fade:
            f = 1.0 - (t - b) / fade
        else:
            f = 0.0
        if f > best:
            best = f
    return best


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    window = _odd(max(3, window))
    if window >= len(y):
        return np.full_like(y, float(y.mean()))
    half = window // 2
    padded = np.pad(y, half, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


class CurveGraph(QWidget):
    """Draws shape curves and edits the selected one (sculpt/smooth/region)."""

    regionsChanged = Signal()

    def __init__(self, frames: list[dict], active_names: list[str], mapper):
        super().__init__()
        self.setMinimumSize(560, 300)
        self.setMouseTracking(True)
        self._frames = frames
        self._mapper = mapper
        self._active = active_names
        self._times = np.array([float(f["t"]) for f in frames], dtype=float)
        self._t0 = float(self._times[0]) if len(self._times) else 0.0
        self._t1 = float(self._times[-1]) if len(self._times) else 1.0
        if self._t1 <= self._t0:
            self._t1 = self._t0 + 1.0
        # Original (for reset) and editable working curves, per shape.
        self._orig = {
            n: np.array([float(f["values"].get(n, 0.0)) for f in frames], float)
            for n in active_names
        }
        self._curves = {n: self._orig[n].copy() for n in active_names}
        self._caps = {n: shape_cap(mapper, n) for n in active_names}
        self.regions: dict[str, list[list[float]]] = {n: [] for n in active_names}
        self.selected: str | None = active_names[0] if active_names else None

        # Tools / brush.
        self.tool = "sculpt"          # "sculpt" | "smooth" | "region"
        self.radius_px = 60.0
        self.strength = 0.30          # 0..1 per-move ease
        self._dragging = False
        self._cursor: QPointF | None = None
        self._region_start: float | None = None
        self._undo: list[tuple[str, np.ndarray]] = []

    # ----------------------------------------------------------- public API
    def set_channel(self, name: str) -> None:
        self.selected = name
        self.regions.setdefault(name, [])
        self.update()

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self.update()

    def reset_channel(self) -> None:
        if self.selected:
            self._push_undo()
            self._curves[self.selected] = self._orig[self.selected].copy()
            self.update()

    def smooth_channel(self) -> None:
        """One-click gentle whole-channel lookahead smooth."""
        if not self.selected:
            return
        self._push_undo()
        y = self._curves[self.selected]
        win = _odd(max(5, len(y) // 40))
        self._curves[self.selected] = np.clip(
            _savgol_filter(y, win, 2), 0.0, self._caps[self.selected]
        )
        self.update()

    def undo(self) -> None:
        if not self._undo:
            return
        name, arr = self._undo.pop()
        self._curves[name] = arr
        self.regionsChanged.emit()
        self.update()

    def clear_channel_regions(self) -> None:
        if self.selected:
            self.regions[self.selected] = []
            self.regionsChanged.emit()
            self.update()

    def remove_region(self, index: int) -> None:
        if self.selected and 0 <= index < len(self.regions.get(self.selected, [])):
            self.regions[self.selected].pop(index)
            self.regionsChanged.emit()
            self.update()

    def _push_undo(self) -> None:
        if self.selected is None:
            return
        self._undo.append((self.selected, self._curves[self.selected].copy()))
        if len(self._undo) > UNDO_LIMIT:
            self._undo.pop(0)

    # ------------------------------------------------------------- geometry
    def _plot_rect(self):
        m_l, m_r, m_t, m_b = 44, 14, 14, 24
        return m_l, m_t, self.width() - m_l - m_r, self.height() - m_t - m_b

    def _t_to_x(self, t: float) -> float:
        x0, _, w, _ = self._plot_rect()
        return x0 + (t - self._t0) / (self._t1 - self._t0) * w

    def _x_to_t(self, x: float) -> float:
        x0, _, w, _ = self._plot_rect()
        if w <= 0:
            return self._t0
        t = self._t0 + (x - x0) / w * (self._t1 - self._t0)
        return max(self._t0, min(self._t1, t))

    def _v_to_y(self, v: float) -> float:
        _, y0, _, h = self._plot_rect()
        return y0 + (1.0 - v / 100.0) * h

    def _y_to_v(self, y: float) -> float:
        _, y0, _, h = self._plot_rect()
        if h <= 0:
            return 0.0
        return max(0.0, min(100.0, (1.0 - (y - y0) / h) * 100.0))

    def _polyline(self, values: np.ndarray) -> QPolygonF:
        _, _, w, _ = self._plot_rect()
        n = len(values)
        step = max(1, n // max(1, int(w)))
        poly = QPolygonF()
        for i in range(0, n, step):
            poly.append(QPointF(self._t_to_x(self._times[i]), self._v_to_y(values[i])))
        if (n - 1) % step != 0:
            poly.append(QPointF(self._t_to_x(self._times[-1]), self._v_to_y(values[-1])))
        return poly

    # -------------------------------------------------------------- painting
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        x0, y0, w, h = self._plot_rect()
        p.fillRect(self.rect(), QColor("#0d0e11"))
        p.fillRect(x0, y0, w, h, QColor("#121419"))

        p.setPen(QPen(QColor("#23262f"), 1))
        for v in (0, 25, 50, 75, 100):
            y = self._v_to_y(v)
            p.drawLine(int(x0), int(y), int(x0 + w), int(y))
        p.setPen(QColor("#6f747d"))
        for v in (0, 50, 100):
            p.drawText(6, int(self._v_to_y(v)) + 4, f"{v}")

        if self.selected:
            for a, b in self.regions.get(self.selected, []):
                xa, xb = self._t_to_x(a), self._t_to_x(b)
                p.fillRect(int(xa), y0, int(xb - xa), h, QColor(230, 232, 236, 30))

        # Faint background curves.
        p.setPen(QPen(QColor("#3a3f49"), 1))
        for name in self._active:
            if name == self.selected:
                continue
            p.drawPolyline(self._polyline(self._curves[name]))

        # Cap line + bright selected curve.
        if self.selected:
            cap = self._caps[self.selected]
            if cap < 100.0:
                yc = self._v_to_y(cap)
                p.setPen(QPen(QColor("#50555f"), 1, Qt.DashLine))
                p.drawLine(int(x0), int(yc), int(x0 + w), int(yc))
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawPolyline(self._polyline(self._curves[self.selected]))

        # In-progress region drag.
        if self.tool == "region" and self._region_start is not None and self._cursor:
            a, b = sorted((self._region_start, self._x_to_t(self._cursor.x())))
            xa, xb = self._t_to_x(a), self._t_to_x(b)
            p.fillRect(int(xa), y0, int(xb - xa), h, QColor(230, 232, 236, 45))

        # Brush cursor indicator (sculpt/smooth).
        if self.tool in ("sculpt", "smooth") and self._cursor is not None:
            cx = self._cursor.x()
            p.setPen(QPen(QColor("#e6e8ec"), 1, Qt.DashLine))
            p.drawLine(int(cx - self.radius_px), int(self._cursor.y()),
                       int(cx + self.radius_px), int(self._cursor.y()))
            p.setPen(QPen(QColor("#9aa0a8"), 1))
            p.drawEllipse(self._cursor, 3, 3)

        p.end()

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:
        if self.selected is None or event.button() != Qt.LeftButton:
            return
        self._cursor = event.position()
        if self.tool == "region":
            self._region_start = self._x_to_t(event.position().x())
        else:
            self._push_undo()
            self._dragging = True
            self._apply_brush(event.position())
        self.update()

    def mouseMoveEvent(self, event) -> None:
        self._cursor = event.position()
        if self.tool == "region":
            if self._region_start is not None:
                self.update()
        elif self._dragging:
            self._apply_brush(event.position())
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.tool == "region" and self._region_start is not None and self.selected:
            a, b = sorted((self._region_start, self._x_to_t(event.position().x())))
            self._region_start = None
            if b - a >= 0.02:
                self._add_region(self.selected, a, b)
                self.regionsChanged.emit()
        self._dragging = False
        self.update()

    def leaveEvent(self, _event) -> None:
        self._cursor = None
        self.update()

    # ----------------------------------------------------------- edit logic
    def _apply_brush(self, pos: QPointF) -> None:
        name = self.selected
        if name is None:
            return
        curve = self._curves[name]
        cap = self._caps[name]
        cursor_t = self._x_to_t(pos.x())
        radius_t = self.radius_px / max(1.0, self._plot_rect()[2]) * (self._t1 - self._t0)
        lo = int(np.searchsorted(self._times, cursor_t - radius_t, "left"))
        hi = int(np.searchsorted(self._times, cursor_t + radius_t, "right"))
        if hi <= lo:
            return
        idx = np.arange(lo, hi)
        # Pixel-space falloff so the brush feels uniform on screen.
        xs = np.array([self._t_to_x(self._times[i]) for i in idx])
        u = np.clip(np.abs(xs - pos.x()) / self.radius_px, 0.0, 1.0)
        weight = (1.0 - u * u) ** 2 * self.strength

        if self.tool == "sculpt":
            target = self._y_to_v(pos.y())
            curve[idx] += (target - curve[idx]) * weight
        else:  # smooth
            win = _odd(max(3, int(len(idx) * 0.8)))
            avg = _moving_average(curve, win)
            curve[idx] += (avg[idx] - curve[idx]) * weight
        np.clip(curve, 0.0, cap, out=curve)

    def _add_region(self, name: str, a: float, b: float) -> None:
        regions = self.regions.setdefault(name, [])
        regions.append([a, b])
        regions.sort()
        merged: list[list[float]] = []
        for r in regions:
            if merged and r[0] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], r[1])
            else:
                merged.append(r)
        self.regions[name] = merged

    # ------------------------------------------------------------- results
    def edited_frames(self) -> list[dict]:
        out: list[dict] = []
        for idx, f in enumerate(self._frames):
            values = dict(f["values"])
            t = float(f["t"])
            for name in self._active:
                v = float(self._curves[name][idx])
                regs = self.regions.get(name)
                if regs:
                    v *= gate_factor(t, regs)
                values[name] = v
            out.append({**f, "values": values})
        return out


class TakeEditorDialog(QDialog):
    """Channel list + editable curve graph; returns reshaped frames on accept."""

    def __init__(self, cleaned_frames: list[dict], mapper, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Take — sculpt curves & regions")
        self.resize(980, 600)
        self._frames = cleaned_frames

        active = self._active_shapes(cleaned_frames) or ["jawOpen"]

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # Left: channel list.
        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(QLabel("Shapes (by activity)"))
        self.channel_list = QListWidget()
        for name in active:
            peak = max(float(f["values"].get(name, 0.0)) for f in cleaned_frames)
            item = QListWidgetItem(f"{name}   {peak:.0f}%")
            item.setData(Qt.UserRole, name)
            self.channel_list.addItem(item)
        self.channel_list.setCurrentRow(0)
        self.channel_list.currentRowChanged.connect(self._on_channel_changed)
        self.channel_list.setMinimumWidth(210)
        left.addWidget(self.channel_list, stretch=1)
        root.addLayout(left)

        # Right: toolbar + graph + regions + buttons.
        right = QVBoxLayout()
        right.setSpacing(10)

        self.graph = CurveGraph(cleaned_frames, active, mapper)
        self.graph.regionsChanged.connect(self._refresh_regions)

        right.addLayout(self._build_toolbar())
        hint = QLabel(
            "Sculpt: drag the curve toward the cursor. Smooth: drag to flatten "
            "jitter. Region: drag to mark where the shape is active."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8b9099; font-size:12px;")
        right.addWidget(hint)
        right.addWidget(self.graph, stretch=1)

        reg_row = QHBoxLayout()
        reg_row.setSpacing(8)
        self.region_list = QListWidget()
        self.region_list.setMaximumHeight(84)
        reg_row.addWidget(self.region_list, stretch=1)
        reg_btns = QVBoxLayout()
        reg_btns.setSpacing(6)
        self.remove_region_btn = QPushButton("Remove region")
        self.remove_region_btn.clicked.connect(self._remove_selected_region)
        self.clear_regions_btn = QPushButton("Clear regions")
        self.clear_regions_btn.clicked.connect(self.graph.clear_channel_regions)
        reg_btns.addWidget(self.remove_region_btn)
        reg_btns.addWidget(self.clear_regions_btn)
        reg_btns.addStretch(1)
        reg_row.addLayout(reg_btns)
        right.addLayout(reg_row)

        btns = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply")
        apply_btn.setObjectName("primary")
        apply_btn.clicked.connect(self.accept)
        btns.addStretch(1)
        btns.addWidget(cancel)
        btns.addWidget(apply_btn)
        right.addLayout(btns)
        root.addLayout(right, stretch=1)

        QShortcut(QKeySequence.Undo, self, activated=self.graph.undo)
        self._on_channel_changed(0)

    # --------------------------------------------------------------- toolbar
    def _build_toolbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.tool_group = QButtonGroup(self)
        for key, label in (("sculpt", "Sculpt"), ("smooth", "Smooth"), ("region", "Region")):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(key == "sculpt")
            b.clicked.connect(lambda _c, k=key: self.graph.set_tool(k))
            self.tool_group.addButton(b)
            bar.addWidget(b)
        bar.addSpacing(10)

        bar.addWidget(QLabel("Radius"))
        self.radius_slider = QSlider(Qt.Horizontal)
        self.radius_slider.setRange(10, 200)
        self.radius_slider.setValue(60)
        self.radius_slider.setFixedWidth(90)
        self.radius_slider.valueChanged.connect(
            lambda v: setattr(self.graph, "radius_px", float(v))
        )
        bar.addWidget(self.radius_slider)

        bar.addWidget(QLabel("Strength"))
        self.strength_slider = QSlider(Qt.Horizontal)
        self.strength_slider.setRange(5, 100)
        self.strength_slider.setValue(30)
        self.strength_slider.setFixedWidth(90)
        self.strength_slider.valueChanged.connect(
            lambda v: setattr(self.graph, "strength", v / 100.0)
        )
        bar.addWidget(self.strength_slider)
        bar.addStretch(1)

        self.smooth_ch_btn = QPushButton("Smooth channel")
        self.smooth_ch_btn.clicked.connect(self.graph.smooth_channel)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.graph.undo)
        self.reset_btn = QPushButton("Reset channel")
        self.reset_btn.clicked.connect(self.graph.reset_channel)
        bar.addWidget(self.smooth_ch_btn)
        bar.addWidget(self.undo_btn)
        bar.addWidget(self.reset_btn)
        return bar

    # ----------------------------------------------------------- behaviour
    @staticmethod
    def _active_shapes(frames: list[dict]) -> list[str]:
        peaks = []
        for name in ARKIT_BLENDSHAPES:
            peak = max((float(f["values"].get(name, 0.0)) for f in frames), default=0.0)
            if peak >= ACTIVE_THRESHOLD:
                peaks.append((peak, name))
        peaks.sort(reverse=True)
        return [name for _, name in peaks]

    def _current_channel(self) -> str | None:
        item = self.channel_list.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _on_channel_changed(self, _row: int) -> None:
        name = self._current_channel()
        if name:
            self.graph.set_channel(name)
        self._refresh_regions()

    def _refresh_regions(self) -> None:
        self.region_list.clear()
        name = self._current_channel()
        for a, b in self.graph.regions.get(name, []):
            self.region_list.addItem(f"{a:.2f}s  –  {b:.2f}s")

    def _remove_selected_region(self) -> None:
        row = self.region_list.currentRow()
        if row >= 0:
            self.graph.remove_region(row)

    def edited_frames(self) -> list[dict]:
        return self.graph.edited_frames()
