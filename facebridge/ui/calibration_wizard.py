"""Expression Calibration wizard.

Guides the user through a short sequence of poses (neutral + key expressions),
records ~2s of tracking per pose, and writes the results into the calibration
profile via the CalibrationMapper:

  * Neutral Face   -> median of ALL shapes becomes each shape's "neutral".
  * Each expression-> peak of that group's shapes becomes their "max".

Design notes (accessibility):
  * It does NOT auto-advance. The user reads the pose at their own pace and
    presses "Start" to begin each recording. Large text + a big emoji make the
    pose recognisable without reading fine print.
  * Recording start/end are signalled with strong, full-width colour banners
    and a big countdown, so it's obvious when to hold and when to relax.

It samples live tracking values through a callback supplied by the main window,
so tracking must already be running when the wizard opens.
"""

from __future__ import annotations

import statistics
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from utils.calibration_mapper import EXPRESSION_GROUPS

# (title, instruction, group key or None for neutral, visual cue)
STEPS: list[tuple[str, str, str | None, str]] = [
    ("Neutral", "Entspanne dein Gesicht komplett und schau geradeaus.",
     None, ":|"),
    ("Mund oeffnen", "Oeffne den Mund so weit wie angenehm.",
     "Open Mouth", ":O"),
    ("Zaehne zeigen", "Zeige die Zaehne: Lippen hoch/runter ziehen, Kiefer nur leicht offen.",
     "Show Teeth", ":-E"),
    ("Laecheln", "Laechle so breit du kannst.",
     "Smile", ":D"),
    ("Mundwinkel runter", "Zieh die Mundwinkel nach unten (muerrisch).",
     "Frown", ":("),
    ("Augenbrauen hoch", "Zieh beide Augenbrauen nach oben.",
     "Raise Brows", "^_^"),
    ("Linkes Auge zu", "Schliesse nur dein LINKES Auge (zwinkern).",
     "Blink Left", ";)"),
    ("Rechtes Auge zu", "Schliesse nur dein RECHTES Auge (zwinkern).",
     "Blink Right", ";P"),
    ("Augen zukneifen", "Kneife beide Augen fest zusammen.",
     "Squint", "><"),
    ("Backen aufblasen", "Blase beide Backen mit Luft auf.",
     "Puff Cheeks", ":P"),
    ("Kussmund", "Spitze die Lippen wie fuer einen Kuss.",
     "Pucker / Kiss Mouth", ":*"),
    ("Linksansicht", "Drehe den Kopf leicht nach LINKS und schiebe Kiefer/Mund zur linken Seite.",
     "Left View", "<-"),
    ("Rechtsansicht", "Drehe den Kopf leicht nach RECHTS und schiebe Kiefer/Mund zur rechten Seite.",
     "Right View", "->"),
]

COUNTDOWN_SECONDS = 3.0   # big 3-2-1 so you can assume the pose
RECORD_SECONDS = 2.0      # how long each pose is sampled
CAPTURED_SECONDS = 1.2    # green "saved" confirmation
TICK_MS = 33              # ~30 Hz sampling

# Banner shades per phase. Monochrome: phases are distinguished by greyscale
# value (and the banner text), not hue, to match the app's black/white theme.
_C_READY = "#2b2f38"   # idle / waiting
_C_COUNT = "#41464f"   # counting down
_C_REC = "#5c616b"     # recording (active)
_C_DONE = "#757a83"    # captured / done


class CalibrationWizard(QDialog):
    def __init__(self, sample_fn, mapper, profile_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Expression Calibration")
        self.setModal(True)
        self.resize(520, 480)

        self._sample_fn = sample_fn      # () -> dict[name, 0..1]
        self._mapper = mapper
        self._profile_path = profile_path

        self._step = 0
        self._phase = "intro"            # intro|ready|countdown|record|captured|done
        self._phase_start = 0.0
        self._samples: list[dict[str, float]] = []
        self._neutral: dict[str, float] = {}
        self._maxes: dict[str, float] = {}

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    # ---------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        self.counter = QLabel("Expression Calibration")
        self.counter.setStyleSheet("color:#9a9da3; font-size:13px;")
        self.counter.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.counter)

        # Big emoji as a language-free visual cue for the pose.
        self.emoji = QLabel("✨")
        self.emoji.setAlignment(Qt.AlignCenter)
        self.emoji.setStyleSheet("font-size:96px;")
        lay.addWidget(self.emoji)

        # Big pose name.
        self.title = QLabel("Expression-Kalibrierung")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet("font-size:26px; font-weight:800; color:#fff;")
        self.title.setWordWrap(True)
        lay.addWidget(self.title)

        # Big instruction text.
        self.instruction = QLabel(
            "Du hältst nacheinander ein paar kurze Posen.\n"
            "Du startest jede Pose selbst — lies in Ruhe, dann auf Start drücken."
        )
        self.instruction.setAlignment(Qt.AlignCenter)
        self.instruction.setWordWrap(True)
        self.instruction.setStyleSheet("font-size:18px; color:#d7d9dd;")
        lay.addWidget(self.instruction)

        # Full-width status banner — the main start/stop signal.
        self.banner = QLabel("Bereit?")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setMinimumHeight(64)
        self._set_banner("Drücke „Start", _C_READY)
        lay.addWidget(self.banner)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setMinimumHeight(16)
        lay.addWidget(self.progress)

        lay.addStretch(1)

        row = QHBoxLayout()
        self.cancel_btn = QPushButton("Abbrechen")
        self.cancel_btn.clicked.connect(self.reject)
        self.action_btn = QPushButton("▶  Kalibrierung starten")
        self.action_btn.setObjectName("primary")
        self.action_btn.setMinimumHeight(44)
        self.action_btn.clicked.connect(self._on_action)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.action_btn, stretch=1)
        lay.addLayout(row)

    def _set_banner(self, text: str, color: str) -> None:
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"background:{color}; color:#fff; font-size:22px; font-weight:800;"
            "border-radius:4px;"
        )

    # ----------------------------------------------------------- state machine
    def _on_action(self) -> None:
        """The single big button: starts the wizard, then each pose, then done."""
        if self._phase == "intro":
            self._step = 0
            self._neutral = {}
            self._maxes = {}
            self._enter_ready()
        elif self._phase == "ready":
            self._begin_countdown()
        elif self._phase == "done":
            self.accept()

    def _enter_ready(self) -> None:
        """Show the upcoming pose and wait for the user to press Start."""
        self._timer.stop()
        self._phase = "ready"
        title, instruction, _group, emoji = STEPS[self._step]
        self.counter.setText(f"Pose {self._step + 1} von {len(STEPS)}")
        self.emoji.setText(emoji)
        self.title.setText(title)
        self.instruction.setText(instruction)
        self._set_banner("Bereit? Dann „Start drücken", _C_READY)
        self.progress.setValue(0)
        self.action_btn.setEnabled(True)
        self.action_btn.setText("▶  Start")

    def _begin_countdown(self) -> None:
        self._phase = "countdown"
        self._phase_start = time.monotonic()
        self._samples = []
        self.action_btn.setEnabled(False)
        self.action_btn.setText("…")
        self._tick()  # immediate visual update
        self._timer.start(TICK_MS)

    def _tick(self) -> None:
        now = time.monotonic()
        elapsed = now - self._phase_start

        if self._phase == "countdown":
            remaining = COUNTDOWN_SECONDS - elapsed
            n = max(1, int(remaining) + 1)
            self._set_banner(f"Gleich geht's los …  {n}", _C_COUNT)
            self.progress.setValue(0)
            if elapsed >= COUNTDOWN_SECONDS:
                self._phase = "record"
                self._phase_start = now
            return

        if self._phase == "record":
            frac = min(1.0, elapsed / RECORD_SECONDS)
            self.progress.setValue(int(frac * 100))
            self._set_banner("●  AUFNAHME — Pose HALTEN", _C_REC)
            sample = self._sample_fn()
            if sample:
                self._samples.append(dict(sample))
            if elapsed >= RECORD_SECONDS:
                self._process_step()
                self._phase = "captured"
                self._phase_start = now
                self.progress.setValue(100)
                self._set_banner("✓  GESPEICHERT", _C_DONE)
            return

        if self._phase == "captured":
            if elapsed >= CAPTURED_SECONDS:
                self._timer.stop()
                self._advance()
            return

    def _process_step(self) -> None:
        _title, _instruction, group, _emoji = STEPS[self._step]
        if not self._samples:
            return
        if group is None:
            names: set[str] = set()
            for s in self._samples:
                names.update(s.keys())
            for name in names:
                vals = [s.get(name, 0.0) for s in self._samples]
                self._neutral[name] = float(statistics.median(vals))
        else:
            for name in EXPRESSION_GROUPS[group]:
                peak = max((s.get(name, 0.0) for s in self._samples), default=0.0)
                self._maxes[name] = max(self._maxes.get(name, 0.0), float(peak))

    def _advance(self) -> None:
        self._step += 1
        if self._step >= len(STEPS):
            self._finish()
        else:
            self._enter_ready()

    def _finish(self) -> None:
        self._timer.stop()
        self._phase = "done"
        if self._neutral:
            self._mapper.set_neutral(self._neutral)
        if self._maxes:
            self._mapper.set_max(self._maxes)
        try:
            self._mapper.save(self._profile_path)
            saved = True
        except Exception as exc:  # noqa: BLE001
            saved = False
            self.instruction.setText(f"Kalibriert, aber Speichern fehlgeschlagen:\n{exc}")
        self.counter.setText(f"{len(STEPS)} von {len(STEPS)} Posen")
        self.emoji.setText("🎉")
        self.title.setText("Fertig kalibriert!")
        if saved:
            self.instruction.setText(
                "Neutralgesicht und Ausdrucksumfang wurden erfasst und "
                "gespeichert. Das Tracking sollte jetzt stabiler und "
                "ausdrucksstärker sein."
            )
        self._set_banner("✓  Profil gespeichert", _C_DONE)
        self.progress.setValue(100)
        self.cancel_btn.setEnabled(False)
        self.action_btn.setEnabled(True)
        self.action_btn.setText("Schließen")

    def closeEvent(self, event):  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)
