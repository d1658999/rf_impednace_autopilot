from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

SweepType = Literal["linear", "log"]


@dataclass(frozen=True)
class SimulationSetupState:
    sweep_type: SweepType
    start_frequency_hz: float
    stop_frequency_hz: float
    points: int


class SimulationSetupPanel(QWidget):
    """S-parameter simulation setup controls."""

    state_changed = pyqtSignal(object)
    simulate_requested = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._sweep_type = QComboBox()
        self._sweep_type.addItems(["linear", "log"])

        self._start_frequency_hz = QDoubleSpinBox()
        self._start_frequency_hz.setDecimals(0)
        self._start_frequency_hz.setRange(1.0, 1e15)
        self._start_frequency_hz.setSingleStep(1e6)
        self._start_frequency_hz.setValue(1e6)
        self._start_frequency_hz.setSuffix(" Hz")

        self._stop_frequency_hz = QDoubleSpinBox()
        self._stop_frequency_hz.setDecimals(0)
        self._stop_frequency_hz.setRange(1.0, 1e15)
        self._stop_frequency_hz.setSingleStep(1e6)
        self._stop_frequency_hz.setValue(1e9)
        self._stop_frequency_hz.setSuffix(" Hz")

        self._points = QSpinBox()
        self._points.setRange(2, 20001)
        self._points.setSingleStep(1)
        self._points.setValue(401)

        self._simulate_button = QPushButton("Simulate")

        self._build_layout()
        self._wire_events()
        self._emit_state_changed()

    def current_state(self) -> SimulationSetupState:
        sweep_raw = self._sweep_type.currentText()
        sweep_type: SweepType = "log" if sweep_raw == "log" else "linear"
        return SimulationSetupState(
            sweep_type=sweep_type,
            start_frequency_hz=float(self._start_frequency_hz.value()),
            stop_frequency_hz=float(self._stop_frequency_hz.value()),
            points=int(self._points.value()),
        )

    def set_sweep_defaults(self, *, start_hz: float, stop_hz: float, points: int | None = None) -> None:
        start = max(1.0, float(start_hz))
        stop = max(start, float(stop_hz))
        bounded_points = int(self._points.value()) if points is None else int(points)
        bounded_points = max(2, min(20001, bounded_points))

        widgets = (self._start_frequency_hz, self._stop_frequency_hz, self._points)
        for widget in widgets:
            widget.blockSignals(True)
        self._start_frequency_hz.setValue(start)
        self._stop_frequency_hz.setValue(stop)
        self._points.setValue(bounded_points)
        for widget in widgets:
            widget.blockSignals(False)
        self._emit_state_changed()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        group = QGroupBox("Simulation Setup")
        form = QFormLayout(group)
        form.addRow("Sweep Type", self._sweep_type)
        form.addRow("Start Frequency", self._start_frequency_hz)
        form.addRow("Stop Frequency", self._stop_frequency_hz)
        form.addRow("Points", self._points)
        root.addWidget(group)
        root.addWidget(self._simulate_button)
        root.addStretch(1)

    def _wire_events(self) -> None:
        self._sweep_type.currentIndexChanged.connect(self._emit_state_changed)
        self._start_frequency_hz.valueChanged.connect(self._emit_state_changed)
        self._stop_frequency_hz.valueChanged.connect(self._emit_state_changed)
        self._points.valueChanged.connect(self._emit_state_changed)
        self._simulate_button.clicked.connect(self._on_simulate_clicked)

    def _emit_state_changed(self) -> None:
        self.state_changed.emit(self.current_state())

    def _on_simulate_clicked(self) -> None:
        self.simulate_requested.emit(self.current_state())
