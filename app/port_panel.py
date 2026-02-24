from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

Topology = Literal["L", "Pi", "T"]
ComponentKind = Literal["C", "L"]

_TOPOLOGY_COUNT: dict[Topology, int] = {"L": 2, "Pi": 3, "T": 3}
_VALUE_MIN = 0.1
_VALUE_MAX = 1000.0
_VALUE_SCALE = 10


@dataclass(frozen=True)
class ManualComponent:
    index: int
    kind: ComponentKind
    value: float
    unit: Literal["pF", "nH"]


@dataclass(frozen=True)
class PortPanelState:
    port: int
    topology: Topology
    target_frequency_hz: float
    z0: float
    manual_components: tuple[ManualComponent, ...]


@dataclass(frozen=True)
class TuneResultView:
    components_text: str
    s11_magnitude: float
    vswr: float


@dataclass(frozen=True)
class TuneResultSnapshot:
    components_text: str
    s11_text: str
    vswr_text: str


class _ManualControlRow:
    def __init__(self, index: int) -> None:
        self.index = index
        self.kind = QComboBox()
        self.kind.addItems(["C", "L"])

        self.value = QDoubleSpinBox()
        self.value.setRange(_VALUE_MIN, _VALUE_MAX)
        self.value.setDecimals(1)
        self.value.setSingleStep(0.1)
        self.value.setValue(10.0)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(_VALUE_MIN * _VALUE_SCALE), int(_VALUE_MAX * _VALUE_SCALE))
        self.slider.setValue(int(self.value.value() * _VALUE_SCALE))

        self.unit = QLabel("pF")

    def as_component(self) -> ManualComponent:
        kind = self.kind.currentText()
        component_kind: ComponentKind = "L" if kind == "L" else "C"
        unit: Literal["pF", "nH"] = "nH" if component_kind == "L" else "pF"
        return ManualComponent(
            index=self.index,
            kind=component_kind,
            value=float(self.value.value()),
            unit=unit,
        )


class PortPanel(QWidget):
    auto_tune_requested = pyqtSignal(object)
    auto_tune_all_requested = pyqtSignal(object)
    state_changed = pyqtSignal(object)
    manual_components_changed = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._port_selector = QComboBox()
        self._port_selector.addItems(["1", "2", "3", "4"])

        self._topology_selector = QComboBox()
        self._topology_selector.addItems(["L", "Pi", "T"])

        self._target_frequency_hz = QDoubleSpinBox()
        self._target_frequency_hz.setRange(1.0, 1e12)
        self._target_frequency_hz.setDecimals(0)
        self._target_frequency_hz.setSingleStep(1e6)
        self._target_frequency_hz.setValue(1e9)
        self._target_frequency_hz.setSuffix(" Hz")

        self._z0_input = QDoubleSpinBox()
        self._z0_input.setRange(1.0, 1000.0)
        self._z0_input.setDecimals(2)
        self._z0_input.setValue(50.0)
        self._z0_input.setSuffix(" Ω")

        self._auto_tune_button = QPushButton("Auto-Tune")
        self._auto_tune_all_button = QPushButton("Auto-Tune All Ports")
        self._result_components = QTextEdit()
        self._result_components.setReadOnly(True)
        self._result_components.setPlaceholderText("Optimized C/L values will appear here.")

        self._s11_value = QLabel("-")
        self._vswr_value = QLabel("-")
        self._manual_rows = tuple(_ManualControlRow(index=i + 1) for i in range(3))

        self._build_layout()
        self._wire_events()
        self._apply_topology_visibility()
        self._emit_state_changed()

    def current_state(self) -> PortPanelState:
        topology = self._current_topology()
        return PortPanelState(
            port=int(self._port_selector.currentText()),
            topology=topology,
            target_frequency_hz=float(self._target_frequency_hz.value()),
            z0=float(self._z0_input.value()),
            manual_components=self._active_manual_components(topology),
        )

    def set_result(self, result: TuneResultView) -> None:
        self._result_components.setPlainText(result.components_text.strip())
        self._s11_value.setText(f"{result.s11_magnitude:.6f}")
        self._vswr_value.setText(f"{result.vswr:.3f}")

    def clear_result(self) -> None:
        self._result_components.clear()
        self._s11_value.setText("-")
        self._vswr_value.setText("-")

    def result_snapshot(self) -> TuneResultSnapshot:
        return TuneResultSnapshot(
            components_text=self._result_components.toPlainText().strip(),
            s11_text=self._s11_value.text(),
            vswr_text=self._vswr_value.text(),
        )

    def set_available_port_count(self, count: int) -> None:
        bounded = max(1, min(4, int(count)))
        current_value = int(self._port_selector.currentText()) if self._port_selector.count() else 1
        selected = min(current_value, bounded)

        self._port_selector.blockSignals(True)
        self._port_selector.clear()
        self._port_selector.addItems([str(index) for index in range(1, bounded + 1)])
        self._port_selector.setCurrentText(str(selected))
        self._port_selector.blockSignals(False)
        self._emit_state_changed()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)

        inputs_group = QGroupBox("Port & Target")
        inputs_form = QFormLayout(inputs_group)
        inputs_form.addRow("Port", self._port_selector)
        inputs_form.addRow("Topology", self._topology_selector)
        inputs_form.addRow("Target Frequency", self._target_frequency_hz)
        inputs_form.addRow("Z0", self._z0_input)
        root.addWidget(inputs_group)

        tune_row = QHBoxLayout()
        tune_row.addWidget(self._auto_tune_button)
        tune_row.addWidget(self._auto_tune_all_button)
        root.addLayout(tune_row)

        manual_group = QGroupBox("Manual Preview Controls")
        manual_grid = QGridLayout(manual_group)
        manual_grid.addWidget(QLabel("Component"), 0, 0)
        manual_grid.addWidget(QLabel("Kind"), 0, 1)
        manual_grid.addWidget(QLabel("Value"), 0, 2)
        manual_grid.addWidget(QLabel("Slider"), 0, 3)
        manual_grid.addWidget(QLabel("Unit"), 0, 4)

        for row in self._manual_rows:
            y = row.index
            manual_grid.addWidget(QLabel(f"X{row.index}"), y, 0)
            manual_grid.addWidget(row.kind, y, 1)
            manual_grid.addWidget(row.value, y, 2)
            manual_grid.addWidget(row.slider, y, 3)
            manual_grid.addWidget(row.unit, y, 4)
        root.addWidget(manual_group)

        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout(results_group)

        metrics_layout = QHBoxLayout()
        metrics_layout.addWidget(QLabel("|S11|"))
        metrics_layout.addWidget(self._s11_value)
        metrics_layout.addSpacing(24)
        metrics_layout.addWidget(QLabel("VSWR"))
        metrics_layout.addWidget(self._vswr_value)
        metrics_layout.addStretch(1)
        results_layout.addLayout(metrics_layout)
        results_layout.addWidget(self._result_components)

        root.addWidget(results_group)

    def _wire_events(self) -> None:
        self._auto_tune_button.clicked.connect(self._on_auto_tune_clicked)
        self._auto_tune_all_button.clicked.connect(self._on_auto_tune_all_clicked)
        self._port_selector.currentIndexChanged.connect(self._emit_state_changed)
        self._topology_selector.currentIndexChanged.connect(self._on_topology_changed)
        self._target_frequency_hz.valueChanged.connect(self._emit_state_changed)
        self._z0_input.valueChanged.connect(self._emit_state_changed)

        for row in self._manual_rows:
            row.kind.currentIndexChanged.connect(self._on_manual_changed)
            row.value.valueChanged.connect(
                lambda value, current_row=row: self._sync_slider_from_spinbox(current_row, value)
            )
            row.slider.valueChanged.connect(
                lambda raw, current_row=row: self._sync_spinbox_from_slider(current_row, raw)
            )

    def _on_topology_changed(self) -> None:
        self._apply_topology_visibility()
        self._emit_state_changed()

    def _apply_topology_visibility(self) -> None:
        visible_count = _TOPOLOGY_COUNT[self._current_topology()]
        for row in self._manual_rows:
            enabled = row.index <= visible_count
            row.kind.setEnabled(enabled)
            row.value.setEnabled(enabled)
            row.slider.setEnabled(enabled)
            row.unit.setEnabled(enabled)

    def _sync_slider_from_spinbox(self, row: _ManualControlRow, value: float) -> None:
        slider_value = int(round(value * _VALUE_SCALE))
        if row.slider.value() != slider_value:
            row.slider.blockSignals(True)
            row.slider.setValue(slider_value)
            row.slider.blockSignals(False)
        self._on_manual_changed()

    def _sync_spinbox_from_slider(self, row: _ManualControlRow, raw: int) -> None:
        spin_value = raw / _VALUE_SCALE
        if abs(row.value.value() - spin_value) > 1e-9:
            row.value.blockSignals(True)
            row.value.setValue(spin_value)
            row.value.blockSignals(False)
        self._on_manual_changed()

    def _on_manual_changed(self) -> None:
        for row in self._manual_rows:
            row.unit.setText("nH" if row.kind.currentText() == "L" else "pF")
        components = self._active_manual_components(self._current_topology())
        self.manual_components_changed.emit(components)
        self._emit_state_changed()

    def _on_auto_tune_clicked(self) -> None:
        self.auto_tune_requested.emit(self.current_state())

    def _on_auto_tune_all_clicked(self) -> None:
        self.auto_tune_all_requested.emit(self.current_state())

    def _active_manual_components(self, topology: Topology) -> tuple[ManualComponent, ...]:
        count = _TOPOLOGY_COUNT[topology]
        return tuple(row.as_component() for row in self._manual_rows[:count])

    def _current_topology(self) -> Topology:
        value = self._topology_selector.currentText()
        if value == "Pi":
            return "Pi"
        if value == "T":
            return "T"
        return "L"

    def _emit_state_changed(self) -> None:
        self.state_changed.emit(self.current_state())
