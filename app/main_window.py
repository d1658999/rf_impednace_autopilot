from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
)

from .optimizer import OptimizedComponent, optimize_matching_network
from .port_panel import PortPanel, PortPanelState, Topology, TuneResultView
from .smith_chart import SmithChartWidget
from .sparams_plot import SParameterTrace, SParamsPlotWidget
from .touchstone import TouchstoneData

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TuningKey:
    port: int
    topology: Topology
    target_frequency_hz: float
    z0: float


@dataclass(frozen=True)
class TunedPortResult:
    view: TuneResultView
    matched_s11: ComplexArray


class MainWindow(QMainWindow):
    """Main RF impedance tuning window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RF Impedance Autopilot")
        self.resize(1280, 800)

        self._loaded_path: Path | None = None
        self._loaded_data: TouchstoneData | None = None
        self._tuned_results: dict[TuningKey, TunedPortResult] = {}

        self._port_panel = PortPanel(self)
        self._smith_chart = SmithChartWidget(self)
        self._sparams_plot = SParamsPlotWidget(self)

        self._file_info = "No file loaded"
        self._freq_info = "Freq: -"
        self._port_info = "Ports: -"

        self._build_menu()
        self._build_layout()
        self._build_status_bar()
        self._wire_signals()
        self._refresh_status_bar()
        self._sparams_plot.clear_traces("No Touchstone data loaded")

    def _wire_signals(self) -> None:
        self._port_panel.state_changed.connect(self._on_state_changed)
        self._port_panel.auto_tune_requested.connect(self._on_auto_tune_requested)
        self._port_panel.auto_tune_all_requested.connect(self._on_auto_tune_all_requested)

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("File")

        self._open_action = QAction("Open Touchstone (.snp)", self)
        self._open_action.setShortcut(QKeySequence.StandardKey.Open)
        self._open_action.triggered.connect(self._open_touchstone)
        menu.addAction(self._open_action)

        self._export_action = QAction("Export Results", self)
        self._export_action.setShortcut(QKeySequence.StandardKey.Save)
        self._export_action.triggered.connect(self._export_results)
        menu.addAction(self._export_action)

    def _build_layout(self) -> None:
        right_tabs = QTabWidget(self)
        right_tabs.addTab(self._smith_chart, "Smith Chart")
        right_tabs.addTab(self._sparams_plot, "S-Parameters")

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self._port_panel)
        splitter.addWidget(right_tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        self.setCentralWidget(splitter)

    def _build_status_bar(self) -> None:
        status = QStatusBar(self)
        self.setStatusBar(status)

    def _refresh_status_bar(self) -> None:
        status = self.statusBar()
        status.showMessage(f"{self._file_info} | {self._freq_info} | {self._port_info}")

    def _open_touchstone(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Touchstone File",
            "",
            "Touchstone Files (*.s1p *.s2p *.s3p *.s4p *.snp)",
        )
        if not path_str:
            return

        try:
            touchstone = TouchstoneData(path_str)
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.critical(self, "Malformed Touchstone", str(exc))
            return

        self._loaded_path = Path(path_str)
        self._loaded_data = touchstone
        self._apply_loaded_data()

    def _apply_loaded_data(self) -> None:
        if self._loaded_data is None or self._loaded_path is None:
            return

        frequency = self._loaded_data.frequency_hz
        port_count = self._loaded_data.s.shape[1]
        self._tuned_results.clear()
        self._port_panel.set_available_port_count(port_count)
        self._port_panel.clear_result()

        self._file_info = f"File: {self._loaded_path.name}"
        self._freq_info = f"Freq: {frequency[0]:.3e} .. {frequency[-1]:.3e} Hz"
        self._port_info = f"Ports: {port_count}"
        self._refresh_status_bar()

        self._refresh_visuals(self._port_panel.current_state())

    def _on_state_changed(self, state: PortPanelState) -> None:
        self._apply_state_visuals(state)

    def _on_auto_tune_requested(self, state: PortPanelState) -> None:
        validation_error = self._validate_tuning_state(state)
        if validation_error is not None:
            self._port_panel.clear_result()
            QMessageBox.critical(self, "Invalid Tuning State", validation_error)
            return

        if self._loaded_data is None:
            self._port_panel.clear_result()
            QMessageBox.warning(self, "Auto-Tune", "Load Touchstone data before auto-tuning.")
            return

        try:
            tuned = self._run_auto_tune_for_port(state, state.port)
        except (RuntimeError, ValueError) as exc:
            self._port_panel.clear_result()
            QMessageBox.critical(self, "Auto-Tune Failed", str(exc))
            return

        key = self._state_key(state, state.port)
        self._tuned_results[key] = tuned
        self._apply_state_visuals(state)

    def _on_auto_tune_all_requested(self, state: PortPanelState) -> None:
        validation_error = self._validate_tuning_state(state)
        if validation_error is not None:
            self._port_panel.clear_result()
            QMessageBox.critical(self, "Invalid Tuning State", validation_error)
            return

        if self._loaded_data is None:
            self._port_panel.clear_result()
            QMessageBox.warning(self, "Auto-Tune All", "Load Touchstone data before auto-tuning.")
            return

        available_ports = min(4, int(self._loaded_data.s.shape[1]))
        if available_ports <= 0:
            self._port_panel.clear_result()
            QMessageBox.critical(self, "Auto-Tune All Failed", "Loaded Touchstone data has no ports.")
            return

        tuned_count = 0
        failures: list[str] = []
        for port in range(1, available_ports + 1):
            try:
                tuned = self._run_auto_tune_for_port(state, port)
            except (RuntimeError, ValueError) as exc:
                failures.append(f"Port {port}: {exc}")
                continue
            self._tuned_results[self._state_key(state, port)] = tuned
            tuned_count += 1

        if failures:
            if tuned_count == 0:
                self._port_panel.clear_result()
                QMessageBox.critical(self, "Auto-Tune All Failed", "\n".join(failures))
            else:
                QMessageBox.warning(self, "Auto-Tune All Partial", "\n".join(failures))

        self._apply_state_visuals(state)

    def _apply_state_visuals(self, state: PortPanelState) -> None:
        tuned = self._tuned_results.get(self._state_key(state, state.port))
        if tuned is None:
            self._port_panel.clear_result()
            self._refresh_visuals(state)
            return
        self._port_panel.set_result(tuned.view)
        self._refresh_visuals(state, matched_s11=tuned.matched_s11, matched_label="Auto-Tuned")

    def _run_auto_tune_for_port(self, state: PortPanelState, port: int) -> TunedPortResult:
        if self._loaded_data is None:
            raise ValueError("No Touchstone data is loaded.")
        _, load_s11, _ = self._extract_port_traces(port)
        result = optimize_matching_network(
            frequency_hz=self._loaded_data.frequency_hz,
            load_s11=load_s11,
            target_frequency_hz=state.target_frequency_hz,
            topology=state.topology,
            z0=state.z0,
        )
        components_text = self._format_components(result.components)
        matched_s11 = self._compute_matched_s11(
            frequency_hz=self._loaded_data.frequency_hz,
            load_s11=load_s11,
            z0=state.z0,
            topology=state.topology,
            components=result.components,
        )
        return TunedPortResult(
            view=TuneResultView(
                components_text=components_text,
                s11_magnitude=result.s11_magnitude,
                vswr=result.vswr,
            ),
            matched_s11=matched_s11,
        )

    @staticmethod
    def _state_key(state: PortPanelState, port: int) -> TuningKey:
        return TuningKey(
            port=int(port),
            topology=state.topology,
            target_frequency_hz=float(state.target_frequency_hz),
            z0=float(state.z0),
        )

    def _refresh_visuals(
        self,
        state: PortPanelState,
        *,
        matched_s11: ComplexArray | None = None,
        matched_label: str = "Manual Preview",
    ) -> None:
        if self._loaded_data is None:
            self._port_panel.clear_result()
            self._smith_chart.clear_traces()
            self._sparams_plot.clear_traces("No Touchstone data loaded")
            return

        validation_error = self._validate_tuning_state(state)
        if validation_error is not None:
            self._port_panel.clear_result()
            self._smith_chart.clear_traces()
            self._sparams_plot.clear_traces(validation_error)
            return

        try:
            selected_port, loaded_s11, loaded_s21 = self._extract_port_traces(state.port)
        except ValueError as exc:
            self._port_panel.clear_result()
            self._smith_chart.clear_traces()
            self._sparams_plot.clear_traces(str(exc))
            return

        preview_s11 = matched_s11
        if preview_s11 is None:
            try:
                preview_s11 = self._compute_matched_s11(
                    frequency_hz=self._loaded_data.frequency_hz,
                    load_s11=loaded_s11,
                    z0=state.z0,
                    topology=state.topology,
                    components=state.manual_components,
                )
            except ValueError as exc:
                self._port_panel.clear_result()
                self._smith_chart.clear_traces()
                self._sparams_plot.clear_traces(str(exc))
                return

        self._smith_chart.clear_traces()
        self._smith_chart.plot_original_trace(loaded_s11, label=f"Port {selected_port} Loaded")
        self._smith_chart.plot_matched_trace(preview_s11, label=matched_label)
        self._sparams_plot.plot_traces(
            SParameterTrace(
                frequency_hz=self._loaded_data.frequency_hz,
                s11=loaded_s11,
                s21=loaded_s21,
                label="Loaded",
            ),
            SParameterTrace(
                frequency_hz=self._loaded_data.frequency_hz,
                s11=preview_s11,
                s21=None,
                label=matched_label,
            ),
        )

    def _extract_port_traces(
        self,
        requested_port: int,
    ) -> tuple[int, ComplexArray, ComplexArray | None]:
        if self._loaded_data is None:
            raise ValueError("No Touchstone data is loaded.")

        port_count = int(self._loaded_data.s.shape[1])
        if port_count <= 0:
            raise ValueError("Loaded Touchstone data has no ports.")
        selected_port = max(1, min(requested_port, port_count))

        loaded_s11 = self._loaded_data.sij(selected_port, selected_port)
        loaded_s21: ComplexArray | None = None
        if port_count >= 2:
            if selected_port == 1:
                loaded_s21 = self._loaded_data.sij(2, 1)
            else:
                loaded_s21 = self._loaded_data.sij(selected_port, 1)
        return selected_port, loaded_s11, loaded_s21

    def _compute_matched_s11(
        self,
        *,
        frequency_hz: FloatArray,
        load_s11: ComplexArray,
        z0: float,
        topology: str,
        components: tuple[object, ...],
    ) -> ComplexArray:
        if z0 <= 0.0:
            raise ValueError("z0 must be > 0.")

        if load_s11.shape[0] != frequency_hz.shape[0]:
            raise ValueError("load_s11 and frequency_hz length mismatch.")

        gamma = np.empty_like(load_s11, dtype=np.complex128)
        component_defs = [self._normalize_component(component) for component in components]
        placements = self._placements_for_topology(topology)
        if len(component_defs) != len(placements):
            raise ValueError(f"Expected {len(placements)} components for topology {topology}.")

        for idx, freq in enumerate(frequency_hz):
            omega = 2.0 * np.pi * float(freq)
            load_impedance = self._s11_to_impedance(load_s11[idx], z0)
            abcd = self._build_abcd(placements, component_defs, omega)
            gamma[idx] = self._input_reflection(abcd, load_impedance, z0)
        return gamma

    @staticmethod
    def _normalize_component(component: object) -> tuple[str, float]:
        kind = getattr(component, "kind")
        unit = getattr(component, "unit")
        value = float(getattr(component, "value"))
        if value <= 0.0:
            raise ValueError("Component values must be > 0.")
        if kind == "C" and unit == "pF":
            return "C", value * 1e-12
        if kind == "L" and unit == "nH":
            return "L", value * 1e-9
        raise ValueError(f"Unsupported component definition: {kind} {value} {unit}")

    @staticmethod
    def _placements_for_topology(topology: str) -> tuple[str, ...]:
        if topology == "L":
            return ("series", "shunt")
        if topology == "Pi":
            return ("shunt", "series", "shunt")
        if topology == "T":
            return ("series", "shunt", "series")
        raise ValueError(f"Unsupported topology: {topology}")

    @staticmethod
    def _build_abcd(
        placements: tuple[str, ...],
        components: list[tuple[str, float]],
        omega: float,
    ) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        abcd = ((1.0 + 0.0j, 0.0j), (0.0j, 1.0 + 0.0j))
        for placement, (kind, value_si) in zip(placements, components, strict=True):
            element = MainWindow._element_abcd(placement, kind, value_si, omega)
            abcd = MainWindow._multiply_abcd(abcd, element)
        return abcd

    @staticmethod
    def _element_abcd(
        placement: str,
        kind: str,
        value_si: float,
        omega: float,
    ) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        if kind == "C":
            if placement == "series":
                if abs(omega) < 1e-15:
                    impedance = complex(np.inf, 0.0)
                else:
                    impedance = 1.0 / (1j * omega * value_si)
                return ((1.0 + 0.0j, impedance), (0.0j, 1.0 + 0.0j))
            admittance = 1j * omega * value_si
            return ((1.0 + 0.0j, 0.0j), (admittance, 1.0 + 0.0j))
        if placement == "series":
            impedance = 1j * omega * value_si
            return ((1.0 + 0.0j, impedance), (0.0j, 1.0 + 0.0j))
        if abs(omega) < 1e-15:
            admittance = complex(np.inf, 0.0)
        else:
            admittance = 1.0 / (1j * omega * value_si)
        return ((1.0 + 0.0j, 0.0j), (admittance, 1.0 + 0.0j))

    @staticmethod
    def _multiply_abcd(
        left: tuple[tuple[complex, complex], tuple[complex, complex]],
        right: tuple[tuple[complex, complex], tuple[complex, complex]],
    ) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        a1, b1 = left[0]
        c1, d1 = left[1]
        a2, b2 = right[0]
        c2, d2 = right[1]
        return (
            (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2),
            (c1 * a2 + d1 * c2, c1 * b2 + d1 * d2),
        )

    @staticmethod
    def _s11_to_impedance(s11: complex, z0: float) -> complex:
        denominator = 1.0 - s11
        if abs(denominator) < 1e-15:
            return complex(np.inf, 0.0)
        return z0 * (1.0 + s11) / denominator

    @staticmethod
    def _input_reflection(
        abcd: tuple[tuple[complex, complex], tuple[complex, complex]],
        load_impedance: complex,
        z0: float,
    ) -> complex:
        a, b = abcd[0]
        c, d = abcd[1]
        denominator = c * load_impedance + d
        if abs(denominator) < 1e-15:
            return complex(1.0, 0.0)
        zin = (a * load_impedance + b) / denominator
        reflection_denominator = zin + z0
        if abs(reflection_denominator) < 1e-15:
            return complex(1.0, 0.0)
        return (zin - z0) / reflection_denominator

    @staticmethod
    def _format_components(components: tuple[OptimizedComponent, ...]) -> str:
        if not components:
            return "No components returned."
        lines = []
        for index, component in enumerate(components, start=1):
            lines.append(
                f"X{index} ({component.placement}): {component.kind} = "
                f"{component.value:.4f} {component.unit}"
            )
        return "\n".join(lines)

    def _export_results(self) -> None:
        if self._loaded_data is None or self._loaded_path is None:
            QMessageBox.warning(self, "Export Results", "Load Touchstone data before exporting.")
            return

        state = self._port_panel.current_state()
        validation_error = self._validate_tuning_state(state)
        if validation_error is not None:
            QMessageBox.critical(self, "Invalid Tuning State", validation_error)
            return

        export_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results",
            f"{self._loaded_path.stem}_tuning_results.txt",
            "Text Files (*.txt)",
        )
        if not export_path:
            return

        lines = [
            "RF Impedance Autopilot - Export",
            f"Source File: {self._loaded_path}",
            f"Port: {state.port}",
            f"Topology: {state.topology}",
            f"Target Frequency (Hz): {state.target_frequency_hz:.6f}",
            f"Z0 (Ohm): {state.z0:.6f}",
            "",
            "Manual Components:",
        ]
        for component in state.manual_components:
            lines.append(f"  X{component.index}: {component.kind} = {component.value:.4f} {component.unit}")
        result_snapshot = self._port_panel.result_snapshot()
        lines.extend(
            [
                "",
                "Displayed Result Metrics:",
                f"  |S11|: {result_snapshot.s11_text}",
                f"  VSWR: {result_snapshot.vswr_text}",
                "",
                "Displayed Result Components:",
                result_snapshot.components_text or "-",
            ]
        )

        try:
            Path(export_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
            return

        QMessageBox.information(self, "Export Results", f"Saved: {export_path}")

    def _validate_tuning_state(self, state: PortPanelState) -> str | None:
        if state.target_frequency_hz <= 0.0:
            return "Target frequency must be greater than 0 Hz."
        if state.z0 <= 0.0:
            return "Z0 must be greater than 0 Ω."

        expected_count = len(self._placements_for_topology(state.topology))
        if len(state.manual_components) != expected_count:
            return (
                f"Topology {state.topology} requires {expected_count} components, "
                f"but received {len(state.manual_components)}."
            )

        for component in state.manual_components:
            if component.value <= 0.0:
                return f"Component X{component.index} must be greater than 0."

        if self._loaded_data is not None:
            minimum = float(self._loaded_data.frequency_hz[0])
            maximum = float(self._loaded_data.frequency_hz[-1])
            if not (minimum <= state.target_frequency_hz <= maximum):
                return (
                    "Target frequency is outside loaded data range: "
                    f"{minimum:.3e} .. {maximum:.3e} Hz."
                )

        return None

