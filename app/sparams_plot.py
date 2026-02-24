from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PyQt6.QtWidgets import QWidget


ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SParameterTrace:
    frequency_hz: FloatArray
    s11: ComplexArray
    s21: ComplexArray | None = None
    label: str = "Original"


class SParamsPlotWidget(FigureCanvasQTAgg):
    """Matplotlib canvas for |S11|, |S21|, and VSWR plots."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self._figure = Figure(figsize=(7.0, 7.0), tight_layout=True)
        super().__init__(self._figure)
        self.setParent(parent)
        self._ax_s11, self._ax_s21, self._ax_vswr = self._figure.subplots(
            3, 1, sharex=True
        )
        self._format_axes()

    def plot_traces(
        self,
        original: SParameterTrace,
        matched: SParameterTrace | None = None,
    ) -> None:
        self._validate_trace(original)
        if matched is not None:
            self._validate_trace(matched)

        self._ax_s11.clear()
        self._ax_s21.clear()
        self._ax_vswr.clear()

        self._plot_single_trace(original, linestyle="-")
        if matched is not None:
            self._plot_single_trace(matched, linestyle="--")

        if original.s21 is None and (matched is None or matched.s21 is None):
            self._ax_s21.text(
                0.5,
                0.5,
                "S21 unavailable for one-port data",
                ha="center",
                va="center",
                transform=self._ax_s21.transAxes,
            )

        self._format_axes()
        self.draw_idle()

    def clear_traces(self, message: str = "No trace data loaded") -> None:
        self._ax_s11.clear()
        self._ax_s21.clear()
        self._ax_vswr.clear()
        self._ax_s11.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=self._ax_s11.transAxes,
        )
        self._format_axes()
        self.draw_idle()

    def _plot_single_trace(self, trace: SParameterTrace, *, linestyle: str) -> None:
        frequency_ghz = trace.frequency_hz / 1e9
        self._ax_s11.plot(
            frequency_ghz,
            self._to_db(np.abs(trace.s11)),
            label=trace.label,
            linestyle=linestyle,
        )
        self._ax_vswr.plot(
            frequency_ghz,
            self._to_vswr(trace.s11),
            label=trace.label,
            linestyle=linestyle,
        )
        if trace.s21 is not None:
            self._ax_s21.plot(
                frequency_ghz,
                self._to_db(np.abs(trace.s21)),
                label=trace.label,
                linestyle=linestyle,
            )

    def _format_axes(self) -> None:
        self._ax_s11.set_ylabel("|S11| (dB)")
        self._ax_s21.set_ylabel("|S21| (dB)")
        self._ax_vswr.set_ylabel("VSWR")
        self._ax_vswr.set_xlabel("Frequency (GHz)")
        for axis in (self._ax_s11, self._ax_s21, self._ax_vswr):
            axis.grid(True, linestyle=":", linewidth=0.8)
            handles, labels = axis.get_legend_handles_labels()
            if handles and labels:
                axis.legend(loc="best")

    @staticmethod
    def _to_db(magnitude: FloatArray) -> FloatArray:
        return np.asarray(20.0 * np.log10(np.maximum(magnitude, 1e-12)), dtype=np.float64)

    @staticmethod
    def _to_vswr(s11: ComplexArray) -> FloatArray:
        gamma = np.abs(s11)
        finite = np.where(gamma < 1.0, (1.0 + gamma) / (1.0 - gamma), np.inf)
        return np.asarray(finite, dtype=np.float64)

    @staticmethod
    def _validate_trace(trace: SParameterTrace) -> None:
        sample_count = trace.frequency_hz.shape[0]
        if sample_count == 0:
            raise ValueError("Trace is empty.")
        if trace.s11.shape[0] != sample_count:
            raise ValueError("s11 length does not match frequency length.")
        if trace.s21 is not None and trace.s21.shape[0] != sample_count:
            raise ValueError("s21 length does not match frequency length.")

