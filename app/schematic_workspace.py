from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QGraphicsRectItem, QGraphicsScene, QGraphicsTextItem, QGraphicsView, QWidget

from .simulation_setup_panel import SimulationSetupState


class _GridScene(QGraphicsScene):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSceneRect(0.0, 0.0, 980.0, 620.0)
        self._grid_step = 20
        self._dot_color = QColor(70, 70, 70)
        self._background_color = QColor(30, 30, 30)

    def drawBackground(self, painter: QPainter | None, rect: QRectF) -> None:  # noqa: N802 (Qt API)
        if painter is None:
            return
        painter.fillRect(rect, self._background_color)
        painter.setPen(QPen(self._dot_color, 1.0))

        left = int(rect.left()) - (int(rect.left()) % self._grid_step)
        top = int(rect.top()) - (int(rect.top()) % self._grid_step)
        right = int(rect.right())
        bottom = int(rect.bottom())

        for x in range(left, right + self._grid_step, self._grid_step):
            for y in range(top, bottom + self._grid_step, self._grid_step):
                painter.drawPoint(x, y)


class SchematicWorkspace(QGraphicsView):
    """Schematic-like workspace rendering minimal simulation blocks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self._scene = _GridScene(parent)
        super().__init__(self._scene, parent)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setFrameStyle(0)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._render_placeholder()

    def update_workspace(
        self,
        *,
        file_path: str | Path | None,
        port_count: int,
        simulation_settings: SimulationSetupState,
    ) -> None:
        self._scene.clear()
        bounded_ports = max(0, min(4, int(port_count)))
        self._add_touchstone_block(file_path)
        self._add_simulation_block(simulation_settings)
        if bounded_ports > 0:
            self._add_ports_and_reference(bounded_ports)
        else:
            self._add_text(
                text="No ports available",
                color=QColor(215, 215, 215),
                x=760.0,
                y=200.0,
            )

    def _render_placeholder(self) -> None:
        self._scene.clear()
        self._add_text(
            text="Load Touchstone data and configure simulation.",
            color=QColor(215, 215, 215),
            x=36.0,
            y=36.0,
        )

    def _add_touchstone_block(self, file_path: str | Path | None) -> None:
        path_text = "No file loaded"
        if file_path is not None and str(file_path).strip():
            path_text = str(Path(file_path).name)
        self._add_block(
            x=80.0,
            y=160.0,
            width=260.0,
            height=120.0,
            title="Touchstone",
            body=f"File: {path_text}",
        )

    def _add_simulation_block(self, settings: SimulationSetupState) -> None:
        body = (
            f"Sweep: {settings.sweep_type}\n"
            f"Start: {settings.start_frequency_hz:.3e} Hz\n"
            f"Stop:  {settings.stop_frequency_hz:.3e} Hz\n"
            f"Points: {settings.points}"
        )
        self._add_block(
            x=420.0,
            y=140.0,
            width=300.0,
            height=170.0,
            title="SP Simulation",
            body=body,
        )

    def _add_ports_and_reference(self, port_count: int) -> None:
        start_x = 760.0
        start_y = 170.0
        spacing = 72.0
        for port_index in range(1, port_count + 1):
            y = start_y + (port_index - 1) * spacing
            self._add_port_label(start_x, y, f"P{port_index}")

        self._add_text(
            text="Ref",
            color=QColor(240, 210, 120),
            x=start_x + 90.0,
            y=start_y + (port_count - 1) * spacing + 34.0,
        )
        self._scene.addLine(
            start_x + 86.0,
            start_y + (port_count - 1) * spacing + 58.0,
            start_x + 116.0,
            start_y + (port_count - 1) * spacing + 58.0,
            QPen(QColor(240, 210, 120), 1.4, Qt.PenStyle.SolidLine),
        )
        self._scene.addLine(
            start_x + 90.0,
            start_y + (port_count - 1) * spacing + 64.0,
            start_x + 112.0,
            start_y + (port_count - 1) * spacing + 64.0,
            QPen(QColor(240, 210, 120), 1.2, Qt.PenStyle.SolidLine),
        )
        self._scene.addLine(
            start_x + 94.0,
            start_y + (port_count - 1) * spacing + 70.0,
            start_x + 108.0,
            start_y + (port_count - 1) * spacing + 70.0,
            QPen(QColor(240, 210, 120), 1.0, Qt.PenStyle.SolidLine),
        )

    def _add_port_label(self, x: float, y: float, name: str) -> None:
        circle_pen = QPen(QColor(120, 210, 255), 1.6)
        circle = self._scene.addEllipse(x, y, 32.0, 32.0, circle_pen)
        if circle is None:
            raise RuntimeError("Failed to create port ellipse item.")
        circle.setBrush(QColor(40, 60, 80))
        self._add_text(
            text=name,
            color=QColor(235, 235, 235),
            x=x + 7.0,
            y=y + 4.0,
        )

    def _add_block(
        self,
        *,
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        body: str,
    ) -> tuple[QGraphicsRectItem, QGraphicsTextItem]:
        frame = self._scene.addRect(x, y, width, height, QPen(QColor(155, 155, 155), 1.5))
        if frame is None:
            raise RuntimeError("Failed to create schematic block frame.")
        frame.setBrush(QColor(48, 48, 48))

        self._add_text(
            text=title,
            color=QColor(245, 245, 245),
            x=x + 10.0,
            y=y + 8.0,
        )
        body_item = self._add_text(
            text=body,
            color=QColor(220, 220, 220),
            x=x + 10.0,
            y=y + 40.0,
        )
        return frame, body_item

    def _add_text(self, *, text: str, color: QColor, x: float, y: float) -> QGraphicsTextItem:
        item = self._scene.addText(text)
        if item is None:
            raise RuntimeError("Failed to create schematic text item.")
        item.setDefaultTextColor(color)
        item.setPos(x, y)
        return item
