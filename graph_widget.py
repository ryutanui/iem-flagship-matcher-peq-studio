"""Interactive squiglink-style frequency-response graph (pyqtgraph).

v1.3.0: one input only. Curves are the entered IEM, its automatic
nearest higher-tier match, After PEQ and an optional Reference — the
graph is the proof of the similarity. Fixed thick lines (5.0 px,
no thickness option); clicking the color swatch on a legend chip opens a color
picker for that curve, squig.link-style. Clicking the chip label still
shows/hides the curve. Reset Colors restores the defaults.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from peq_solver import GRID, normalize_at_1khz

COLORS = {
    "source": "#38BDF8",   # cyan: your IEM
    "target": "#F59E0B",   # amber: flagship target
    "result": "#10B981",   # emerald: after PEQ
    "reference": "#94A3B8",
}
LABELS = {
    "source": "Your IEM",
    "target": "Nearest higher-tier match",
    "result": "After PEQ",
    "reference": "Reference",
}
LINE_WIDTH = 5.0  # fixed at 5 px, no thickness option
_STYLES = {
    "source": Qt.PenStyle.SolidLine,
    "target": Qt.PenStyle.DashLine,
    "result": Qt.PenStyle.SolidLine,
    "reference": Qt.PenStyle.DotLine,
}
_TICKS = [(20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"),
          (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"),
          (20000, "20k")]


class GraphWidget(QWidget):
    """Log-frequency graph with clickable legend and hover crosshair."""

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="#0F172A",
                            foreground="#CBD5E1")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        legend_row = QHBoxLayout()
        legend_row.setSpacing(6)
        self.legend_buttons: dict[str, QPushButton] = {}
        self.swatch_buttons: dict[str, QPushButton] = {}
        self.colors = dict(COLORS)
        self.line_width = LINE_WIDTH
        for key in ("source", "target", "result", "reference"):
            swatch = QPushButton()
            swatch.setFixedSize(18, 18)
            swatch.setCursor(Qt.CursorShape.PointingHandCursor)
            swatch.setToolTip(f"Change {LABELS[key]} curve color")
            swatch.clicked.connect(lambda _c=False, k=key: self.pick_color(k))
            self.swatch_buttons[key] = swatch
            legend_row.addWidget(swatch)
            btn = QPushButton(LABELS[key])
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip("Show/hide this curve")
            btn.setStyleSheet(
                "QPushButton { color: #E2E8F0; background: #1E293B;"
                "border: 1px solid #334155; border-radius: 8px;"
                "padding: 3px 10px; font-size: 12px; }"
                "QPushButton:!checked { color: #64748B; }")
            btn.toggled.connect(lambda on, k=key: self._toggle(k, on))
            self.legend_buttons[key] = btn
            legend_row.addWidget(btn)
        legend_row.addStretch(1)
        layout.addLayout(legend_row)
        self._refresh_swatches()
        self.hover_label = QLabel("Hover for values")
        self.hover_label.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.hover_label.setWordWrap(True)
        layout.addWidget(self.hover_label)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#0F172A")
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.setLabel("left", "Level (dB, relative to 1 kHz)")
        self.plot.setLabel("bottom", "Frequency (Hz)")
        self.plot.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.plot.setYRange(-10, 15, padding=0)
        self.plot.setLimits(xMin=np.log10(20), xMax=np.log10(20000),
                            yMin=-14, yMax=19)
        axis = self.plot.getAxis("bottom")
        axis.setTicks([[(np.log10(f), label) for f, label in _TICKS]])
        for name in ("left", "bottom"):
            ax = self.plot.getAxis(name)
            ax.setPen(pg.mkPen("#475569"))
            ax.setTextPen(pg.mkPen("#94A3B8"))
        layout.addWidget(self.plot, 1)

        x = np.log10(GRID)
        self.curves = {
            key: self.plot.plot(x, np.zeros_like(x), name=LABELS[key],
                                pen=self._pen(key))
            for key in ("source", "target", "result", "reference")
        }
        # Safety boundary: automatic fitting stops here (coupler artefacts).
        for hz in (7500.0, 8000.0):
            line = pg.InfiniteLine(
                pos=np.log10(hz), angle=90, movable=False,
                pen=pg.mkPen("#F87171", width=1,
                             style=Qt.PenStyle.DashLine),
                label="7.5k" if hz == 7500 else "8.0k limit",
                labelOpts={"color": "#F87171",
                           "position": 0.82 if hz == 7500 else 0.94,
                           "fill": (15, 23, 42, 180)})
            self.plot.addItem(line)
        self.plot.addItem(pg.InfiniteLine(
            pos=0, angle=0, movable=False,
            pen=pg.mkPen("#475569", width=1)))

        self._vline = pg.InfiniteLine(angle=90, movable=False,
                                      pen=pg.mkPen("#E2E8F0", width=1))
        self._hline = pg.InfiniteLine(angle=0, movable=False,
                                      pen=pg.mkPen("#E2E8F0", width=1))
        self._vline.hide(); self._hline.hide()
        self.plot.addItem(self._vline); self.plot.addItem(self._hline)
        self._data: dict[str, np.ndarray | None] = {
            k: None for k in self.curves}
        self._names = dict(LABELS)
        self.plot.scene().sigMouseMoved.connect(self._on_mouse_moved)

    # ------------------------------------------------------------------ API
    def set_curves(self, source_db, target_db, result_db,
                   reference_db=None,
                   normalize: bool = True,
                   offset_db: float = 0.0,
                   names: dict | None = None,
                   legend_names: dict | None = None) -> None:
        data = {"source": source_db, "target": target_db,
                "result": result_db, "reference": reference_db}
        for key, values in data.items():
            if values is None:
                self.curves[key].hide()
                self._data[key] = None
                if key == "reference":
                    self.legend_buttons[key].setEnabled(False)
                continue
            y = np.asarray(values, dtype=float).copy()
            if normalize:
                y = normalize_at_1khz(GRID, y)
            y = y + offset_db
            self._data[key] = y
            self.curves[key].setData(np.log10(GRID), y)
            self.curves[key].setVisible(self.legend_buttons[key].isChecked())
            self.legend_buttons[key].setEnabled(True)
        if names:
            for key, label in names.items():
                if key in self.legend_buttons:
                    self._names[key] = label
                    short = (legend_names or {}).get(key, label)
                    self.legend_buttons[key].setText(short)
                    self.legend_buttons[key].setToolTip(label)

    # ------------------------------------------------------------- color
    def _pen(self, key: str):
        return pg.mkPen(self.colors[key], width=LINE_WIDTH,
                        style=_STYLES[key])

    def _refresh_swatches(self) -> None:
        for key, swatch in self.swatch_buttons.items():
            swatch.setStyleSheet(
                f"QPushButton {{ background: {self.colors[key]};"
                "border: 1px solid #475569; border-radius: 5px; }")

    def set_curve_color(self, key: str, color: str) -> None:
        if key not in self.colors:
            return
        self.colors[key] = QColor(color).name()
        self.curves[key].setPen(self._pen(key))
        self._refresh_swatches()

    def pick_color(self, key: str) -> None:
        chosen = QColorDialog.getColor(
            QColor(self.colors[key]), self,
            f"Color for {self._names.get(key, LABELS[key])}")
        if chosen.isValid():
            self.set_curve_color(key, chosen.name())

    def reset_colors(self) -> None:
        for key, color in COLORS.items():
            self.set_curve_color(key, color)

    def reset_zoom(self) -> None:
        self.plot.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.plot.setYRange(-10, 15, padding=0)

    def _toggle(self, key: str, on: bool) -> None:
        if self._data.get(key) is not None:
            self.curves[key].setVisible(on)

    def _on_mouse_moved(self, pos) -> None:
        view = self.plot.getViewBox()
        if not view.sceneBoundingRect().contains(pos):
            self._vline.hide(); self._hline.hide()
            return
        point = view.mapSceneToView(pos)
        log_f = float(np.clip(point.x(), np.log10(20), np.log10(20000)))
        freq = 10 ** log_f
        self._vline.setPos(log_f); self._hline.setPos(point.y())
        self._vline.show(); self._hline.show()
        values = {}
        for key, y in self._data.items():
            if y is not None:
                values[key] = float(np.interp(log_f, np.log10(GRID), y))
        parts = [f"{freq:,.0f} Hz"]
        for key in ("source", "target", "result", "reference"):
            if key in values:
                parts.append(f"{self._names.get(key, LABELS[key])} {values[key]:+.1f} dB")
        if "source" in values and "result" in values:
            parts.append(f"PEQ change {values['result'] - values['source']:+.1f} dB")
        if "target" in values and "result" in values:
            parts.append(f"gap to target {values['result'] - values['target']:+.1f} dB")
        self.hover_label.setText("  ·  ".join(parts))
