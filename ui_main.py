"""Main window for IEM Flagship Matcher & PEQ Studio (English UI)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QCompleter, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton,
    QScrollArea, QSlider, QSpinBox, QSplitter, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from database_manager import (DEMO_LABEL, SOURCE_NOTE, DatabaseManager,
                              IEMRecord, reference_curve)
from exporter import (BAND_PROFILES, COMPATIBILITY_NOTE, format_equalizerapo,
                      load_preset, save_preset, suggest_filename, write_export)
from graph_widget import GraphWidget
from peq_solver import (GRID, TUNING_PREFERENCES, FilterBand, auto_preamp_db,
                        combined_response_db, default_bands, explain_result,
                        normalized_on_grid, rank_flagships, rmse, solve_peq)

APP_NAME = "IEM Flagship Matcher & PEQ Studio"
APP_VERSION = "1.6.0"

THEME = """
QMainWindow, QWidget { background: #0F172A; color: #E2E8F0;
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px; }
QFrame#card, QFrame#sidebar { background: #1E293B; border: 1px solid #334155;
    border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 19px; font-weight: 700; color: #F8FAFC; }
QLabel#subtitle { color: #94A3B8; font-size: 12px; }
QLabel#section { color: #38BDF8; font-weight: 700; font-size: 12px;
    letter-spacing: 1px; }
QLabel#muted { color: #94A3B8; font-size: 12px; }
QLabel#preamp { color: #10B981; font-size: 22px; font-weight: 800; }
QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    background: #0F172A; border: 1px solid #475569; border-radius: 8px;
    padding: 5px 8px; color: #E2E8F0; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #38BDF8; }
QPushButton { background: #0EA5E9; color: white; border: none;
    border-radius: 8px; padding: 7px 12px; font-weight: 600; }
QPushButton:hover { background: #38BDF8; }
QPushButton#secondary { background: #334155; color: #E2E8F0; }
QPushButton#secondary:hover { background: #475569; }
QCheckBox { spacing: 7px; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 10px;
    background: #1E293B; top: -1px; }
QTabBar::tab { background: #0F172A; color: #94A3B8; padding: 8px 14px;
    border: 1px solid #334155; border-bottom: none;
    border-top-left-radius: 8px; border-top-right-radius: 8px; }
QTabBar::tab:selected { background: #1E293B; color: #F8FAFC; font-weight: 700; }
QScrollArea { border: none; background: transparent; }
QSlider::groove:horizontal { height: 5px; background: #334155; border-radius: 3px; }
QSlider::handle:horizontal { width: 15px; margin: -5px 0; border-radius: 8px;
    background: #38BDF8; }
QSplitter::handle { background: #334155; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #475569; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 0; }
QScrollBar::handle:horizontal { background: #475569; border-radius: 4px; min-width: 30px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""


class _SyncWorker(QObject):
    progress = Signal(str)
    finished = Signal(dict)

    def __init__(self, db: DatabaseManager):
        super().__init__()
        self.db = db

    def run(self) -> None:
        result = self.db.sync(progress=self.progress.emit)
        self.finished.emit(result)


class MainWindow(QMainWindow):
    def __init__(self, db: DatabaseManager | None = None,
                 auto_sync: bool = True):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1440, 920)
        self.setMinimumSize(900, 640)
        self.db = db or DatabaseManager()
        self.source: IEMRecord | None = None
        self.target: IEMRecord | None = None
        self.matches = []
        self.bands: list[FilterBand] = default_bands()
        self.source_db = np.zeros_like(GRID)
        self.target_db = np.zeros_like(GRID)
        self._card_frames: dict[str, QFrame] = {}
        self._sync_thread: QThread | None = None
        self._upgrade_attempted: set[str] = set()

        self._build_ui()
        self._refresh_source_list(select="Simgot EW200")
        if auto_sync and not self.db.has_full_catalog:
            # Online-first (approved): fetch the Crinacle index + built-in
            # curves once in the background, so typing ANY IEM name
            # works; then everything works from cache offline.
            self.statusBar().showMessage(
                "First launch: downloading the Crinacle measurement "
                "index (measurements by Crinacle — crinacle.com)…")
            QTimer.singleShot(600, self._start_sync)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        narrow = self.width() < 1150
        if hasattr(self, "catalog_pill"):
            self.catalog_pill.setVisible(not narrow)
            self.graph_hint.setVisible(not narrow)
            self.graph_title.setText(
                f"{self.source.name} → {self.target.name}"
                if narrow and self.source and self.target else
                f"{self.source.name}  →  {self.target.name} balance"
                if self.source and self.target else self.graph_title.text())

    @staticmethod
    def _wire_searchable(combo: QComboBox, completer: QCompleter,
                         handler) -> None:
        """Editable combos: dropdown picks fire currentIndexChanged, but
        typing + Enter / completer picks only change the text. Wire all
        three paths so search actually selects."""
        combo.currentIndexChanged.connect(lambda _i: handler())
        combo.lineEdit().editingFinished.connect(handler)
        completer.activated.connect(
            lambda text: combo.setCurrentIndex(combo.findText(text)))

    # ------------------------------------------------------------ build UI
    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addWidget(self._build_sidebar())

        right = QSplitter(Qt.Orientation.Vertical)
        graph_card = QFrame(); graph_card.setObjectName("card")
        gv = QVBoxLayout(graph_card)
        gv.setContentsMargins(12, 10, 12, 10)
        header = QHBoxLayout()
        self.graph_title = QLabel("Frequency response — what you hear, drawn")
        self.graph_title.setStyleSheet("font-weight: 700; font-size: 14px;")
        header.addWidget(self.graph_title, 1)
        pill_style = ("border: 1px solid #475569; border-radius: 10px;"
                      "padding: 3px 10px; font-size: 12px;")
        self.route_pill = QLabel("")
        self.route_pill.setStyleSheet("color: #F59E0B;" + pill_style)
        self.catalog_pill = QLabel("")
        self.catalog_pill.setStyleSheet("color: #10B981;" + pill_style)
        header.addWidget(self.route_pill)
        header.addWidget(self.catalog_pill)
        gv.addLayout(header)
        toolbar = QHBoxLayout()
        reset_colors = QPushButton("Reset Colors")
        reset_colors.setObjectName("secondary")
        toolbar.addWidget(reset_colors)
        reset_zoom = QPushButton("Reset Zoom")
        reset_zoom.setObjectName("secondary")
        toolbar.addWidget(reset_zoom)
        hint = QLabel("Click a color box on a legend chip to recolor "
                      "that curve; click the chip to show/hide it.")
        hint.setObjectName("muted"); hint.setWordWrap(True)
        self.graph_hint = hint
        toolbar.addWidget(hint)
        toolbar.addStretch(1)
        gv.addLayout(toolbar)
        self.graph = GraphWidget()
        reset_colors.clicked.connect(self.graph.reset_colors)
        reset_zoom.clicked.connect(self.graph.reset_zoom)
        gv.addWidget(self.graph, 1)
        right.addWidget(graph_card)
        right.addWidget(self._build_tabs())
        right.setSizes([400, 470])
        right.setStretchFactor(0, 1); right.setStretchFactor(1, 1)
        root.addWidget(right, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage(
            "Type any IEM name to search the full catalog. Sync "
            "downloads Crinacle measurements first (crinacle.com), "
            "then labelled community fallbacks.")

    def _build_sidebar(self) -> QWidget:
        frame = QFrame(); frame.setObjectName("sidebar")
        frame.setFixedWidth(308)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(14, 14, 14, 14); v.setSpacing(9)

        title = QLabel(APP_NAME); title.setObjectName("title")
        title.setWordWrap(True)
        subtitle = QLabel("Put in one IEM. Hear how it would be tuned "
                          "following a higher-tier IEM's tonal "
                          "balance — a preview to explore before "
                          "buying, not a premium upgrade.")
        subtitle.setObjectName("subtitle"); subtitle.setWordWrap(True)
        v.addWidget(title); v.addWidget(subtitle)

        def section(text):
            label = QLabel(text); label.setObjectName("section")
            v.addWidget(label); return label

        def muted(text):
            label = QLabel(text); label.setObjectName("muted")
            label.setWordWrap(True); v.addWidget(label); return label

        section("YOUR IEM")
        muted("Type any IEM name — you do not need to own it, and a "
              "partial name works (try \"hexa\", \"blessing\"). "
              "The app knows the IEM from the database; it will not "
              "ask you its brand or driver.")
        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        completer = QCompleter(self.source_combo.model(), self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.source_combo.setCompleter(completer)
        self._wire_searchable(self.source_combo, completer,
                              self._on_source_changed)
        v.addWidget(self.source_combo)
        self.source_info = muted("")
        self.auto_match_info = muted("")
        self.auto_match_info.setStyleSheet("color:#F59E0B; font-size:12px;")


        section("LISTENER")
        age_row = QHBoxLayout()
        self.age_slider = QSlider(Qt.Orientation.Horizontal)
        self.age_slider.setRange(16, 90); self.age_slider.setValue(50)
        self.age_spin = QSpinBox(); self.age_spin.setRange(16, 90)
        self.age_spin.setValue(50); self.age_spin.setSuffix(" yrs")
        self.age_slider.valueChanged.connect(self.age_spin.setValue)
        self.age_spin.valueChanged.connect(self.age_slider.setValue)
        self.age_spin.valueChanged.connect(lambda _v: self._schedule_solve())
        age_row.addWidget(QLabel("Age")); age_row.addWidget(self.age_slider, 1)
        age_row.addWidget(self.age_spin)
        v.addLayout(age_row)
        self.age_toggle = QCheckBox("Age calibration (ISO 7029 inspired)")
        self.age_toggle.setChecked(True)
        self.age_toggle.toggled.connect(lambda _on: self._schedule_solve())
        v.addWidget(self.age_toggle)
        muted("A gentle preference lift for presence and air as we age — "
              "not a medical hearing correction.")

        section("TUNING PREFERENCE")
        self.tuning_combo = QComboBox()
        self.tuning_combo.addItems(list(TUNING_PREFERENCES))
        self.tuning_combo.currentIndexChanged.connect(
            lambda _i: self._schedule_solve())
        v.addWidget(self.tuning_combo)

        section("GRAPH")
        self.reference_combo = QComboBox()
        self.reference_combo.addItems(
            ["No reference curve", "Harman IE 2019", "IEF Neutral"])
        self.reference_combo.currentIndexChanged.connect(
            lambda _i: self._update_display())
        v.addWidget(self.reference_combo)
        self.normalize_check = QCheckBox("Normalize at 1 kHz = 0 dB")
        self.normalize_check.setChecked(True)
        self.normalize_check.toggled.connect(lambda _on: self._update_display())
        v.addWidget(self.normalize_check)
        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("Curve offset"))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-10, 10); self.offset_spin.setSingleStep(0.5)
        self.offset_spin.setSuffix(" dB")
        self.offset_spin.valueChanged.connect(lambda _v: self._update_display())
        offset_row.addWidget(self.offset_spin); offset_row.addStretch(1)
        v.addLayout(offset_row)
        muted("Red dashed lines at 7.5 / 8.0 kHz: automatic fitting stops "
              "there because measurements above that depend heavily on "
              "ear-tip fit and the measurement coupler.")

        section("DATABASE & PRESETS")
        self.sync_button = QPushButton("Sync Database (Crinacle first)")
        self.sync_button.clicked.connect(self._start_sync)
        v.addWidget(self.sync_button)
        attribution = QLabel(
            '<a href="https://crinacle.com/graphs/graphtool/" '
            'style="color:#38BDF8;">Measurements by Crinacle — '
            "crinacle.com</a> (IEC60318-4 / 711 rig)")
        attribution.setOpenExternalLinks(True)
        attribution.setWordWrap(True)
        v.addWidget(attribution)
        self.sync_status = muted(SOURCE_NOTE)
        preset_row = QHBoxLayout()
        save_btn = QPushButton("Save Preset"); save_btn.setObjectName("secondary")
        load_btn = QPushButton("Load Preset"); load_btn.setObjectName("secondary")
        save_btn.clicked.connect(self._save_preset)
        load_btn.clicked.connect(self._load_preset)
        preset_row.addWidget(save_btn); preset_row.addWidget(load_btn)
        v.addLayout(preset_row)
        v.addStretch(1)
        muted("Prices are USD estimates. Curves from different measurement "
              "rigs differ, especially in the treble — use them as a guide, "
              "then trust your ears.")

        scroll.setWidget(inner)
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return frame

    def _build_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_recommendations_tab(),
                    "Nearest Higher-Tier Matches (Top 5)")
        tabs.addTab(self._build_peq_tab(), "10-Band PEQ Editor")
        tabs.addTab(self._build_export_tab(), "Preview && Export TXT")
        return tabs

    def _build_recommendations_tab(self) -> QWidget:
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget()
        self.cards_layout = QVBoxLayout(inner)
        self.cards_layout.setContentsMargins(12, 12, 12, 12)
        self.cards_layout.setSpacing(10)
        self.match_intro = QLabel("")
        self.match_intro.setWordWrap(True)
        self.cards_layout.addWidget(self.match_intro)
        self.cards_layout.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_peq_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(12, 10, 12, 10); v.setSpacing(8)
        top = QHBoxLayout()
        preamp_box = QVBoxLayout()
        self.preamp_label = QLabel("Preamp 0.0 dB")
        self.preamp_label.setObjectName("preamp")
        preamp_note = QLabel("Automatic level reduction so boosts never "
                             "clip. Turn your volume up to compensate.")
        preamp_note.setObjectName("muted"); preamp_note.setWordWrap(True)
        preamp_box.addWidget(self.preamp_label); preamp_box.addWidget(preamp_note)
        top.addLayout(preamp_box, 1)
        recalc = QPushButton("Recalculate PEQ")
        recalc.clicked.connect(self._solve_and_update)
        top.addWidget(recalc, alignment=Qt.AlignmentFlag.AlignTop)
        v.addLayout(top)
        self.explanation = QLabel("")
        self.explanation.setWordWrap(True)
        self.explanation.setStyleSheet(
            "background:#0F172A; border:1px solid #334155; border-radius:8px;"
            "padding:8px; color:#CBD5E1;")
        v.addWidget(self.explanation)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget()
        grid = QGridLayout(inner)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setHorizontalSpacing(8); grid.setVerticalSpacing(3)
        headers = ["Band", "On", "Type", "Frequency (Hz)", "Gain (dB)", "", "Q"]
        for col, text in enumerate(headers):
            label = QLabel(text); label.setObjectName("muted")
            grid.addWidget(label, 0, col)
        self.band_widgets = []
        for i in range(10):
            row = i + 1
            grid.addWidget(QLabel(str(i)), row, 0)
            on = QCheckBox(); on.setChecked(True)
            type_combo = QComboBox(); type_combo.addItems(["LSC", "PK", "HSC"])
            freq = QSpinBox(); freq.setRange(20, 16000); freq.setSingleStep(10)
            gain_slider = QSlider(Qt.Orientation.Horizontal)
            gain_slider.setRange(-120, 120)
            gain = QDoubleSpinBox(); gain.setRange(-12, 12)
            gain.setSingleStep(0.1); gain.setDecimals(1)
            q = QDoubleSpinBox(); q.setRange(0.3, 8.0); q.setSingleStep(0.05)
            q.setDecimals(2)
            gain_slider.valueChanged.connect(
                lambda val, g=gain: g.setValue(val / 10.0))
            gain.valueChanged.connect(
                lambda val, s=gain_slider: s.setValue(round(val * 10)))
            for widget in (on, type_combo, freq, gain, q):
                signal = (widget.toggled if isinstance(widget, QCheckBox)
                          else widget.currentIndexChanged
                          if isinstance(widget, QComboBox)
                          else widget.valueChanged)
                signal.connect(lambda *_a: self._on_manual_edit())
            grid.addWidget(on, row, 1); grid.addWidget(type_combo, row, 2)
            grid.addWidget(freq, row, 3); grid.addWidget(gain_slider, row, 4)
            grid.addWidget(gain, row, 5); grid.addWidget(q, row, 6)
            self.band_widgets.append(
                {"on": on, "type": type_combo, "freq": freq,
                 "gain": gain, "gain_slider": gain_slider, "q": q})
        grid.setColumnStretch(4, 1)
        scroll.setWidget(inner)
        v.addWidget(scroll, 1)
        note = QLabel("LSC = low shelf (bass region), PK = peaking (one "
                      "area), HSC = high shelf (air region). Dragging a "
                      "gain slider updates the graph immediately.")
        note.setObjectName("muted"); note.setWordWrap(True)
        v.addWidget(note)
        return page

    def _build_export_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(12, 10, 12, 10); v.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(QLabel("Export profile"))
        self.export_profile = QComboBox()
        self.export_profile.addItems(list(BAND_PROFILES.keys()))
        self.export_profile.currentIndexChanged.connect(
            lambda _i: self._update_display())
        row.addWidget(self.export_profile)
        self.filename_label = QLabel("")
        self.filename_label.setObjectName("muted")
        row.addWidget(self.filename_label, 1)
        v.addLayout(row)
        self.export_note = QLabel(COMPATIBILITY_NOTE)
        self.export_note.setObjectName("muted"); self.export_note.setWordWrap(True)
        v.addWidget(self.export_note)
        self.band_note = QLabel("")
        self.band_note.setWordWrap(True)
        v.addWidget(self.band_note)
        self.export_text = QTextEdit(); self.export_text.setReadOnly(True)
        self.export_text.setStyleSheet(
            "font-family: Menlo, Consolas, monospace; font-size: 13px;")
        v.addWidget(self.export_text, 1)
        buttons = QHBoxLayout()
        export_btn = QPushButton("Export PEQ (.txt)")
        export_btn.clicked.connect(self._export_file)
        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.setObjectName("secondary")
        copy_btn.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(
                self.export_text.toPlainText()))
        buttons.addWidget(export_btn); buttons.addWidget(copy_btn)
        buttons.addStretch(1)
        v.addLayout(buttons)
        return page

    # ------------------------------------------------------------- data flow
    def _refresh_source_list(self, select: str | None = None) -> None:
        records = list(self.db.records)
        current = select or (self.source.name if self.source else None)
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for record in records:
            self.source_combo.addItem(record.name, record.name)
        index = self.source_combo.findText(current or "")
        self.source_combo.setCurrentIndex(index if index >= 0 else 0)
        self.source_combo.blockSignals(False)
        self._on_source_changed()

    @staticmethod
    def _record_info(record: IEMRecord) -> str:
        price = f"est. ${record.price:,.0f}" if record.price else "price —"
        shell = f"{record.shell} shell" if record.shell != "—" else "shell —"
        return (f"{record.brand} {record.model}\n"
                f"{record.driver} · {shell} · {price}\n"
                f"{record.source_label}")

    def _ensure_curve_ui(self, record: IEMRecord) -> bool:
        if record.has_curve and record.source_label != DEMO_LABEL:
            return True
        if record.has_curve and record.name in self._upgrade_attempted:
            return True  # demo kept; do not retry every click
        if record.has_curve and not self.db.has_full_catalog:
            # First launch: background Sync downloads measured curves;
            # do not block the window trying here. Ranking intro says
            # the demo-based order is provisional until then.
            return True
        self._upgrade_attempted.add(record.name)
        self.setCursor(Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage(
            f"Downloading {record.name} curve — Crinacle first "
            "(measurements by Crinacle — crinacle.com), labelled "
            "community fallback if blocked…")
        try:
            ok = self.db.ensure_curve(record)
        finally:
            self.unsetCursor()
        if not ok:
            self.statusBar().showMessage(
                self.db.last_curve_error or
                f"Curve for {record.name} is not available offline.",
                10000)
        return ok

    def _resolve_typed(self, combo: QComboBox) -> IEMRecord | None:
        """Typed partial/fuzzy name -> full-catalog record (or None).

        Filters never hide a typed name: resolution searches every
        record, including IEMs the user does not own.
        """
        text = combo.currentText().strip()
        record = self.db.get(text) or self.db.resolve(text)
        if record is None:
            near = ", ".join(r.name for r in self.db.suggestions(text, 3))
            self.statusBar().showMessage(
                f'No IEM matching "{text}" in the catalog.'
                + (f" Closest: {near}." if near else "")
                + " Press Sync if the catalog has not downloaded yet.",
                10000)
            return None
        if combo.findText(record.name) < 0:
            combo.blockSignals(True)
            combo.addItem(record.name, record.name)
            combo.blockSignals(False)
        if combo.currentText() != record.name:
            combo.blockSignals(True)
            combo.setCurrentText(record.name)
            combo.blockSignals(False)
        return record

    def _on_source_changed(self) -> None:
        if not self.source_combo.currentText().strip():
            return
        record = self._resolve_typed(self.source_combo)
        if record is None:
            return
        if not self._ensure_curve_ui(record):
            if self.source is not None:
                self.source_combo.blockSignals(True)
                self.source_combo.setCurrentText(self.source.name)
                self.source_combo.blockSignals(False)
            return
        self.source = record
        self.source_db = normalized_on_grid(record.freq, record.db)
        self.source_info.setText(self._record_info(record))
        self.matches = rank_flagships(record, self.db.records)
        self._render_cards()
        if self.matches:
            # Automatic: #1 nearest higher-tier match becomes the
            # target. The graph proves the similarity; the PEQ and
            # the exported file are based on this match.
            self._select_target(self.matches[0].record)
        else:
            self.auto_match_info.setText(
                "No higher-tier match found yet — press Sync so the "
                "flagship curves download, then the nearest match "
                "appears here automatically.")

    def _render_cards(self) -> None:
        while self.cards_layout.count() > 2:
            item = self.cards_layout.takeAt(1)
            if item.widget():
                item.widget().deleteLater()
        self._card_frames.clear()
        if not self.source:
            return
        demo_cards = sum(1 for m in self.matches
                         if m.record.source_label == DEMO_LABEL)
        if self.source.source_label == DEMO_LABEL:
            basis = (f"Ranking basis: your {self.source.name} is still "
                     "on an approximate DEMO curve, so this order is "
                     "provisional. Press Sync to download measured "
                     "curves — the order can change because the curves "
                     "change, not because the math changes.")
        elif demo_cards:
            basis = (f"Ranking basis: measured curve for your "
                     f"{self.source.name}; {demo_cards} of these "
                     "flagships are still on labelled demo curves. "
                     "Sync downloads their measured curves and the "
                     "order may change.")
        else:
            basis = (f"Ranking basis: measured curves for your "
                     f"{self.source.name} and for every flagship below "
                     "(source labelled on each card).")
        if self.matches and not self.matches[0].higher_tier:
            tier_note = (f"Your {self.source.name} is already at the "
                         "top of the price pool, so there is no higher "
                         "tier to step up to. These are the nearest "
                         "flagships instead, labelled as such — not a "
                         "step up. #1 is selected for the PEQ.")
        elif self.source.price:
            tier_note = (f"Automatically chosen for you: the nearest "
                         f"higher-tier (more expensive than your est. "
                         f"${self.source.price:,.0f}) IEMs. #1 is "
                         "already selected — the graph above is the "
                         "proof, and your PEQ/export are based on it. "
                         "Click another card only if you prefer it.")
        else:
            tier_note = ("Automatically chosen for you: the nearest "
                         "flagship-tier (est. $200+) IEMs — your IEM's "
                         "price is not in the database. #1 is already "
                         "selected; the graph is the proof and your "
                         "PEQ/export are based on it.")
        pool_ready = sum(1 for r in self.db.records
                         if r.price >= 200 and r.has_curve
                         and r.driver not in ("", "—", "Unknown"))
        self.match_intro.setText(
            f"{tier_note}\nSame build first: IEMs with your exact "
            "driver layout rank before near builds, and different "
            "builds last (tonal preview only — PEQ can copy their "
            "balance, not their detail, and may sound muted). "
            "Within each build group, score = 40% curve similarity + 15% "
            "tilt (overall bass-to-treble lean) + 15% EQ "
            "feasibility (how cleanly ten PEQ bands can reach "
            "the target) + 30% driver/shell, adjusted for "
            "measurement source. Curve differences where voices "
            "live (200 Hz–6 kHz) count more than deep bass or "
            "upper treble, and above 8 kHz counts zero. "
            f"Chosen from {pool_ready} higher-tier models with "
            "curves ready (Sync downloads the full flagship pool).\n"
            f"{basis}\n"
            "Honest ceiling: this similarity is tonal balance "
            "only. PEQ cannot copy detail, distortion, decay, "
            "extension or soundstage, and the result may sound "
            "smoother or more muted, not premium. Soften the "
            "PEQ gains and set volume by ear if it feels held "
            "back.")
        for rank, match in enumerate(self.matches, start=1):
            record = match.record
            card = QFrame(); card.setObjectName("card")
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            layout = QVBoxLayout(card)
            layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(4)
            head = QHBoxLayout()
            name = QLabel(f"#{rank}  {record.name}")
            name.setStyleSheet("font-weight: 800; font-size: 15px;")
            score = QLabel(f"{match.score:.0f}% match")
            score.setStyleSheet("color:#F59E0B; font-weight: 800; font-size: 15px;")
            head.addWidget(name, 1); head.addWidget(score)
            layout.addLayout(head)
            bar_row = QHBoxLayout(); bar_row.setSpacing(8)
            bar = QProgressBar(); bar.setRange(0, 100)
            bar.setValue(int(round(match.score))); bar.setTextVisible(False)
            bar.setFixedHeight(8)
            bar.setStyleSheet(
                "QProgressBar { background:#0F172A; border:1px solid "
                "#334155; border-radius:4px; } QProgressBar::chunk "
                "{ background:#10B981; border-radius:3px; }")
            bar_row.addWidget(bar, 1)
            badge_text, badge_color = (
                ("Same Rig", "#10B981") if match.confidence >= 0.99
                else ("Provisional", "#F59E0B")
                if "provisional" in match.confidence_label
                else ("Cross-rig", "#38BDF8"))
            badge = QLabel(badge_text)
            badge.setStyleSheet(
                f"color:{badge_color}; border:1px solid {badge_color}; "
                "border-radius:8px; padding:1px 8px; font-weight:700; "
                "font-size:11px;")
            bar_row.addWidget(badge)
            build_colors = {0: "#10B981", 1: "#A3E635",
                            2: "#F59E0B", 3: "#F472B6"}
            bc = build_colors.get(match.build_tier, "#F59E0B")
            build_badge = QLabel(match.build_label)
            build_badge.setStyleSheet(
                f"color:{bc}; border:1px solid {bc}; "
                "border-radius:8px; padding:1px 8px; font-weight:700; "
                "font-size:11px;")
            bar_row.addWidget(build_badge)
            layout.addLayout(bar_row)
            meta = QLabel(
                f"Est. ${record.price:,.0f} · {record.driver} · "
                f"{record.shell} shell · RMSE {match.curve_score:.0f}% · "
                f"Tilt {match.tilt_score:.0f}% · "
                f"EQ {match.eq_score:.0f}% · "
                f"Arch {match.architecture:.0f}%")
            meta.setObjectName("muted"); meta.setWordWrap(True)
            layout.addWidget(meta)
            detail = QLabel(
                f"wRMSE {match.rmse_db:.2f} dB, max Δ "
                f"{match.max_delta_db:.1f} dB · PEQ residual "
                f"{match.eq_residual_db:.2f} dB")
            detail.setObjectName("muted"); detail.setWordWrap(True)
            layout.addWidget(detail)
            curve_src = QLabel(
                f"Curve: {record.source_label} · "
                f"confidence: {match.confidence_label}")
            curve_src.setObjectName("muted"); curve_src.setWordWrap(True)
            layout.addWidget(curve_src)
            reason = QLabel(match.reason); reason.setWordWrap(True)
            layout.addWidget(reason)
            use_btn = QPushButton("Use this match for PEQ")
            use_btn.setObjectName("secondary")
            use_btn.clicked.connect(
                lambda _c=False, r=record: self._select_target(r))
            layout.addWidget(use_btn, alignment=Qt.AlignmentFlag.AlignLeft)
            card.setProperty("target_name", record.name)
            card.installEventFilter(self)
            for child in card.findChildren(QLabel):
                child.installEventFilter(self)
            self._card_frames[record.name] = card
            self.cards_layout.insertWidget(self.cards_layout.count() - 1, card)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease:
            widget = obj
            while widget is not None:
                name = widget.property("target_name") \
                    if hasattr(widget, "property") else None
                if name:
                    record = self.db.get(str(name))
                    if record:
                        self._select_target(record)
                    return True
                widget = widget.parentWidget() \
                    if hasattr(widget, "parentWidget") else None
        return super().eventFilter(obj, event)

    def _select_target(self, record: IEMRecord) -> None:
        self.target = record
        self.target_db = normalized_on_grid(record.freq, record.db)
        for name, card in self._card_frames.items():
            selected = name == record.name
            card.setStyleSheet(
                "QFrame#card { background: #1E293B; border: 2px solid "
                + ("#F59E0B" if selected else "#334155")
                + "; border-radius: 10px; }")
        self._solve_and_update()

    def _schedule_solve(self) -> None:
        if not hasattr(self, "_solve_timer"):
            self._solve_timer = QTimer(self)
            self._solve_timer.setSingleShot(True)
            self._solve_timer.timeout.connect(self._solve_and_update)
        self._solve_timer.start(350)

    def _solve_and_update(self) -> None:
        if self.source is None or self.target is None:
            return
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            self.bands = solve_peq(
                self.source_db, self.target_db,
                age=float(self.age_spin.value()),
                age_enabled=self.age_toggle.isChecked(),
                preference=self.tuning_combo.currentText())
        finally:
            self.unsetCursor()
        self._write_bands_to_editor()
        self._update_display()

    def _write_bands_to_editor(self) -> None:
        for widgets, band in zip(self.band_widgets, self.bands):
            for widget in widgets.values():
                widget.blockSignals(True)
            widgets["on"].setChecked(band.enabled)
            widgets["type"].setCurrentText(band.type)
            widgets["freq"].setValue(int(round(band.freq)))
            widgets["gain"].setValue(band.gain)
            widgets["gain_slider"].setValue(round(band.gain * 10))
            widgets["q"].setValue(band.q)
            for widget in widgets.values():
                widget.blockSignals(False)

    def _read_bands_from_editor(self) -> list[FilterBand]:
        return [FilterBand(w["on"].isChecked(), w["type"].currentText(),
                           float(w["freq"].value()), float(w["gain"].value()),
                           float(w["q"].value()))
                for w in self.band_widgets]

    def _on_manual_edit(self) -> None:
        self.bands = self._read_bands_from_editor()
        self._update_display()

    def _update_display(self) -> None:
        if self.source is None or self.target is None:
            return
        result_db = self.source_db + combined_response_db(self.bands)
        ref_name = self.reference_combo.currentText()
        ref = reference_curve(ref_name)
        ref_db = normalized_on_grid(ref[0], ref[1]) if ref else None
        self.graph.set_curves(
            self.source_db, self.target_db, result_db, ref_db,
            normalize=self.normalize_check.isChecked(),
            offset_db=float(self.offset_spin.value()),
            names={"source": self.source.name, "target": self.target.name,
                   "result": "After PEQ",
                   "reference": ref_name if ref else "Reference"},
            legend_names={"source": self.source.model,
                          "target": self.target.model})
        match = next((m for m in self.matches
                      if m.record.name == self.target.name), None)
        if match is not None and match.higher_tier:
            self.auto_match_info.setText(
                f"Nearest higher-tier match: {self.target.name} — "
                f"{match.score:.0f}% similar. The graph is the proof; "
                "your PEQ and exported file are based on this match.")
        elif match is not None:
            self.auto_match_info.setText(
                f"Nearest flagship (no higher tier in the pool): "
                f"{self.target.name} — {match.score:.0f}% similar. "
                "Your PEQ and exported file are based on this match.")
        else:
            self.auto_match_info.setText(
                f"PEQ match: {self.target.name}. Your PEQ and "
                "exported file are based on this match.")
        self.graph_title.setText(
            f"{self.source.name}  →  {self.target.name} balance")
        age_note = (f"ISO {self.age_spin.value()}y"
                    if self.age_toggle.isChecked() else "no age cal.")
        self.route_pill.setText(
            f"{self.source.model} → {self.target.model} · {age_note}")
        self.catalog_pill.setText(
            f"{self.db.catalog_count:,} IEMs searchable"
            if self.db.has_full_catalog else
            f"{self.db.catalog_count} built-ins · Sync for full catalog")
        preamp = auto_preamp_db(self.bands)
        self.preamp_label.setText(f"Preamp {preamp:.1f} dB")
        before = rmse(self.source_db, self.target_db)
        after = rmse(result_db, self.target_db)
        self.explanation.setText(explain_result(
            self.source.name, self.target.name, before, after, preamp))

        max_bands = BAND_PROFILES[self.export_profile.currentText()]
        self.export_text.setPlainText(
            format_equalizerapo(self.bands, max_bands))
        filename = suggest_filename(
            self.source.model, self.target.model, self.age_spin.value(),
            self.age_toggle.isChecked(), max_bands)
        self.filename_label.setText(f"Suggested file name: {filename}")
        if max_bands < 10:
            self.band_note.setText(
                f"{max_bands}-band export keeps only the {max_bands} most "
                "impactful filters. Fewer bands means a less precise match "
                "to the flagship — the editor still keeps all 10 bands, so "
                "switching back to Universal 10-band restores the full PEQ.")
            self.band_note.setStyleSheet("color:#F59E0B;")
        else:
            self.band_note.setText(
                "Universal 10-band export. If your device only accepts "
                "fewer PEQ bands, choose the 8-band or 5-band profile.")
            self.band_note.setStyleSheet("color:#94A3B8;")

    # ------------------------------------------------------------------ sync
    def _start_sync(self) -> None:
        if self._sync_thread is not None:
            return
        self.sync_button.setEnabled(False)
        self.sync_status.setText("Syncing… the app stays usable offline "
                                 "if this fails.")
        worker = _SyncWorker(self.db)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.sync_status.setText)
        worker.finished.connect(self._sync_finished)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        self._sync_worker = worker
        self._sync_thread = thread
        thread.start()

    def _sync_finished(self, result: dict) -> None:
        self._sync_thread = None
        self.sync_button.setEnabled(True)
        self.sync_status.setText(result.get("message", "Sync finished."))
        self.statusBar().showMessage(result.get("message", "Sync finished."))
        keep = self.source.name if self.source else None
        keep_target = self.target.name if self.target else None
        self._refresh_source_list(select=keep)
        # Source refresh auto-selects the #1 match; restore a match
        # the user had chosen from the Top 5, if it still exists.
        if keep_target and (self.target is None
                            or self.target.name != keep_target):
            record = self.db.get(keep_target)
            if record is not None and record.has_curve:
                self._select_target(record)

    # -------------------------------------------------------- presets/export
    def _profile_dict(self) -> dict:
        return {
            "app": APP_NAME, "version": 1, "app_version": APP_VERSION,
            "source": self.source.name if self.source else "",
            "target": self.target.name if self.target else "",
            "age": self.age_spin.value(),
            "age_enabled": self.age_toggle.isChecked(),
            "tuning": self.tuning_combo.currentText(),
            "reference": self.reference_combo.currentText(),
            "normalize": self.normalize_check.isChecked(),
            "offset_db": self.offset_spin.value(),
            "export_profile": self.export_profile.currentText(),
            "curve_colors": dict(self.graph.colors),
            "line_width": self.graph.line_width,
            "bands": [b.to_dict() for b in self.bands],
        }

    def _save_preset(self) -> None:
        default = str(Path.home() / "Documents" / "iem-peq-preset.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save preset profile", default, "Preset JSON (*.json)")
        if path:
            save_preset(path, self._profile_dict())
            self.statusBar().showMessage(f"Preset saved to {path}")

    def _load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load preset profile", str(Path.home() / "Documents"),
            "Preset JSON (*.json)")
        if not path:
            return
        try:
            profile = load_preset(path)
        except Exception as exc:
            QMessageBox.warning(self, "Preset not loaded",
                                f"That preset could not be read: {exc}")
            return
        self.age_spin.setValue(int(profile.get("age", 50)))
        self.age_toggle.setChecked(bool(profile.get("age_enabled", True)))
        self.tuning_combo.setCurrentText(
            str(profile.get("tuning", "Neutral / Reference")))
        self.reference_combo.setCurrentText(
            str(profile.get("reference", "No reference curve")))
        self.normalize_check.setChecked(bool(profile.get("normalize", True)))
        self.offset_spin.setValue(float(profile.get("offset_db", 0.0)))
        self.export_profile.setCurrentText(
            str(profile.get("export_profile", "Universal 10-band")))
        # Old presets may carry "compare"/filter choices: ignored —
        # one input only now, the match is automatic.
        source = self.db.get(str(profile.get("source", "")))
        if source:
            self._refresh_source_list(select=source.name)
        target = self.db.get(str(profile.get("target", "")))
        if target and self._ensure_curve_ui(target):
            self._select_target(target)
        for key, color in (profile.get("curve_colors") or {}).items():
            self.graph.set_curve_color(str(key), str(color))
        # Old presets may carry "line_width": ignored — lines are
        # fixed at 5.0 px now, no thickness option.
        bands = [FilterBand.from_dict(b) for b in profile["bands"]]
        if len(bands) == 10:
            self.bands = bands
            self._write_bands_to_editor()
            self._update_display()
        self.statusBar().showMessage(f"Preset loaded from {path}")

    def _export_file(self) -> None:
        if self.source is None or self.target is None:
            return
        max_bands = BAND_PROFILES[self.export_profile.currentText()]
        filename = suggest_filename(
            self.source.model, self.target.model, self.age_spin.value(),
            self.age_toggle.isChecked(), max_bands)
        default = str(Path.home() / "Documents" / filename)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export PEQ (.txt)", default, "PEQ text file (*.txt)")
        if not path:
            return
        write_export(path, self.bands, max_bands)
        self.statusBar().showMessage(
            f"Exported {path} — import it into any device or app that "
            "accepts EqualizerAPO-format PEQ.")
