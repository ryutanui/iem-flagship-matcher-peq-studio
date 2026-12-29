"""Headless verification checks. Run: python tests/check_app.py"""
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from database_manager import (CRINACLE_LABEL, SOURCE_NOTE, SQUIG_LABEL,
                              DatabaseManager, IEMRecord, _choose_file_stem,
                              _crinacle_entries, fallback_records,
                              parse_fr_text)
from exporter import (format_equalizerapo, load_preset, parse_equalizerapo,
                      save_preset, select_bands, suggest_filename)
from flagship_pool import FLAGSHIP_POOL
from peq_solver import (GRID, auto_preamp_db, combined_response_db,
                        compare_difference, eq_feasibility,
                        normalized_on_grid, perceptual_rmse,
                        perceptual_weights, plain_compare_summary,
                        build_tier, parse_driver_config, rank_flagships, rmse,
                        source_confidence,
                        solve_peq, tilt_score)

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not condition:
        FAILURES.append(name)


def main() -> int:
    records = fallback_records()
    check("offline fallback has 14 IEMs", len(records) == 14,
          f"({len(records)})")
    check("demo curves labelled honestly",
          all("demo" in r.source_label.lower() for r in records))

    with tempfile.TemporaryDirectory() as tmp:
        db = DatabaseManager(cache_dir=Path(tmp) / "cache")
        check("database loads offline (built-ins + flagship pool)",
              len(db.records) >= 14 + 60, f"({len(db.records)} records)")
        check("sqlite index created", db.db_path.exists())

    source = next(r for r in records if r.name == "Simgot EW200")
    matches = rank_flagships(source, records)
    check("top-5 flagship recommendations", len(matches) == 5,
          "(" + ", ".join(f"{m.record.name} {m.score:.0f}%" for m in matches) + ")")
    check("all recommendations >= $200",
          all(m.record.price >= 200 for m in matches))
    check("same-build-first ordering (tier, then score)",
          all((matches[i].build_tier, -matches[i].score)
              <= (matches[i + 1].build_tier, -matches[i + 1].score)
              for i in range(4)),
          "(" + ", ".join(f"{m.record.name}:{m.build_label}"
                           for m in matches) + ")")
    check("EW200 (1DD): EA1000 (1DD+1PR) is near, not same build",
          build_tier("1DD", "1DD+1PR") == (1, "Near build")
          and build_tier("1DD", "1DD")[0] == 0
          and build_tier("1DD+2BA Hybrid", "1DD+3BA Hybrid")[0] == 1
          and build_tier("1DD", "5BA")[0] == 3
          and build_tier("—", "1DD") == (2, "Build unknown")
          and parse_driver_config("Dual DD") == {"DD": 2}
          and parse_driver_config("Unknown") is None)
    check("EW200 #1 is a same-build match when one exists",
          matches[0].build_tier == 0,
          f"({matches[0].record.name} {matches[0].build_label})")
    check("all matches are higher tier (more expensive than entered)",
          all(m.higher_tier and m.record.price > source.price
              for m in matches))
    ea1000 = next(r for r in records if r.name == "Simgot EA1000")
    up = rank_flagships(ea1000, records)
    check("entered $219: only pricier flagships ranked",
          bool(up) and all(m.record.price > ea1000.price for m in up),
          "(" + ", ".join(m.record.name for m in up) + ")")
    twilight = next(r for r in records if r.name == "Softears Twilight")
    top = rank_flagships(twilight, records)
    check("already top-tier: nearest flagships labelled not-higher",
          bool(top) and all(not m.higher_tier for m in top)
          and all(m.record.name != twilight.name for m in top),
          "(" + ", ".join(m.record.name for m in top) + ")")

    target = matches[0].record
    src_db = normalized_on_grid(source.freq, source.db)
    tgt_db = normalized_on_grid(target.freq, target.db)
    t0 = time.perf_counter()
    bands = solve_peq(src_db, tgt_db, age=50, age_enabled=True,
                      preference="Neutral / Reference")
    elapsed = time.perf_counter() - t0
    check("solver returns 10 bands", len(bands) == 10)
    check("solver fast enough for UI", elapsed < 5.0, f"({elapsed:.2f}s)")
    result_db = src_db + combined_response_db(bands)
    before, after = rmse(src_db, tgt_db), rmse(result_db, tgt_db)
    check("PEQ reduces RMSE vs target", after < before,
          f"({before:.2f} -> {after:.2f} dB)")
    check("auto-fit bands stay <= 8 kHz (except air shelf)",
          all(b.freq <= 8000 for b in bands[:9]),
          f"(max {max(b.freq for b in bands[:9]):.0f} Hz)")

    preamp = auto_preamp_db(bands)
    peak = float(np.max(combined_response_db(bands)))
    check("preamp prevents positive peak", peak + preamp <= -0.49,
          f"(peak {peak:.2f} dB, preamp {preamp:.2f} dB)")

    text = format_equalizerapo(bands, 10)
    lines = text.strip().splitlines()
    check("export first line is Preamp",
          re.fullmatch(r"Preamp: [+-]?[\d.]+ dB", lines[0]) is not None,
          f"({lines[0]})")
    check("export has <=10 filter lines", len(lines) - 1 <= 10,
          f"({len(lines) - 1})")
    check("export filter format exact", all(
        re.fullmatch(r"Filter \d+: ON (LSC|PK|HSC) Fc \d+ Hz "
                     r"Gain [+-]?[\d.]+ dB Q [\d.]+", line)
        for line in lines[1:]))
    for max_bands in (8, 5):
        sub = format_equalizerapo(bands, max_bands)
        sub_lines = sub.strip().splitlines()
        chosen = select_bands(bands, max_bands)
        check(f"{max_bands}-band export count", len(sub_lines) - 1 == len(chosen)
              and len(chosen) <= max_bands, f"({len(chosen)} filters)")
        sub_preamp, _ = parse_equalizerapo(sub)
        sub_peak = float(np.max(combined_response_db(chosen)))
        check(f"{max_bands}-band preamp still safe",
              sub_peak + sub_preamp <= -0.49 if sub_peak > 0 else True)

    name = suggest_filename("EW200", "Oxygen", 50, True, 10)
    check("suggested filename has no spaces", " " not in name, f"({name})")
    check("5-band filename marked",
          suggest_filename("EW200", "Oxygen", 50, True, 5).endswith("_5band.txt"))

    profile = {"source": source.name, "target": target.name, "age": 50,
               "bands": [b.to_dict() for b in bands]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "preset.json"
        save_preset(path, profile)
        loaded = load_preset(path)
    check("preset save/load round-trip",
          loaded["source"] == source.name and len(loaded["bands"]) == 10
          and abs(loaded["bands"][0]["gain"] - bands[0].gain) < 1e-9)

    freq, db_vals = parse_fr_text(
        "* REW export\nFreq(Hz)\tSPL(dB)\n" +
        "\n".join(f"{f:.1f}\t{80 + i * 0.1:.2f}"
                  for i, f in enumerate(np.logspace(1.3, 4.3, 40))))
    check("squiglink/REW txt parser", len(freq) == 40)
    freq2, _ = parse_fr_text("frequency,raw\n" + "\n".join(
        f"{f:.0f},{i}" for i, f in enumerate(np.logspace(1.3, 4.3, 30))))
    check("AutoEq csv parser", len(freq2) == 30)

    # Determinism: same inputs, same filters.
    bands2 = solve_peq(src_db, tgt_db, age=50, age_enabled=True)
    check("solver deterministic",
          all(abs(a.gain - b.gain) < 1e-6 for a, b in zip(bands, bands2)))

    # ---- v1.1.0: arbitrary 2-IEM compare math
    flat = np.zeros_like(GRID)
    shaped = np.where(GRID <= 200, 2.1,
                      np.where(GRID <= 2000, 0.2, -1.4))
    diffs = compare_difference(flat, shaped)
    check("compare bass/mids/treble diffs",
          abs(diffs["bass"] - 2.1) < 0.05
          and abs(diffs["mids"] - 0.2) < 0.05
          and abs(diffs["treble"] + 1.4) < 0.05,
          f"({diffs['bass']:+.2f}/{diffs['mids']:+.2f}/"
          f"{diffs['treble']:+.2f} dB)")
    summary = plain_compare_summary("Simgot EW200", "Tanchjim Oxygen", diffs)
    check("compare summary plain English",
          "warmer" in summary and "less bright" in summary
          and "similar mids" in summary, f"({summary[:90]}…)")
    same = plain_compare_summary("Simgot EW200", "Simgot EW200",
                                 compare_difference(flat, flat))
    check("compare same IEM explained", "same IEM" in same)

    # ---- v1.1.0: Crinacle index parsing + honest attribution
    entries = _crinacle_entries([
        {"name": "Campfire", "phones": [
            {"name": "Vega", "file": ["Vega 2020", "Vega"],
             "suffix": ["(2020)", "(Pre-2020)"]}]},
        {"name": "Truthear", "phones": [
            {"name": "Zero", "file": ["Zero TE S2", "Zero TE S1"],
             "suffix": ["S2", "S1 (Pre-production)"], "collab": "Crinacle"}]},
    ])
    check("crinacle entries parsed", len(entries) == 2)
    check("crinacle variant choice (2020 / no pre-production)",
          entries[0][2] == "Vega 2020" and entries[1][2] == "Zero TE S2",
          f"({entries[0][2]}, {entries[1][2]})")
    check("plain file stem preferred",
          _choose_file_stem(["BL03", "BL03 S3"], None, "BL-03") == "BL03")
    check("crinacle attribution label",
          "Measurements by Crinacle" in CRINACLE_LABEL
          and "711" in CRINACLE_LABEL)
    check("fallback never labelled crinacle",
          "not Crinacle" in SQUIG_LABEL
          and "never labelled Crinacle" in SOURCE_NOTE
          and "crinacle.com" in SOURCE_NOTE)
    catalog_only = IEMRecord("SomeBrand", "Mystery", 0.0, "—", "—",
                             np.array([]), np.array([]),
                             "catalog", "crinacle", "IEC60318-4 / 711",
                             "Mystery")
    ranked = rank_flagships(source, records + [catalog_only])
    check("catalog-only/unknown-price excluded from Top 5",
          all(m.record.name != "SomeBrand Mystery" for m in ranked))

    # ---- v1.3.0: one input only, automatic nearest higher-tier match
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication, QLabel, QPushButton
        from ui_main import MainWindow
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            gui_db = DatabaseManager(cache_dir=Path(tmp) / "cache")
            win = MainWindow(db=gui_db, auto_sync=False)
            ui_text = " | ".join(
                [w.text() for w in win.findChildren(QLabel)]
                + [w.text() for w in win.findChildren(QPushButton)])
            check("no brand/driver filters, no compare picker in UI",
                  not hasattr(win, "brand_filter")
                  and not hasattr(win, "driver_filter")
                  and not hasattr(win, "compare_combo")
                  and "Brand filter" not in ui_text
                  and "Driver filter" not in ui_text
                  and "COMPARE WITH" not in ui_text
                  and "Use compare" not in ui_text)
            check("automatic #1 higher-tier match selected on open",
                  win.source.name == "Simgot EW200"
                  and win.target is not None
                  and win.target.name == win.matches[0].record.name
                  and win.target.price > win.source.price
                  and "Nearest higher-tier match" in win.auto_match_info.text()
                  and "similar" in win.auto_match_info.text(),
                  f"({win.source.name} -> {win.target.name})")
            check("graph has no compare curve/chip",
                  "compare" not in win.graph.curves
                  and "compare" not in win.graph.legend_buttons)
            profile2 = win._profile_dict()
            check("preset = entered + chosen match, no compare key",
                  profile2.get("source") == "Simgot EW200"
                  and profile2.get("target") == win.target.name
                  and "compare" not in profile2
                  and profile2.get("app_version") == "1.6.0")
            win.close()
    except ImportError as exc:
        check("GUI one-input flow (PySide6 available)", False, f"({exc})")

    # ---- v1.3.0: restored GUI + thick/color + any-name auto-match
    with tempfile.TemporaryDirectory() as tmp:
        search_db = DatabaseManager(cache_dir=Path(tmp) / "cache")
        # Fixture catalog entries (IEMs not among the 14 built-ins).
        for brand, model in (("Truthear", "Hexa"), ("Moondrop", "Blessing 3"),
                             ("7Hz-Salnotes", "Timeless")):
            search_db.records.append(IEMRecord(
                brand, model, 0.0, "—", "—", np.array([]), np.array([]),
                "Crinacle index — curve downloads on first use",
                "crinacle", "IEC60318-4 / 711", model))
        check("typed partial name resolves (hexa)",
              (search_db.resolve("hexa") or IEMRecord).name
              == "Truthear Hexa" if search_db.resolve("hexa") else False)
        check("typed partial name resolves (blessing)",
              search_db.resolve("blessing").name.startswith("Moondrop Blessing"))
        check("typed partial name resolves (timeless)",
              search_db.resolve("timeless").name == "7Hz-Salnotes Timeless")
        check("unknown name gives suggestions, no crash",
              len(search_db.suggestions("hexaa")) >= 1
              and search_db.resolve("zzzzqqqq") is None)
        # GUI: thick lines, recolor, typed search in the one picker.
        from PySide6.QtWidgets import QApplication
        from ui_main import MainWindow
        app = QApplication.instance() or QApplication([])
        # Mock lazy download: give the catalog model a curve locally.
        def fake_ensure(record, timeout=12.0):
            if not record.has_curve:
                base_rec = fallback_records()[0]
                record.freq, record.db = base_rec.freq, base_rec.db
                record.source_label = CRINACLE_LABEL
            return True
        search_db.ensure_curve = fake_ensure
        win = MainWindow(db=search_db, auto_sync=False)
        check("v1.1.3 layout restored (Top 5 tab, no curve list)",
              win.findChild(object, "card") is not None
              and len(win.matches) == 5
              and "Flagship" in win.windowTitle())
        check("fixed thick lines (5.0 px, all curves)",
              all(abs(win.graph.curves[k].opts["pen"].widthF() - 5.0) < 0.01
                  for k in win.graph.curves))
        check("no line-thickness option in UI",
              not hasattr(win, "line_combo"))
        win.graph.set_curve_color("source", "#FF0000")
        check("legend swatch recolor applies to pen",
              win.graph.curves["source"].opts["pen"].color().name() == "#ff0000")
        win.graph.reset_colors()
        check("reset colors restores default",
              win.graph.colors["source"] == "#38bdf8")
        check("ranking basis stated (demo provisional)",
              "DEMO" in win.match_intro.text()
              and "not because the math" in win.match_intro.text())
        # Typing an IEM he does not own: app knows it, auto-matches
        # the nearest higher tier, PEQ + export filename follow.
        win.source_combo.setCurrentText("hexa")
        win._on_source_changed()
        app.processEvents()
        check("typed any-IEM name works (hexa, not owned)",
              win.source is not None and win.source.name == "Truthear Hexa",
              f"(source {win.source.name if win.source else None})")
        check("hexa auto-flows to nearest higher-tier match + PEQ",
              bool(win.matches) and win.target is not None
              and win.target.name == win.matches[0].record.name
              and win.target.price >= 200
              and win.target.name != "Truthear Hexa"
              and len(win.bands) == 10
              and "Hexa" in win.filename_label.text()
              and win.target.model.replace(" ", "") in
              win.filename_label.text().replace("_", ""),
              f"(Hexa -> {win.target.name if win.target else None}; "
              f"{win.filename_label.text()})")
        check("app shows what it knows (brand/model, — if unknown)",
              "Truthear Hexa" in win.source_info.text())
        # Clicking another Top-5 card re-targets graph + PEQ.
        if len(win.matches) > 1:
            second = win.matches[1].record
            win._select_target(second)
            app.processEvents()
            check("clicking another match re-targets PEQ/export",
                  win.target.name == second.name
                  and second.model.replace(" ", "") in
                  win.filename_label.text().replace("_", ""))
        profile3 = win._profile_dict()
        check("preset keeps colors, line width fixed 5.0",
              "curve_colors" in profile3 and profile3["line_width"] == 5.0)
        # Old preset with a different line_width loads gracefully,
        # lines stay fixed at 5.0 px.
        import ui_main as _ui
        old_profile = dict(profile3, line_width=2.5)
        old_path = Path(tmp) / "old-preset.json"
        save_preset(old_path, old_profile)
        _orig = _ui.QFileDialog.getOpenFileName
        _ui.QFileDialog.getOpenFileName = staticmethod(
            lambda *a, **k: (str(old_path), ""))
        try:
            win._load_preset()
            app.processEvents()
        finally:
            _ui.QFileDialog.getOpenFileName = _orig
        check("old preset line_width ignored, still 5.0 px",
              all(abs(win.graph.curves[k].opts["pen"].widthF() - 5.0) < 0.01
                  for k in win.graph.curves))
        win.close()

    # ---- v1.4.0: accuracy upgrades
    check("flagship pool researched size >= 60, all >= $200",
          len(FLAGSHIP_POOL) >= 60
          and all(e[2] >= 200 and e[3] not in ("", "—")
                  and e[5].startswith("http") for e in FLAGSHIP_POOL),
          f"({len(FLAGSHIP_POOL)} models)")
    w = perceptual_weights()
    check("perceptual weights: voices > deep bass, >8kHz zero",
          w[(GRID >= 1000) & (GRID <= 4000)].mean()
          > w[GRID < 60].mean() * 2
          and w[GRID > 8000].max() == 0.0)
    base = normalized_on_grid(source.freq, source.db)
    err_same, _ = perceptual_rmse(base, base)
    err_shift, offset = perceptual_rmse(base, base + 2.0)
    check("best-level alignment absorbs pure level shift",
          err_same < 0.01 and err_shift < 0.05 and abs(offset + 2.0) < 0.1,
          f"(shift err {err_shift:.3f} dB, offset {offset:+.2f})")
    vocal = base.copy(); vocal[(GRID >= 2000) & (GRID <= 4000)] += 2.0
    deep = base.copy(); deep[GRID < 60] += 2.0
    check("vocal-band difference counts more than deep-bass",
          perceptual_rmse(base, vocal)[0]
          > perceptual_rmse(base, deep)[0] * 1.5)
    check("same-rig confidence > cross-source > demo",
          source_confidence("crinacle", "crinacle")[0] == 1.0
          and source_confidence("crinacle", "squig")[0] == 0.97
          and source_confidence("crinacle", "demo")[0] == 0.94
          and "provisional" in source_confidence("demo", "crinacle")[1])
    check("demo matches labelled provisional in ranking",
          all("provisional" in m.confidence_label for m in matches))
    # v1.5.0 scoring formula: 40/15/15/30 x confidence.
    check("composite = 40% curve + 15% tilt + 15% EQ + 30% arch, "
          "x confidence",
          all(abs(m.score - (0.40 * m.curve_score + 0.15 * m.tilt_score
                             + 0.15 * m.eq_score
                             + 0.30 * m.architecture)
                  * m.confidence) < 1e-6 for m in matches))
    check("components present (tilt/EQ/max-delta)",
          all(m.tilt_score > 0 and m.eq_score > 0
              and m.max_delta_db >= m.rmse_db for m in matches),
          "(" + ", ".join(
              f"{m.record.name} tilt {m.tilt_score:.0f} "
              f"eq {m.eq_score:.0f}" for m in matches[:2]) + ")")
    tilt_same, _ = tilt_score(base, base)
    brighter = base + np.linspace(-2.0, 2.0, len(base))
    tilt_diff, _ = tilt_score(base, brighter)
    check("tilt: identical lean scores 100, tilted curve lower",
          tilt_same > 99.0 and tilt_diff < tilt_same - 20,
          f"(same {tilt_same:.0f}, tilted {tilt_diff:.0f})")
    eq_same, resid_same = eq_feasibility(base, base)
    eq_far, resid_far = eq_feasibility(base, brighter)
    check("EQ feasibility: identical target easiest to reach",
          eq_same > 95.0 and resid_same < 0.05
          and eq_far < eq_same,
          f"(same {eq_same:.0f}/{resid_same:.2f} dB, "
          f"tilted {eq_far:.0f}/{resid_far:.2f} dB)")
    eq_cached = eq_feasibility(base, brighter, cache_key="t|t")
    check("EQ feasibility pair cache consistent",
          eq_feasibility(base, brighter, cache_key="t|t") == eq_cached)
    with tempfile.TemporaryDirectory() as tmp:
        pool_db = DatabaseManager(cache_dir=Path(tmp) / "cache")
        pool_recs = [r for r in pool_db.records if r.price >= 200]
        check("pool metadata applied offline (price/driver known)",
              len(pool_recs) >= 60
              and all(r.driver not in ("", "—") for r in pool_recs),
              f"({len(pool_recs)} higher-tier records)")
        check("no duplicate IE 600 spellings",
              sum(1 for r in pool_db.records
                  if r.name.replace(" ", "") == "SennheiserIE600") == 1)
        from PySide6.QtWidgets import QApplication
        from ui_main import MainWindow
        app = QApplication.instance() or QApplication([])
        win = MainWindow(db=pool_db, auto_sync=False)
        check("honest ceiling + perceptual note in Top-5 tab",
              "Honest ceiling" in win.match_intro.text()
              and "where voices live" in win.match_intro.text()
              and "soundstage" in win.match_intro.text())
        check("merged formula stated in Top-5 tab",
              "40% curve" in win.match_intro.text()
              and "15% tilt" in win.match_intro.text()
              and "EQ feasibility" in win.match_intro.text())
        win.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
