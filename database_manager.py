"""IEM database: Crinacle-first online sync, cache, offline fallback.

Data base (v1.2.0): measurements by Crinacle (crinacle.com), IEC60318-4 /
711 in-ear rig, downloaded on the user's machine from his graphtool
manifest https://crinacle.com/graphing/data/phone_book.json plus the
per-model TXT curves beside it. No Crinacle curve files are bundled with
this app; they are fetched politely (only models needed, then cached in
~/.iem_peq_studio/cache/ with a SQLite index) and attributed in-app.

Fallbacks, each labelled as what it is and never as Crinacle:
squig.link main community database, AutoEq community sources
(HypetheSonics, Super Review, RikudouGoku, ToneDeafMonk, kr0mka —
Crinacle's raw data is not redistributed in AutoEq), and finally the
14 built-in approximate offline demo curves (not lab measurements).
Different measurement rigs give different curves, especially in the
treble — treat every curve as a guide, not absolute truth. Prices are
estimates in USD; unknown price/driver/shell stay unknown ("—").
"""
from __future__ import annotations

import difflib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import quote

import numpy as np

from flagship_pool import FLAGSHIP_POOL

CACHE_DIR = Path.home() / ".iem_peq_studio" / "cache"
ANCHOR_FREQS = np.array([20, 30, 50, 80, 120, 200, 350, 600, 1000, 1500,
                         2000, 3000, 4000, 5500, 7000, 8500, 10000, 13000,
                         16000, 20000], dtype=float)

DEMO_LABEL = "Approximate offline demo curve (not a lab measurement)"
CRINACLE_RIG = "IEC60318-4 / 711"
CRINACLE_LABEL = ("Measurements by Crinacle — crinacle.com "
                  f"({CRINACLE_RIG} rig)")
CRINACLE_CATALOG_LABEL = ("Crinacle index (" + CRINACLE_RIG + ") — curve "
                          "downloads on first use. Measurements by "
                          "Crinacle — crinacle.com")
SQUIG_LABEL = ("Measured curve via squig.link main community database "
               "(not Crinacle's subdomain; rig may vary)")
SOURCE_NOTE = (
    "Curve source: measurements by Crinacle — crinacle.com "
    "(IEC60318-4 / 711 rig), downloaded to your Mac on first launch / "
    "Sync and cached for offline use; no Crinacle files are bundled "
    "with the app. Models Crinacle has not measured fall back to the "
    "squig.link main community database or AutoEq community sources "
    "(HypetheSonics, Super Review, RikudouGoku, ToneDeafMonk, kr0mka; "
    "Crinacle's raw data is not redistributed in AutoEq), and finally "
    "to clearly labelled approximate demo curves. Every curve keeps "
    "its own source label — a fallback is never labelled Crinacle.")
CRINACLE_MANIFEST_URL = "https://crinacle.com/graphing/data/phone_book.json"
CRINACLE_DATA_BASE = "https://crinacle.com/graphing/data/"
CRINACLE_INDEX_FILE = "crinacle_phone_book_711.json"
# Built-in display name (normalized) -> Crinacle index name (normalized),
# where Crinacle lists the same model under a slightly different name.
_CRINACLE_ALIASES = {
    "tinhifit3plus": "tint3plus",
    "moondroparia2021": "moondroparia",
    "truthearcrinaclezeroblue": "truthearzero",
    "campfirevega2020": "campfirevega",
}


@dataclass
class IEMRecord:
    brand: str
    model: str
    price: float
    driver: str
    shell: str
    freq: np.ndarray = field(default_factory=lambda: ANCHOR_FREQS.copy())
    db: np.ndarray = field(default_factory=lambda: np.zeros(len(ANCHOR_FREQS)))
    source_label: str = DEMO_LABEL
    source_kind: str = "demo"  # crinacle | squig | autoeq | demo
    rig: str = ""
    file_stem: str = ""  # Crinacle curve file stem, for lazy download

    @property
    def name(self) -> str:
        return f"{self.brand} {self.model}"

    @property
    def has_curve(self) -> bool:
        return len(self.db) >= 2 and len(self.freq) >= 2


def _demo_curve(anchors: list[float], ripple_seed: int) -> np.ndarray:
    """Smooth approximate curve from anchor dB values (relative, 1 kHz = 0)."""
    grid = np.logspace(np.log10(20), np.log10(20000), 260)
    base = np.interp(np.log10(grid), np.log10(ANCHOR_FREQS), np.array(anchors))
    # Small deterministic ripple so curves do not look like straight lines.
    rng = np.random.default_rng(ripple_seed)
    phase = rng.uniform(0, 6.28, 3)
    ripple = (0.18 * np.sin(np.log2(grid / 20) * 5.1 + phase[0])
              + 0.12 * np.sin(np.log2(grid / 20) * 11.7 + phase[1]))
    ripple *= np.clip((grid - 1500) / 4000, 0, 1)  # treble only
    db = base + ripple
    db -= np.interp(np.log10(1000), np.log10(grid), db)
    return grid, db


# brand, model, est. price USD, driver, shell, anchor dB shape
_FALLBACK = [
    ("Simgot", "EW200", 39, "1DD", "Metal",
     [7.5, 8, 8, 7.5, 6, 3.5, 1, 0, 0, 1, 3.5, 6, 5.5, 6.5, 8, 4, 2, 0, -4, -10]),
    ("7Hz", "Elua Ultra", 39, "Dual DD", "Metal",
     [8, 8.5, 8.5, 8, 6.5, 4, 1.5, 0.2, 0, 0.5, 2.5, 5, 5, 5.5, 7, 3.5, 1.5, -1, -5, -11]),
    ("TinHiFi", "T3 Plus", 69, "1DD", "Resin",
     [6, 7, 7.5, 7, 6, 4, 2, 0.5, 0, 0.8, 3, 6.5, 7, 6, 7.5, 4, 2, -1, -5, -11]),
    ("Moondrop", "Aria 2021", 79, "1DD", "Metal",
     [5.5, 6.5, 7, 7, 6, 4.5, 2.5, 0.8, 0, 0.5, 2.5, 5.5, 5, 4.5, 6, 3.5, 2, -1, -6, -12]),
    ("BLON", "BL-03", 38, "1DD", "Metal",
     [9, 10, 10, 9.5, 8, 5.5, 2.5, 0.5, 0, 0.2, 2, 4.5, 4, 3.5, 5, 2.5, 0.5, -2, -7, -13]),
    ("Tripowin", "Lea", 25, "1DD", "Resin",
     [4, 5, 5.5, 5.5, 5, 3.5, 2, 0.8, 0, 0.6, 2.8, 6, 6.5, 6, 7, 4, 2.5, 0, -4, -10]),
    ("Truthear", "Crinacle Zero Blue", 49, "Dual DD", "Resin",
     [7, 8, 8.5, 8, 6.5, 4, 1.5, 0.2, 0, 0.5, 3, 6, 5.5, 5, 6.5, 4, 3, 1, -3, -9]),
    ("Tanchjim", "Oxygen", 269, "1DD", "Metal",
     [3.5, 4.5, 5, 5.5, 5, 4, 2.5, 0.8, 0, 0.8, 3.2, 6.5, 6.5, 5.5, 7, 4.5, 3.5, 1.5, -2, -8]),
    ("Simgot", "EA1000", 219, "1DD", "Metal",
     [6, 7, 7.5, 7, 6, 4, 1.8, 0.3, 0, 0.8, 3.5, 6.5, 6, 6.5, 8.5, 5, 4, 2, -2, -8]),
    ("Softears", "Twilight", 930, "1DD", "Metal",
     [4, 5, 5.5, 5.5, 5, 4, 2.8, 1, 0, 0.6, 2.8, 5.8, 5.5, 5, 6, 4, 3.5, 2.5, 0, -6]),
    ("Sennheiser", "IE 600", 699, "1DD", "Metal",
     [6.5, 7.5, 8, 7.5, 6, 3.5, 1.2, 0, 0, 0.5, 2.8, 5.5, 5, 5.5, 7.5, 5, 4.5, 3, 0, -6]),
    ("Moondrop", "Variations", 520, "Tribrid", "Resin",
     [8.5, 9.5, 10, 9.5, 7.5, 4.5, 2, 0.3, 0, 0.6, 3, 6, 5.5, 4.5, 5.5, 4, 3.5, 2, -1, -7]),
    ("Moondrop", "Illumination", 799, "1DD", "Metal",
     [2.5, 3.5, 4.5, 5, 5, 4.5, 3, 1.2, 0, 0.5, 2.5, 5, 5.5, 6, 8, 5, 3.5, 1, -3, -9]),
    ("Campfire", "Vega 2020", 899, "1DD", "Metal",
     [9.5, 10.5, 11, 10.5, 9, 6, 3, 0.8, 0, 0.3, 2.2, 4.8, 4.5, 4, 5.5, 3, 1.5, -1, -6, -12]),
]


def fallback_records() -> list[IEMRecord]:
    records = []
    for i, (brand, model, price, driver, shell, anchors) in enumerate(_FALLBACK):
        grid, db = _demo_curve(anchors, ripple_seed=1000 + i)
        records.append(IEMRecord(brand, model, float(price), driver, shell,
                                 grid, db, DEMO_LABEL))
    return records


# ------------------------------------------------------- flagship pool
# v1.4.0: researched metadata (est. USD price / driver / shell, each
# verified from a manufacturer/retailer/review source — see
# flagship_pool.py) for higher-tier models in Crinacle's catalog.
# This is what makes the nearest-match pool genuinely large instead
# of only the handful of built-in flagships.
POOL_BY_NORM = {}


def _pool_norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


for _entry in FLAGSHIP_POOL:
    POOL_BY_NORM[_pool_norm(f"{_entry[0]} {_entry[1]}")] = _entry
POOL_NAMES = {f"{e[0]} {e[1]}" for e in FLAGSHIP_POOL}


def apply_pool_metadata(record: IEMRecord) -> IEMRecord:
    """Fill/refresh price+driver+shell from the researched pool table."""
    entry = POOL_BY_NORM.get(_pool_norm(record.name))
    if entry is None:
        # Built-in alias spellings (e.g. Campfire Vega 2020 -> Vega).
        alias = _CRINACLE_ALIASES.get(_pool_norm(record.name))
        entry = POOL_BY_NORM.get(alias) if alias else None
    if entry is not None:
        _brand, _model, price, driver, shell = entry[:5]
        if price:
            record.price = float(price)
        if driver and driver != "—":
            record.driver = driver
        if shell and shell != "—":
            record.shell = shell
    return record


# ------------------------------------------------------------- FR text files
def parse_fr_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse squiglink/REW .txt or AutoEq .csv (freq, dB) content."""
    freqs, values = [], []
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not line or line.startswith(("*", "#", ";")):
            continue
        parts = re.split(r"[\t,; ]+", line)
        if len(parts) < 2:
            continue
        try:
            f, v = float(parts[0]), float(parts[1])
        except ValueError:
            continue  # header rows such as "frequency,raw"
        if 5.0 <= f <= 40000.0 and math.isfinite(v):
            freqs.append(f); values.append(v)
    if len(freqs) < 10:
        raise ValueError("No usable frequency-response points found in file.")
    order = np.argsort(freqs)
    return np.array(freqs)[order], np.array(values)[order]


def reference_curve(name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Approximate Harman IE 2019 / IEF Neutral shapes (guide only)."""
    shapes = {
        "Harman IE 2019": [6, 7, 7.5, 7.5, 6.5, 4.5, 2.2, 0.6, 0, 0.8, 3.2,
                           6.2, 5.8, 5.2, 6.2, 4.2, 3.2, 1.2, -2, -8],
        "IEF Neutral": [3, 4, 4.5, 4.8, 4.5, 3.8, 2.4, 0.8, 0, 0.7, 3.0,
                        6.0, 5.8, 5.0, 6.0, 4.0, 3.0, 1.0, -2, -8],
    }
    if name not in shapes:
        return None
    grid = np.logspace(np.log10(20), np.log10(20000), 260)
    db = np.interp(np.log10(grid), np.log10(ANCHOR_FREQS),
                   np.array(shapes[name], dtype=float))
    db -= np.interp(np.log10(1000), np.log10(grid), db)
    return grid, db


# ------------------------------------------------------------------- SQLite
class DatabaseManager:
    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "index.sqlite"
        self._init_db()
        self.records: list[IEMRecord] = []
        self.last_curve_error = ""
        self.load()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS iems (
                       name TEXT PRIMARY KEY, brand TEXT, model TEXT,
                       price REAL, driver TEXT, shell TEXT,
                       source_label TEXT, curve_file TEXT,
                       updated_at REAL, source_kind TEXT, rig TEXT,
                       file_stem TEXT)""")
            # Migrate v1.0.0 databases that lack the new columns.
            cols = {row[1] for row in
                    conn.execute("PRAGMA table_info(iems)")}
            for col in ("source_kind", "rig", "file_stem"):
                if col not in cols:
                    conn.execute(
                        f"ALTER TABLE iems ADD COLUMN {col} TEXT")

    def _upsert(self, record: IEMRecord, curve_file: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO iems VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?)",
                (record.name, record.brand, record.model, record.price,
                 record.driver, record.shell, record.source_label,
                 curve_file, time.time(), record.source_kind, record.rig,
                 record.file_stem))

    def _upsert_many(self, records) -> None:
        """Catalog upsert that preserves any already-cached curve file."""
        with self._connect() as conn:
            existing = {row[0]: row[1:] for row in conn.execute(
                "SELECT name, curve_file, source_label, source_kind, "
                "price, driver, shell FROM iems").fetchall()}
            rows = []
            for r in records:
                prev = existing.get(r.name)
                if prev and prev[0]:
                    # A cached curve keeps its honest source label/kind
                    # and known metadata; catalog refresh must not
                    # relabel a community curve as Crinacle (or erase
                    # known price/driver/shell with unknowns).
                    rows.append((r.name, r.brand, r.model,
                                 r.price or prev[3],
                                 r.driver if r.driver != "—" else prev[4],
                                 r.shell if r.shell != "—" else prev[5],
                                 prev[1], prev[0], time.time(),
                                 prev[2], r.rig, r.file_stem))
                else:
                    rows.append((r.name, r.brand, r.model, r.price,
                                 r.driver, r.shell, r.source_label,
                                 "", time.time(), r.source_kind, r.rig,
                                 r.file_stem))
            conn.executemany(
                "INSERT OR REPLACE INTO iems VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    @property
    def has_crinacle_index(self) -> bool:
        return (self.cache_dir / CRINACLE_INDEX_FILE).exists()

    def load(self) -> list[IEMRecord]:
        """Offline-first: fallback + catalog, upgraded by synced curves."""
        by_name = {r.name: r for r in fallback_records()}
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT name, brand, model, price, driver, shell, "
                    "source_label, curve_file, source_kind, rig, file_stem "
                    "FROM iems").fetchall()
        except sqlite3.Error:
            rows = []
        for (name, brand, model, price, driver, shell, label, curve_file,
             kind, rig, file_stem) in rows:
            base = by_name.get(name)
            if not curve_file:
                if base is not None:
                    # Built-in known to Crinacle but curve not downloaded
                    # yet: keep demo curve, remember where to fetch it.
                    if file_stem:
                        base.file_stem = file_stem
                        base.rig = rig or CRINACLE_RIG
                        if base.source_label == DEMO_LABEL:
                            base.source_kind = kind or "crinacle"
                    continue
                # Catalog-only model from the Crinacle index: metadata
                # unknown stays unknown; curve downloads on first use.
                by_name[name] = IEMRecord(
                    brand or "", model or name, float(price or 0),
                    driver or "—", shell or "—",
                    np.array([]), np.array([]),
                    label or CRINACLE_CATALOG_LABEL,
                    kind or "crinacle", rig or CRINACLE_RIG,
                    file_stem or "")
                continue
            path = self.cache_dir / curve_file
            if not path.exists():
                continue
            try:
                freq, db = parse_fr_text(path.read_text(
                    encoding="utf-8", errors="ignore"))
            except (OSError, ValueError):
                continue
            by_name[name] = IEMRecord(
                brand or (base.brand if base else ""),
                model or (base.model if base else name),
                float(price) if price else (base.price if base else 0),
                driver if driver not in (None, "", "—")
                else (base.driver if base else "—"),
                shell if shell not in (None, "", "—")
                else (base.shell if base else "—"),
                freq, db, label or "Synced curve",
                kind or "synced", rig or "", file_stem or "")
        # A cached Crinacle index file makes the full catalog searchable
        # immediately, even before/without SQLite catalog rows.
        index_path = self.cache_dir / CRINACLE_INDEX_FILE
        if index_path.exists() and len(by_name) <= len(_FALLBACK) + 5:
            try:
                cached = json.loads(index_path.read_text(encoding="utf-8"))
                for brand, model, file_stem in _crinacle_entries(cached):
                    name = f"{brand} {model}"
                    existing = by_name.get(name)
                    if existing is None:
                        alias = next(
                            (r for r in by_name.values()
                             if _CRINACLE_ALIASES.get(_norm(r.name))
                             == _norm(name)), None)
                        if alias is not None:
                            alias.file_stem = file_stem
                            alias.rig = CRINACLE_RIG
                            continue
                        by_name[name] = IEMRecord(
                            brand, model, 0.0, "—", "—",
                            np.array([]), np.array([]),
                            CRINACLE_CATALOG_LABEL, "crinacle",
                            CRINACLE_RIG, file_stem)
                    elif not existing.file_stem:
                        existing.file_stem = file_stem
                        existing.rig = CRINACLE_RIG
            except (OSError, ValueError):
                pass
        # Flagship-pool models are known even before the first Sync
        # (metadata only; curves download on Sync / first use), and
        # every record gets researched pool metadata where available.
        for entry in FLAGSHIP_POOL:
            name = f"{entry[0]} {entry[1]}"
            if name not in by_name and not any(
                    _pool_norm(r.name) == _pool_norm(name)
                    or _CRINACLE_ALIASES.get(_pool_norm(r.name))
                    == _pool_norm(name) for r in by_name.values()):
                by_name[name] = IEMRecord(
                    entry[0], entry[1], float(entry[2]), entry[3],
                    entry[4], np.array([]), np.array([]),
                    CRINACLE_CATALOG_LABEL, "crinacle", CRINACLE_RIG, "")
        for record in by_name.values():
            apply_pool_metadata(record)
        self.records = sorted(by_name.values(), key=lambda r: r.name.lower())
        for record in self.records:
            if record.source_label == DEMO_LABEL and not record.file_stem:
                self._upsert(record)
        return self.records

    def get(self, name: str) -> Optional[IEMRecord]:
        for record in self.records:
            if record.name == name:
                return record
        return None

    @property
    def catalog_count(self) -> int:
        """Models searchable right now (built-ins + Crinacle catalog)."""
        return len(self.records)

    @property
    def has_full_catalog(self) -> bool:
        return len(self.records) > 100

    # ------------------------------------------------------------- search
    @staticmethod
    def _search_score(query: str, record: IEMRecord) -> float:
        """Fuzzy score for typing a partial / imperfect IEM name.

        "hexa" must find Truthear Hexa, "blessing" Moondrop Blessing,
        "timeless" 7Hz Timeless — the user does not need the exact
        full database name, and does not need to own the IEM.
        """
        q = _norm(query)
        if not q:
            return 0.0
        name = _norm(record.name)
        model = _norm(record.model)
        brand = _norm(record.brand)
        if q == name or q == model:
            return 1000.0
        if name.startswith(q) or model.startswith(q):
            return 820.0 - min(len(name) - len(q), 60)
        if q in model:
            return 720.0 - min(len(model) - len(q), 80)
        if q in name:
            return 640.0 - min(len(name) - len(q), 80)
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        words = re.findall(r"[a-z0-9]+", record.name.lower())
        if tokens and all(any(tok in word for word in words)
                          for tok in tokens):
            return 560.0
        if brand and q in brand:
            return 420.0
        # Typo tolerance: best word-level similarity.
        best = 0.0
        for tok in tokens:
            for word in words:
                best = max(best, difflib.SequenceMatcher(
                    None, tok, word).ratio())
        if best >= 0.80:
            return 300.0 + best * 220.0
        return difflib.SequenceMatcher(None, q, name).ratio() * 200.0

    def search(self, query: str, limit: int = 30,
               records: list[IEMRecord] | None = None,
               min_score: float = 300.0) -> list[IEMRecord]:
        """Search the FULL catalog (built-ins + every Crinacle model)."""
        pool = records if records is not None else self.records
        query = (query or "").strip()
        if not query:
            return list(pool[:limit])
        scored = [(self._search_score(query, r), r) for r in pool]
        scored = [(s, r) for s, r in scored if s >= min_score]
        scored.sort(key=lambda pair: (-pair[0], pair[1].name.lower()))
        return [r for _s, r in scored[:limit]]

    def suggestions(self, query: str, limit: int = 5) -> list[IEMRecord]:
        """Closest names for a query with no good match."""
        scored = sorted(
            ((self._search_score(query, r), r) for r in self.records),
            key=lambda pair: (-pair[0], pair[1].name.lower()))
        return [r for _s, r in scored[:limit]]

    def resolve(self, query: str) -> Optional[IEMRecord]:
        """Exact name, else the best fuzzy match for a typed name."""
        query = (query or "").strip()
        if not query:
            return None
        exact = self.get(query)
        if exact is not None:
            return exact
        q = _norm(query)
        for record in self.records:
            if _norm(record.name) == q or _norm(record.model) == q:
                return record
        results = self.search(query, limit=1)
        return results[0] if results else None

    # ------------------------------------------------------------------ sync
    @staticmethod
    def _session():
        import requests  # local: app must open even if requests breaks
        session = requests.Session()
        session.headers["User-Agent"] = (
            "IEM-Flagship-Matcher-PEQ-Studio/1.2 "
            "(personal desktop app; polite sync, cached)")
        session.headers["Accept"] = "application/json,text/plain,*/*"
        return session

    def _download_crinacle_curve(self, session, record: IEMRecord,
                                 timeout: float) -> bool:
        """Fetch L/R TXT curves for one model from crinacle.com."""
        curves, statuses = [], []
        challenged = False
        for attempt in range(2):
            if attempt:
                time.sleep(2.5)  # polite backoff, one retry only
            for channel in ("L", "R"):
                url = CRINACLE_DATA_BASE + quote(
                    f"{record.file_stem} {channel}.txt")
                try:
                    resp = session.get(
                        url, timeout=timeout,
                        headers={"Referer":
                                 "https://crinacle.com/graphs/graphtool/"})
                    statuses.append(resp.status_code)
                    # Cloudflare sometimes answers 403, or 200 with an
                    # HTML challenge page, instead of the TXT file;
                    # only accept real curves.
                    if "text/html" in resp.headers.get(
                            "content-type", ""):
                        challenged = True  # Cloudflare challenge page
                    elif resp.ok:
                        curves.append(parse_fr_text(resp.text))
                except Exception as exc:
                    statuses.append(exc.__class__.__name__)
            if curves or challenged:
                # A challenge page will not clear on an immediate
                # retry; fall through to labelled fallbacks instead
                # of stalling Sync on every pool model.
                break
        if not curves:
            self.last_curve_error = (
                f"Crinacle curve for {record.name} could not be "
                f"downloaded (responses: {statuses}). It may be blocked "
                "or you may be offline; nothing was changed.")
            return False
        freq, db = _average_curves(curves)
        fname = re.sub(r"[^A-Za-z0-9]+", "_", record.name) + ".txt"
        _write_curve(self.cache_dir / fname, freq, db)
        record.freq, record.db = freq, db
        record.source_label = CRINACLE_LABEL
        record.source_kind = "crinacle"
        record.rig = CRINACLE_RIG
        self._upsert(record, fname)
        return True

    def ensure_curve(self, record: IEMRecord,
                     timeout: float = 12.0) -> bool:
        """Make sure a model has a curve, downloading it on first use.

        Any catalog model works, owned or not: Crinacle first; if that
        download is blocked/offline, squig.link community then AutoEq
        community, each labelled as what it is. A built-in still on a
        demo curve also tries to upgrade, keeping the demo if blocked.
        """
        if record.has_curve and record.source_label != DEMO_LABEL:
            return True
        session = self._session()
        errors = []
        if record.file_stem:
            try:
                if self._download_crinacle_curve(session, record, timeout):
                    return True
                errors.append(self.last_curve_error)
            except Exception as exc:
                errors.append(f"Crinacle: {exc.__class__.__name__}")
        # A built-in still on a demo curve also tries the labelled
        # community fallbacks before keeping the demo — otherwise the
        # demo source curve is compared against measured candidates
        # and the Top-5 ranking is distorted by mixed data.
        # Catalog model with no curve yet: same fallbacks.
        say = lambda _msg: None  # noqa: E731
        try:
            if self._sync_squig(session, [record], say, timeout, 1):
                self.last_curve_error = ""
                return True
        except Exception as exc:
            errors.append(f"squig.link: {exc.__class__.__name__}")
        try:
            if self._sync_autoeq(session, [record], say, timeout, 1):
                self.last_curve_error = ""
                return True
        except Exception as exc:
            errors.append(f"AutoEq: {exc.__class__.__name__}")
        self.last_curve_error = (
            f"Curve for {record.name} could not be downloaded "
            f"({'; '.join(e for e in errors if e)}). "
            "Check your connection and try again — the model stays "
            "searchable.")
        # Demo curve remains usable (labelled as demo) if upgrade fails.
        return record.has_curve

    def fetch_index(self, progress: Callable[[str], None] | None = None,
                    timeout: float = 15.0) -> dict:
        """Download/cache ONLY the Crinacle index (no curve downloads).

        This is what makes typing any IEM name work: after it, the full
        catalog is searchable and each curve downloads on demand.
        Never raises; returns a plain-language status dict.
        """
        def say(msg: str) -> None:
            if progress:
                progress(msg)
        try:
            count, _curves, _matched = self._sync_crinacle(
                self._session(), say, timeout, budget=0)
            self.load()
            return {"ok": True, "catalog_models": count,
                    "searchable": self.catalog_count,
                    "message": (f"{self.catalog_count:,} IEMs searchable "
                                f"(Crinacle index, {CRINACLE_RIG}). "
                                "Type any name — curves download when "
                                "you add them.")}
        except Exception as exc:
            return {"ok": False, "catalog_models": 0,
                    "searchable": self.catalog_count,
                    "message": ("Could not download the Crinacle index "
                                f"({exc.__class__.__name__}). Searching "
                                f"the {self.catalog_count} models already "
                                "on this Mac; check your connection "
                                "and press Sync to retry.")}

    def _sync_crinacle(self, session, say, timeout, budget):
        """Primary source: Crinacle 711 manifest + built-in curves.

        The full index becomes the browsable catalog (curves download
        lazily on first use, so sync stays polite); curves for the 14
        built-ins download now (budget=0: index only, no curves).
        Returns (catalog_models, curves, matched).
        """
        say("Contacting crinacle.com (measurements by Crinacle, "
            f"{CRINACLE_RIG} rig)…")
        resp = session.get(CRINACLE_MANIFEST_URL, timeout=timeout)
        resp.raise_for_status()
        index = resp.json()
        (self.cache_dir / CRINACLE_INDEX_FILE).write_text(
            json.dumps(index), encoding="utf-8")
        entries = _crinacle_entries(index)
        say(f"Crinacle index received ({len(entries)} models, "
            f"{CRINACLE_RIG}).")

        builtins = {r.name: r for r in fallback_records()}
        live = {r.name: r for r in self.records}
        by_norm = {}
        for name, record in live.items():
            by_norm[_norm(name)] = record
        for norm_name, alias in _CRINACLE_ALIASES.items():
            for name, record in live.items():
                if _norm(name) == norm_name:
                    by_norm[alias] = record

        catalog = curves = matched = 0
        to_fetch: list[IEMRecord] = []
        catalog_records: list[IEMRecord] = []
        for brand, model, file_stem in entries:
            record = by_norm.get(_norm(f"{brand} {model}"))
            if record is None:
                record = IEMRecord(
                    brand, model, 0.0, "—", "—",
                    np.array([]), np.array([]), CRINACLE_CATALOG_LABEL,
                    "crinacle", CRINACLE_RIG, file_stem)
                apply_pool_metadata(record)
                self.records.append(record)
                by_norm[_norm(record.name)] = record
                catalog += 1
                if record.name in POOL_NAMES:
                    to_fetch.append(record)
            else:
                record.file_stem = file_stem
                record.rig = CRINACLE_RIG
                apply_pool_metadata(record)
                if record.name in builtins:
                    matched += 1
                if record.name in builtins or record.name in POOL_NAMES:
                    # Crinacle is primary: also retry models that fell
                    # back to community/demo data on an earlier sync.
                    # The whole flagship pool prefetches here (bounded
                    # by budget, politely paced, then cached) so the
                    # nearest-match ranking sees the full pool.
                    if record.source_label != CRINACLE_LABEL:
                        to_fetch.append(record)
            catalog_records.append(record)
        self._upsert_many(catalog_records)
        for record in to_fetch:
            if curves >= budget:
                break
            if self._download_crinacle_curve(session, record, timeout):
                curves += 1
                say(f"Downloaded {record.name} from Crinacle "
                    f"({curves})…")
            time.sleep(0.35)  # polite pacing between models
        return len(entries), curves, matched

    def sync(self, progress: Callable[[str], None] | None = None,
             max_downloads: int = 220, timeout: float = 12.0) -> dict:
        """Crinacle-first sync with honest fallbacks. Never raises.

        1) Crinacle (primary): 711 manifest -> full catalog + curves for
           the built-ins. Other catalog curves download on first use.
        2) squig.link community, then 3) AutoEq community — only for
           built-ins still on demo curves, labelled as community data.
        """
        def say(msg: str) -> None:
            if progress:
                progress(msg)

        self.last_curve_error = ""
        session = self._session()
        errors: list[str] = []
        catalog = crinacle_curves = matched = fallback_curves = 0

        try:
            catalog, crinacle_curves, matched = self._sync_crinacle(
                session, say, timeout, max_downloads)
        except Exception as exc:  # offline / blocked / bad JSON
            errors.append(f"Crinacle: {exc.__class__.__name__}")
            say("Crinacle could not be reached; trying community "
                "fallbacks for the built-in models…")

        builtin_names = {r.name for r in fallback_records()}
        wanted_names = builtin_names | POOL_NAMES
        still_demo = [r for r in self.records
                      if r.name in wanted_names
                      and (r.source_label == DEMO_LABEL
                           or not r.has_curve)]
        downloaded = crinacle_curves
        if still_demo and downloaded < max_downloads:
            try:
                fallback_curves += self._sync_squig(
                    session, still_demo, say, timeout,
                    max_downloads - downloaded)
                downloaded += fallback_curves
            except Exception as exc:
                errors.append(f"squig.link: {exc.__class__.__name__}")
        still_demo = [r for r in self.records
                      if r.name in wanted_names
                      and (r.source_label == DEMO_LABEL
                           or not r.has_curve)]
        if still_demo and downloaded < max_downloads:
            try:
                say("Checking AutoEq community sources on GitHub…")
                got = self._sync_autoeq(
                    session, still_demo, say, timeout,
                    max_downloads - downloaded)
                fallback_curves += got
                downloaded += got
            except Exception as exc:
                errors.append(f"AutoEq: {exc.__class__.__name__}")

        self.load()
        demo_left = sum(1 for r in self.records
                        if r.name in builtin_names
                        and r.source_label == DEMO_LABEL)
        pool_ready = sum(1 for r in self.records
                         if r.name in POOL_NAMES and r.has_curve
                         and r.source_label != DEMO_LABEL)
        if catalog or downloaded:
            message = (
                f"Sync finished: Crinacle catalog {catalog} "
                f"models ({CRINACLE_RIG}); {crinacle_curves} Crinacle "
                f"curve(s) and {fallback_curves} community fallback "
                f"curve(s) cached in {self.cache_dir}; flagship pool "
                f"{pool_ready}/{len(POOL_NAMES)} models with measured "
                f"curves ready for matching; {demo_left} of "
                "the 14 built-ins still on labelled demo curves. Other "
                "Crinacle models download their curve on first use. "
                "Measurements by Crinacle — crinacle.com.")
        elif errors:
            message = ("Sync could not reach the online databases "
                       f"({'; '.join(errors)}). Nothing was changed — "
                       "the offline demo database is still active. "
                       "Check your internet connection and try again.")
        else:
            message = ("Sync finished, but no published curves matched. "
                       "The offline demo database is still active.")
        say(message)
        return {"downloaded": downloaded,
                "crinacle_curves": crinacle_curves,
                "fallback_curves": fallback_curves,
                "catalog_models": catalog,
                "matched_builtins": matched,
                "demo_left": demo_left, "pool_ready": pool_ready,
                "pool_size": len(POOL_NAMES),
                "errors": errors, "message": message}

    def _sync_squig(self, session, records, say, timeout, budget) -> int:
        """squig.link main community database (NOT Crinacle's subdomain)."""
        say("Contacting squig.link community index…")
        resp = session.get("https://squig.link/data/phone_book.json",
                           timeout=timeout)
        resp.raise_for_status()
        index = resp.json()
        (self.cache_dir / "phone_book.json").write_text(
            json.dumps(index), encoding="utf-8")
        entries = _phone_book_entries(index)
        wanted = {r.name.lower(): r for r in records}
        count = 0
        for brand, model, file_stem, price in entries:
            if count >= budget:
                break
            record = wanted.get(f"{brand} {model}".lower()) or \
                _match_wanted(wanted, brand, model)
            if record is None or (record.has_curve
                                  and record.source_label != DEMO_LABEL):
                continue
            curves = []
            for channel in ("L", "R"):
                url = ("https://squig.link/data/"
                       + quote(f"{file_stem} {channel}.txt"))
                try:
                    r = session.get(url, timeout=timeout)
                    if r.ok and "text/html" not in r.headers.get(
                            "content-type", ""):
                        curves.append(parse_fr_text(r.text))
                except Exception:
                    pass
            if not curves:
                continue
            freq, db = _average_curves(curves)
            fname = re.sub(r"[^A-Za-z0-9]+", "_", record.name) + ".txt"
            _write_curve(self.cache_dir / fname, freq, db)
            record.freq, record.db = freq, db
            record.source_label = SQUIG_LABEL
            record.source_kind = "squig"
            if price:
                record.price = float(price)
            self._upsert(record, fname)
            count += 1
            say(f"Downloaded {record.name} from squig.link community "
                f"({count})…")
        return count

    def _sync_autoeq(self, session, records, say, timeout, budget) -> int:
        """AutoEq layout: measurements/<source>/data/in-ear/<rig>/<model>.csv

        Crinacle's own raw folder is not redistributed in the repo (only a
        name index), so we check community sources that publish CSVs there.
        """
        headers = {"Accept": "application/vnd.github+json"}
        remaining = {r.name: r for r in records}
        count = 0
        for source in ("HypetheSonics", "Super Review", "RikudouGoku",
                       "ToneDeafMonk", "kr0mka"):
            if not remaining or count >= budget:
                break
            base = ("https://api.github.com/repos/jaakkopasanen/AutoEq/"
                    f"contents/measurements/{quote(source)}/data/in-ear")
            resp = session.get(base, timeout=timeout, headers=headers)
            if not resp.ok:
                continue
            rigs = [i for i in resp.json() if i.get("type") == "dir"]
            for rig in rigs:
                if not remaining or count >= budget:
                    break
                listing = session.get(rig["url"], timeout=timeout,
                                      headers=headers)
                if not listing.ok:
                    continue
                files = [i for i in listing.json()
                         if i.get("type") == "file"
                         and i["name"].lower().endswith(".csv")]
                for name, record in list(remaining.items()):
                    if count >= budget:
                        break
                    item = _match_autoeq_file(files, record)
                    if item is None or not item.get("download_url"):
                        continue
                    r = session.get(item["download_url"], timeout=timeout)
                    if not r.ok:
                        continue
                    try:
                        freq, db = parse_fr_text(r.text)
                    except ValueError:
                        continue
                    fname = re.sub(r"[^A-Za-z0-9]+", "_", record.name) + ".txt"
                    _write_curve(self.cache_dir / fname, freq, db)
                    record.freq, record.db = freq, db
                    record.source_label = (
                        f"Measured curve via AutoEq community source "
                        f"{source} (not Crinacle raw data; "
                        "github.com/jaakkopasanen/AutoEq)")
                    record.source_kind = "autoeq"
                    self._upsert(record, fname)
                    del remaining[name]
                    count += 1
                    say(f"Downloaded {record.name} from AutoEq/{source} "
                        f"({count})…")
        return count



def _choose_file_stem(file_field, suffix_field, model: str) -> str:
    """Pick the plainest variant file from a Crinacle index entry.

    Entries may list several files (samples S1..S10, colour variants,
    Bass+/10-ohm variants). Prefer the file matching a year in the model
    name (e.g. Vega 2020), then a plain file with no sample/variant
    markers, then the first non-pre-production sample.
    """
    files = file_field if isinstance(file_field, list) else [file_field]
    files = [str(f).strip() for f in files if str(f).strip()]
    if not files:
        return model
    suffixes = suffix_field if isinstance(suffix_field, list) else []
    suffixes = [str(x) for x in suffixes] + [""] * (len(files) - len(suffixes))

    def score(pair):
        stem, suffix = pair
        text = f"{stem} {suffix}".lower()
        points = 0
        year = re.search(r"(20\d\d)", model)
        if year and year.group(1) in stem:
            points -= 100
        if "pre-production" in text:
            points += 50
        if "bass+" in text or "10ohm" in text.replace(" ", ""):
            points += 40
        if re.search(r"\bs\d+\b", text):
            points += 10
        return points

    return min(zip(files, suffixes), key=score)[0]


def _crinacle_entries(index) -> list[tuple[str, str, str]]:
    """Crinacle phone_book: [{name: brand, phones: [{name, file, suffix}]}]."""
    entries = []
    if not isinstance(index, list):
        return entries
    for brand_entry in index:
        if not isinstance(brand_entry, dict):
            continue
        brand = str(brand_entry.get("name", "")).strip()
        for phone in brand_entry.get("phones", []) or []:
            if not isinstance(phone, dict):
                continue
            model = str(phone.get("name", "")).strip()
            if brand and model:
                entries.append((brand, model, _choose_file_stem(
                    phone.get("file") or f"{brand} {model}",
                    phone.get("suffix"), model)))
    return entries



def _match_autoeq_file(files, record):
    rec_key = _norm(record.name)
    model_key = _norm(record.model)
    exact, loose = None, None
    for item in files:
        stem = _norm(item["name"][:-4])
        if stem == rec_key or _ALIASES.get(rec_key, rec_key) == stem:
            exact = item
            break
        if loose is None and model_key and model_key in stem \
                and _norm(record.brand) in stem:
            loose = item
    return exact or loose

def _phone_book_entries(index) -> list[tuple[str, str, str, float]]:
    """Squiglink phone_book: [{name: brand, phones: [{name, file, price}]}]."""
    entries = []
    if not isinstance(index, list):
        return entries
    for brand_entry in index:
        if not isinstance(brand_entry, dict):
            continue
        brand = str(brand_entry.get("name", "")).strip()
        for phone in brand_entry.get("phones", []) or []:
            if not isinstance(phone, dict):
                continue
            model = str(phone.get("name", "")).strip()
            raw_file = phone.get("file") or f"{brand} {model}"
            if isinstance(raw_file, list):
                # Variants (tips/samples): prefer the plain model file.
                plain = [f for f in raw_file
                         if str(f).strip().lower() == f"{brand} {model}".lower()]
                file_stem = str(plain[0] if plain else raw_file[0]).strip() \
                    if raw_file else f"{brand} {model}"
            else:
                file_stem = str(raw_file).strip()
            try:
                price = float(str(phone.get("price") or "0")
                              .replace("$", "").replace(",", "").strip() or 0)
            except (TypeError, ValueError):
                price = 0.0
            if brand and model:
                entries.append((brand, model, file_stem, price))
    return entries


_ALIASES = {
    "moondroparia2021": "moondroparia",
    "tinhifit3plus": "tinhifit3plus",
    "truthearcrinaclezeroblue": "truthearzeroblue",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _match_wanted(wanted: dict, brand: str, model: str):
    key = _norm(f"{brand} {model}")
    for record in wanted.values():
        rec_key = _norm(record.name)
        if _ALIASES.get(rec_key, rec_key) == _ALIASES.get(key, key):
            return record
    return None


def _average_curves(curves) -> tuple[np.ndarray, np.ndarray]:
    grid = np.logspace(np.log10(20), np.log10(20000), 480)
    stacked = []
    for freq, db in curves:
        stacked.append(np.interp(np.log10(grid), np.log10(freq), db))
    return grid, np.mean(stacked, axis=0)


def _write_curve(path: Path, freq: Iterable[float], db: Iterable[float]) -> None:
    lines = [f"{f:.2f}\t{v:.3f}" for f, v in zip(freq, db)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
