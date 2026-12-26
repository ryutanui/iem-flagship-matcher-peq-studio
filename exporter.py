"""Universal EqualizerAPO-format PEQ export and preset profiles.

The exported .txt works with devices and apps that import
EqualizerAPO-format PEQ — for example many DAPs (HiByOS, FiiO, Shanling
and similar), Bluetooth DAC/amps such as the Qudelix-5K, and EQ apps such
as Poweramp EQ, Wavelet, EqualizerAPO/Peace and Roon. That is a statement
about the file format, not a claim that every named device was tested.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from peq_solver import FilterBand, auto_preamp_db

BAND_PROFILES = {
    "Universal 10-band": 10,
    "8-band": 8,
    "5-band": 5,
}

COMPATIBILITY_NOTE = (
    "Universal EqualizerAPO-format PEQ (.txt). Compatible with devices and "
    "apps that import EqualizerAPO-format PEQ — for example many DAPs "
    "(HiByOS, FiiO, Shanling, etc.), Bluetooth DAC/amps (Qudelix-5K, etc.) "
    "and EQ apps (Poweramp EQ, Wavelet, EqualizerAPO/Peace, Roon). "
    "Individual devices were not all tested; check your device's PEQ "
    "import feature and band count."
)


def select_bands(bands: Sequence[FilterBand], max_bands: int = 10) -> list[FilterBand]:
    """Keep the N most impactful enabled filters, in frequency order.

    Impact is judged by |gain| weighted a little by Q (a narrow, strong
    filter changes the sound more than a wide, gentle one of equal gain).
    The internal editor always keeps 10 bands; only the export shrinks.
    """
    enabled = [b for b in bands if b.enabled and abs(b.gain) >= 0.05]
    if len(enabled) <= max_bands:
        return sorted(enabled, key=lambda b: b.freq)
    ranked = sorted(enabled,
                    key=lambda b: abs(b.gain) * (0.75 + 0.25 * min(b.q, 4.0) / 4.0),
                    reverse=True)
    kept = ranked[:max_bands]
    return sorted(kept, key=lambda b: b.freq)


def format_equalizerapo(bands: Sequence[FilterBand], max_bands: int = 10,
                        preamp: float | None = None) -> str:
    """Exact EqualizerAPO text: Preamp line, then Filter lines.

    The preamp is recomputed from the exported subset so a reduced
    8/5-band export still cannot clip.
    """
    chosen = select_bands(bands, max_bands)
    if preamp is None or max_bands < 10:
        preamp = auto_preamp_db(chosen)
    lines = [f"Preamp: {preamp:.1f} dB"]
    for i, band in enumerate(chosen, start=1):
        lines.append(
            f"Filter {i}: ON {band.type} Fc {band.freq:.0f} Hz "
            f"Gain {band.gain:.1f} dB Q {band.q:.2f}"
        )
    return "\n".join(lines) + "\n"


_FILTER_RE = re.compile(
    r"Filter\s+\d+:\s+(ON|OFF)\s+(LSC|PK|HSC)\s+Fc\s+([\d.]+)\s*Hz\s+"
    r"Gain\s+([+-]?[\d.]+)\s*dB\s+Q\s+([\d.]+)", re.IGNORECASE)
_PREAMP_RE = re.compile(r"Preamp:\s*([+-]?[\d.]+)\s*dB", re.IGNORECASE)


def parse_equalizerapo(text: str) -> tuple[float, list[FilterBand]]:
    preamp_match = _PREAMP_RE.search(text)
    preamp = float(preamp_match.group(1)) if preamp_match else 0.0
    bands = [
        FilterBand(enabled=m.group(1).upper() == "ON",
                   type=m.group(2).upper(), freq=float(m.group(3)),
                   gain=float(m.group(4)), q=float(m.group(5)))
        for m in _FILTER_RE.finditer(text)
    ]
    return preamp, bands


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return cleaned or "IEM"


def suggest_filename(source_model: str, target_model: str, age: int,
                     age_enabled: bool = True, max_bands: int = 10) -> str:
    """No-space filename, easy to import across devices and firmware."""
    age_part = f"{int(age)}plus" if age_enabled else "noage"
    band_part = "" if max_bands == 10 else f"_{max_bands}band"
    return (f"{_slug(source_model)}_Target_{_slug(target_model)}"
            f"_{age_part}{band_part}.txt")


def write_export(path: str | Path, bands: Sequence[FilterBand],
                 max_bands: int = 10) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_equalizerapo(bands, max_bands), encoding="utf-8")
    return path


# ------------------------------------------------------------- preset files
def save_preset(path: str | Path, profile: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return path


def load_preset(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "bands" not in data:
        raise ValueError("That file is not an IEM PEQ Studio preset profile.")
    # Validate band entries early so a corrupt preset fails with a clear
    # message instead of breaking the editor.
    data["bands"] = [FilterBand.from_dict(b).to_dict() for b in data["bands"]]
    return data
