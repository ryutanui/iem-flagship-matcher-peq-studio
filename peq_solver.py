"""Matching engine and 10-band biquad PEQ solver.

Plain-English summary: this module compares your IEM's curve with flagship
IEM curves, then finds ten gentle EQ filters that move your IEM's sound
closer to the chosen flagship. Automatic fitting stops around 7.5-8 kHz
because measurements above that are strongly affected by the measurement
coupler and ear-tip fit, so chasing them can make the result worse.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares

SAMPLE_RATE = 48000.0
AUTO_FIT_MAX_HZ = 8000.0
GRID = np.logspace(np.log10(20.0), np.log10(20000.0), 260)

TUNING_PREFERENCES = (
    "Neutral / Reference",
    "Wide Soundstage",
    "Acoustic & Vocal",
    "Energetic / Bassy",
)


@dataclass
class FilterBand:
    enabled: bool = True
    type: str = "PK"  # LSC, PK or HSC
    freq: float = 1000.0
    gain: float = 0.0
    q: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FilterBand":
        return cls(
            enabled=bool(data.get("enabled", True)),
            type=str(data.get("type", "PK")).upper(),
            freq=float(data.get("freq", 1000.0)),
            gain=float(data.get("gain", 0.0)),
            q=float(data.get("q", 1.0)),
        )


def default_bands() -> list[FilterBand]:
    specs = [
        ("LSC", 100.0, 0.70),
        ("PK", 200.0, 1.00),
        ("PK", 400.0, 1.00),
        ("PK", 800.0, 1.00),
        ("PK", 1600.0, 1.10),
        ("PK", 2500.0, 1.20),
        ("PK", 4000.0, 1.30),
        ("PK", 5500.0, 1.40),
        ("PK", 7000.0, 1.50),
        ("HSC", 10000.0, 0.70),
    ]
    return [FilterBand(True, t, f, 0.0, q) for t, f, q in specs]


def interpolate_curve(freq: Sequence[float], db: Sequence[float],
                      grid: np.ndarray = GRID) -> np.ndarray:
    f = np.asarray(freq, dtype=float)
    y = np.asarray(db, dtype=float)
    ok = np.isfinite(f) & np.isfinite(y) & (f > 0)
    f, y = f[ok], y[ok]
    if len(f) < 2:
        raise ValueError("A frequency-response curve needs at least two points.")
    order = np.argsort(f)
    f, y = f[order], y[order]
    # Average duplicate frequencies so interpolation is well defined.
    uniq, inv = np.unique(f, return_inverse=True)
    if len(uniq) != len(f):
        sums = np.zeros(len(uniq)); counts = np.zeros(len(uniq))
        np.add.at(sums, inv, y); np.add.at(counts, inv, 1)
        f, y = uniq, sums / counts
    return np.interp(np.log10(grid), np.log10(f), y)


def normalize_at_1khz(grid: np.ndarray, db: np.ndarray) -> np.ndarray:
    ref = float(np.interp(np.log10(1000.0), np.log10(grid), db))
    return db - ref


def normalized_on_grid(freq, db, grid: np.ndarray = GRID) -> np.ndarray:
    return normalize_at_1khz(grid, interpolate_curve(freq, db, grid))


def rmse(a: np.ndarray, b: np.ndarray, grid: np.ndarray = GRID,
         lo: float = 20.0, hi: float = 6000.0) -> float:
    mask = (grid >= lo) & (grid <= hi)
    return float(np.sqrt(np.mean((np.asarray(a)[mask] - np.asarray(b)[mask]) ** 2)))


# ------------------------------------------------- perceptual curve scoring
# v1.4.0: similarity is scored the way ears hear it, not plain RMSE.
# * 1/6-octave smoothing first, so narrow measurement noise / coupler
#   ripples do not dominate the score.
# * Perceptual weights: differences where voices live (200 Hz-6 kHz)
#   count most; deep bass (<60 Hz) and upper treble (6-8 kHz) count
#   less; above 8 kHz counts zero (coupler/fit dependent).
# * Best-level alignment: curves may shift by one constant offset
#   (bounded +-3 dB) before comparing, so a pure level difference is
#   not mistaken for a different tonal balance.
_WEIGHT_POINTS = (  # (Hz, weight), interpolated in log-frequency
    (20.0, 0.15), (60.0, 0.35), (120.0, 0.65), (200.0, 1.00),
    (1000.0, 1.15), (4000.0, 1.15), (6000.0, 0.85), (8000.0, 0.0),
    (20000.0, 0.0),
)


def perceptual_weights(grid: np.ndarray = GRID) -> np.ndarray:
    freqs = np.array([p[0] for p in _WEIGHT_POINTS])
    weights = np.array([p[1] for p in _WEIGHT_POINTS])
    return np.interp(np.log2(grid), np.log2(freqs), weights)


def smooth_fractional_octave(db: np.ndarray, grid: np.ndarray = GRID,
                             fraction: float = 1.0 / 6.0) -> np.ndarray:
    """Gaussian smoothing with a 1/6-octave window (log-frequency)."""
    x = np.log2(grid)
    sigma = fraction / 2.0
    # Kernel on the (uniform-in-log) grid spacing.
    step = float(np.median(np.diff(x))) if len(x) > 1 else sigma
    half = max(1, int(math.ceil(3.0 * sigma / step)))
    offsets = np.arange(-half, half + 1) * step
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(db, half, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def perceptual_rmse(a: np.ndarray, b: np.ndarray,
                    grid: np.ndarray = GRID) -> tuple[float, float]:
    """Weighted, smoothed, level-aligned curve difference.

    Returns (weighted RMSE in dB, alignment offset applied to b).
    """
    sa = smooth_fractional_octave(np.asarray(a, dtype=float), grid)
    sb = smooth_fractional_octave(np.asarray(b, dtype=float), grid)
    w = perceptual_weights(grid)
    diff = sa - sb
    offset = float(np.clip(np.sum(w * diff) / np.sum(w), -3.0, 3.0))
    err = float(np.sqrt(np.sum(w * (diff - offset) ** 2) / np.sum(w)))
    return err, offset


def source_confidence(source_kind: str, candidate_kind: str) -> tuple[float, str]:
    """Same-rig discipline: how much to trust a curve comparison.

    Both Crinacle (same 711 rig) = full confidence. Cross-source is
    penalised modestly (different rigs differ, especially in treble).
    Any demo curve involved = provisional, penalised more, and the
    label says so on the card.
    """
    kinds = {source_kind or "", candidate_kind or ""}
    if "demo" in kinds:
        return 0.94, "provisional — demo curve involved"
    if source_kind == "crinacle" and candidate_kind == "crinacle":
        return 1.00, "same rig (Crinacle 711)"
    if source_kind and source_kind == candidate_kind:
        return 0.99, "same source"
    return 0.97, "cross-source — rigs may differ"



# ------------------------------------------- tilt + EQ feasibility (v1.5)
# Scoring formula (merged in v1.5.0), whose weights were
# 40% perceptual RMSE + 15% tilt/slope + 15% EQ feasibility +
# 30% driver/shell. Tilt asks whether the overall bass-to-treble
# balance leans the same way; EQ feasibility asks how well ten real
# PEQ bands can actually reach the target — the point of the app is
# the exported PEQ, so an equally-close curve that PEQ reaches
# cleanly should outrank one it can only chase with extreme gains.
def tilt_slope_db_per_octave(db: np.ndarray,
                             grid: np.ndarray = GRID) -> float:
    """Overall bass-to-treble lean: weighted linear fit of the
    smoothed curve against log2 frequency, 100 Hz-6 kHz, in
    dB per octave. Positive = brighter lean, negative = warmer."""
    sm = smooth_fractional_octave(np.asarray(db, dtype=float), grid)
    mask = (grid >= 100.0) & (grid <= 6000.0)
    x = np.log2(grid[mask])
    w = perceptual_weights(grid)[mask]
    x_mean = np.sum(w * x) / np.sum(w)
    y_mean = np.sum(w * sm[mask]) / np.sum(w)
    denom = np.sum(w * (x - x_mean) ** 2)
    if denom <= 0:
        return 0.0
    return float(np.sum(w * (x - x_mean) * (sm[mask] - y_mean)) / denom)


def tilt_score(source_db: np.ndarray, target_db: np.ndarray,
               grid: np.ndarray = GRID) -> tuple[float, float]:
    """0-100 from slope difference; returns (score, delta dB/oct).

    Scale: 0.1 dB/octave lean difference scores ~85, 0.3 scores
    ~61, 0.55 scores ~40. (The exact tilt definition is
    unknown; this is the documented slope-fit version.)"""
    delta = tilt_slope_db_per_octave(target_db, grid) \
        - tilt_slope_db_per_octave(source_db, grid)
    return 100.0 * math.exp(-abs(delta) / 0.6), float(delta)


_EQ_BASIS_CACHE: dict = {}
_EQ_PAIR_CACHE: dict = {}


def _eq_basis(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-band response basis for the fast feasibility estimate.

    Each column is the dB response of one default band at +1 dB
    gain. Biquad response is not perfectly linear in gain, but at
    the gains PEQ matching uses this linearisation tracks the full
    solver closely (checked in tests) and turns ranking 79 pool
    candidates into one small linear solve each instead of 79
    nonlinear optimisations. The selected match still gets the
    full solver for the exported PEQ."""
    key = (len(grid), float(grid[0]), float(grid[-1]))
    if key not in _EQ_BASIS_CACHE:
        mask = (grid >= 20.0) & (grid <= 7500.0)
        bands = default_bands()[:9]  # air shelf is preference, not fit
        basis = np.column_stack([
            band_response_db(replace(b, gain=1.0), grid[mask])
            for b in bands])
        _EQ_BASIS_CACHE[key] = (basis, mask)
    return _EQ_BASIS_CACHE[key]


def eq_feasibility(source_db: np.ndarray, target_db: np.ndarray,
                   grid: np.ndarray = GRID,
                   cache_key: str = "") -> tuple[float, float]:
    """0-100: how cleanly 10-band PEQ can reach the target.

    Fast gain-only linearised solve (see _eq_basis), then:
    score = 100 * exp(-residual_weighted_RMSE / 1.0 dB), minus
    penalties for extreme band gains (>6 dB), overall gain effort
    (RMS band gain above 0.8 dB — many large moves sound less
    clean than a few gentle ones) and a deep preamp (>6 dB) —
    all make the exported file worse in practice
    (distortion/headroom) even if the curve math looks close.
    Residual 0.25 dB scores ~78, 0.46 dB scores ~63, matching the
    the same scale. Returns (score, residual dB). Results are
    cached per curve pair."""
    if cache_key and cache_key in _EQ_PAIR_CACHE:
        return _EQ_PAIR_CACHE[cache_key]
    basis, mask = _eq_basis(grid)
    src = smooth_fractional_octave(np.asarray(source_db, float), grid)
    tgt = smooth_fractional_octave(np.asarray(target_db, float), grid)
    w = perceptual_weights(grid)[mask]
    diff = tgt[mask] - src[mask]
    offset = float(np.clip(np.sum(w * diff) / np.sum(w), -3.0, 3.0))
    desired = diff - offset
    sqrt_w = np.sqrt(w)
    bw = basis * sqrt_w[:, None]
    # Ridge-regularised gains (lambda mirrors the full solver's
    # gentle gain penalty), clipped to the solver's +-12 dB bounds.
    gram = bw.T @ bw + 0.02 * np.eye(basis.shape[1])
    gains = np.linalg.solve(gram, bw.T @ (desired * sqrt_w))
    gains = np.clip(gains, -12.0, 12.0)
    residual = desired - basis @ gains
    resid_rmse = float(np.sqrt(np.sum(w * residual ** 2) / np.sum(w)))
    score = 100.0 * math.exp(-resid_rmse / 1.0)
    extreme = float(np.max(np.abs(gains))) if len(gains) else 0.0
    score -= 2.0 * max(0.0, extreme - 6.0)
    rms_gain = float(np.sqrt(np.mean(gains ** 2))) if len(gains) else 0.0
    score -= 4.0 * max(0.0, rms_gain - 0.8)
    peak = float(np.max(basis @ gains)) if len(gains) else 0.0
    score -= 1.0 * max(0.0, peak - 6.0)  # deep preamp penalty
    result = (float(min(100.0, max(0.0, score))), resid_rmse)
    if cache_key:
        if len(_EQ_PAIR_CACHE) > 2000:
            _EQ_PAIR_CACHE.clear()
        _EQ_PAIR_CACHE[cache_key] = result
    return result


def _pair_cache_key(source, cand, source_db, cand_db) -> str:
    h = hashlib.sha1()
    h.update(np.round(source_db, 2).tobytes())
    h.update(np.round(cand_db, 2).tobytes())
    return f"{source.name}|{cand.name}|{h.hexdigest()[:12]}"


def _biquad_coeffs(band_type: str, freq: float, gain_db: float, q: float):
    """RBJ Audio EQ Cookbook coefficients (b0,b1,b2,a0,a1,a2)."""
    freq = min(max(float(freq), 10.0), SAMPLE_RATE * 0.49)
    q = min(max(float(q), 0.2), 12.0)
    A = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * freq / SAMPLE_RATE
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * q)
    if band_type == "PK":
        b0 = 1 + alpha * A; b1 = -2 * cos_w; b2 = 1 - alpha * A
        a0 = 1 + alpha / A; a1 = -2 * cos_w; a2 = 1 - alpha / A
    elif band_type == "LSC":
        s = 2 * math.sqrt(A) * alpha
        b0 = A * ((A + 1) - (A - 1) * cos_w + s)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w)
        b2 = A * ((A + 1) - (A - 1) * cos_w - s)
        a0 = (A + 1) + (A - 1) * cos_w + s
        a1 = -2 * ((A - 1) + (A + 1) * cos_w)
        a2 = (A + 1) + (A - 1) * cos_w - s
    elif band_type == "HSC":
        s = 2 * math.sqrt(A) * alpha
        b0 = A * ((A + 1) + (A - 1) * cos_w + s)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
        b2 = A * ((A + 1) + (A - 1) * cos_w - s)
        a0 = (A + 1) - (A - 1) * cos_w + s
        a1 = 2 * ((A - 1) - (A + 1) * cos_w)
        a2 = (A + 1) - (A - 1) * cos_w - s
    else:
        raise ValueError(f"Unknown filter type: {band_type}")
    return b0, b1, b2, a0, a1, a2


def band_response_db(band: FilterBand, grid: np.ndarray = GRID) -> np.ndarray:
    if not band.enabled or abs(band.gain) < 1e-9:
        return np.zeros_like(grid, dtype=float)
    b0, b1, b2, a0, a1, a2 = _biquad_coeffs(band.type, band.freq, band.gain, band.q)
    z_inv = np.exp(-1j * 2 * np.pi * grid / SAMPLE_RATE)
    h = (b0 + b1 * z_inv + b2 * z_inv ** 2) / (a0 + a1 * z_inv + a2 * z_inv ** 2)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def combined_response_db(bands: Iterable[FilterBand],
                         grid: np.ndarray = GRID) -> np.ndarray:
    total = np.zeros_like(grid, dtype=float)
    for band in bands:
        total = total + band_response_db(band, grid)
    return total


def auto_preamp_db(bands: Iterable[FilterBand], grid: np.ndarray = GRID) -> float:
    """Negative preamp so the loudest boosted point stays below clipping.

    Formula: -(highest positive combined gain) - 0.5 dB safety headroom.
    If no band boosts, only the 0.5 dB safety margin is applied... in that
    case we return 0.0 dB instead, because turning everything down for no
    reason only makes the music quieter. When there is any boost, the full
    formula above is used.
    """
    peak = float(np.max(combined_response_db(list(bands), grid)))
    if peak <= 0.0:
        return 0.0
    # Round down to 0.1 dB so the exported one-decimal value can never
    # round up and eat into the safety headroom.
    return math.floor((-peak - 0.5) * 10.0) / 10.0


def _bump(grid, center, width_octaves, amount):
    return amount * np.exp(-0.5 * (np.log2(grid / center) / width_octaves) ** 2)


def age_adjustment_db(grid: np.ndarray, age: float) -> np.ndarray:
    """Gentle preference shaping inspired by ISO 7029 age trends.

    This is NOT a medical hearing correction. ISO 7029 describes average
    hearing-threshold changes with age; fully inverting it would sound harsh.
    We apply only a small fraction: a little presence, a little air, and
    slightly calmer sibilance for older listeners.
    """
    strength = min(max((float(age) - 35.0) / 45.0, 0.0), 1.0)
    if strength <= 0:
        return np.zeros_like(grid, dtype=float)
    adj = (
        _bump(grid, 2000.0, 0.55, 0.7 * strength)      # stage / clarity
        + _bump(grid, 4100.0, 0.45, 1.1 * strength)    # presence
        + _bump(grid, 7500.0, 0.30, -0.8 * strength)   # sibilance control
    )
    air = 1.4 * strength / (1.0 + np.exp(-np.log2(grid / 10000.0) * 3.0))
    return adj + air


def tuning_adjustment_db(grid: np.ndarray, preference: str) -> np.ndarray:
    if preference == "Wide Soundstage":
        return (_bump(grid, 2000.0, 0.6, 0.8) + _bump(grid, 9000.0, 0.7, 1.0)
                + _bump(grid, 300.0, 0.8, -0.5))
    if preference == "Acoustic & Vocal":
        return (_bump(grid, 500.0, 0.8, 0.6) + _bump(grid, 2800.0, 0.55, 1.2)
                + _bump(grid, 6500.0, 0.4, -0.6))
    if preference == "Energetic / Bassy":
        return (_bump(grid, 70.0, 0.9, 2.2) + _bump(grid, 250.0, 0.7, 0.6)
                + _bump(grid, 6000.0, 0.6, 0.8))
    return np.zeros_like(grid, dtype=float)  # Neutral / Reference


def solve_peq(source_db: np.ndarray, target_db: np.ndarray,
              grid: np.ndarray = GRID, age: float = 50.0,
              age_enabled: bool = True,
              preference: str = "Neutral / Reference",
              warm_start: Sequence[FilterBand] | None = None) -> list[FilterBand]:
    """Find 10 filters moving source toward target (+ gentle shaping)."""
    desired = target_db - source_db
    shaping = tuning_adjustment_db(grid, preference)
    if age_enabled:
        shaping = shaping + age_adjustment_db(grid, age)
    desired = desired + shaping

    # Weight: full up to 7.5 kHz, fading to zero at 8 kHz for target chasing.
    # Shaping above 8 kHz (air) is handled by the fixed high shelf seed below.
    weights = np.ones_like(grid)
    fade = (grid > 7500.0) & (grid < AUTO_FIT_MAX_HZ)
    weights[fade] = 1.0 - (grid[fade] - 7500.0) / 500.0
    weights[grid >= AUTO_FIT_MAX_HZ] = 0.0
    weights[grid < 30.0] = 0.6
    sqrt_w = np.sqrt(weights)

    bands = [replace(b) for b in (warm_start or default_bands())]
    if len(bands) != 10:
        bands = default_bands()
    # Seed gains from the desired correction at each band centre.
    for band in bands:
        if band.type == "HSC":
            band.gain = float(np.clip(
                np.interp(np.log10(12000.0), np.log10(grid), shaping), -4, 4))
        else:
            seed = float(np.interp(np.log10(band.freq), np.log10(grid), desired))
            if warm_start is None:
                band.gain = float(np.clip(seed, -10, 10))
        band.enabled = True

    fit_idx = weights > 0
    fit_grid = grid[fit_idx]
    fit_desired = desired[fit_idx]
    fit_sqrt_w = sqrt_w[fit_idx]
    # The high shelf contributes a little below 8 kHz too; keep it in the
    # model but do not optimise it against the target (air is preference).
    fixed = band_response_db(bands[9], fit_grid)
    active = bands[:9]

    def residuals_from_gains(gains):
        trial = [replace(b, gain=float(g)) for b, g in zip(active, gains)]
        resp = combined_response_db(trial, fit_grid) + fixed
        return np.concatenate([(resp - fit_desired) * fit_sqrt_w,
                               np.asarray(gains) * 0.04])

    x0 = np.array([b.gain for b in active], dtype=float)
    sol = least_squares(residuals_from_gains, x0,
                        bounds=(-12.0, 12.0), max_nfev=160, xtol=1e-4)
    for band, gain in zip(active, sol.x):
        band.gain = float(gain)

    # Second stage: nudge peaking frequencies and Q, gains held, bounded.
    pk = [b for b in active if b.type == "PK"]
    base_freq = np.array([b.freq for b in pk], dtype=float)

    def residuals_freq_q(params):
        trial = [replace(b) for b in active]
        trial_pk = [b for b in trial if b.type == "PK"]
        for b, lf, lq in zip(trial_pk, params[:len(pk)], params[len(pk):]):
            b.freq = float(10 ** lf); b.q = float(10 ** lq)
        resp = combined_response_db(trial, fit_grid) + fixed
        reg = np.concatenate([(params[:len(pk)] - np.log10(base_freq)) * 1.5,
                              (params[len(pk):] - np.log10(1.2)) * 0.35])
        return np.concatenate([(resp - fit_desired) * fit_sqrt_w, reg])

    p0 = np.concatenate([np.log10(base_freq),
                         np.log10([b.q for b in pk])])
    lo = np.concatenate([np.log10(base_freq / 1.8), np.full(len(pk), np.log10(0.4))])
    hi = np.concatenate([np.log10(np.minimum(base_freq * 1.8, 7800.0)),
                         np.full(len(pk), np.log10(6.0))])
    sol2 = least_squares(residuals_freq_q, p0, bounds=(lo, hi),
                         max_nfev=90, xtol=1e-4)
    for b, lf, lq in zip(pk, sol2.x[:len(pk)], sol2.x[len(pk):]):
        b.freq = float(10 ** lf); b.q = float(10 ** lq)

    # Final gain polish after frequency/Q moved.
    x0 = np.array([b.gain for b in active], dtype=float)
    sol3 = least_squares(residuals_from_gains, x0,
                         bounds=(-12.0, 12.0), max_nfev=120, xtol=1e-5)
    for band, gain in zip(active, sol3.x):
        band.gain = float(round(gain, 2))
        band.freq = float(round(band.freq, 1))
        band.q = float(round(band.q, 2))
    bands[9].gain = float(round(bands[9].gain, 2))
    return bands


# ---------------------------------------------------------------- matching
def driver_family(driver: str) -> str:
    d = driver.lower().replace(" ", "")
    if "tribrid" in d or "quadbrid" in d or "est" in d:
        return "tribrid"
    has_dd = "dd" in d or "dynamic" in d
    has_ba = "ba" in d or "balanced" in d
    if has_dd and has_ba:
        return "hybrid"
    if "planar" in d or "+1pr" in d or d.endswith("pr"):
        # 1DD+passive radiator (e.g. EA1000) behaves like a single DD;
        # a pure planar is its own family.
        return "single-dd" if has_dd else "planar"
    if "dual" in d or "2dd" in d:
        return "dual-dd"
    if "1dd" in d or "single" in d or has_dd:
        return "single-dd"
    if has_ba:
        return "ba"
    return d.strip()


def parse_driver_config(driver: str) -> dict | None:
    """Exact driver layout as {type: count}, or None if unknown.

    "1DD+1PR" -> {"DD": 1, "PR": 1}; "Dual DD" -> {"DD": 2};
    words like Hybrid/Tribrid describe the mix, not extra drivers.
    Unknown/unparseable layouts return None — never guessed.
    """
    d = driver.strip().lower()
    if d in ("", "—", "unknown"):
        return None
    d = d.replace("dual dd", "2dd").replace("dual dynamic", "2dd")
    d = d.replace("single dd", "1dd").replace("single dynamic", "1dd")
    if "planar" in d and "dd" not in d and "ba" not in d:
        return {"PLANAR": 1}
    import re as _re
    pairs = _re.findall(r"(\d+)\s*(dd|ba|est|bc|pr)\b", d)
    if not pairs:
        return None
    cfg: dict = {}
    for count, kind in pairs:
        cfg[kind.upper()] = cfg.get(kind.upper(), 0) + int(count)
    return cfg


def build_tier(source_driver: str, target_driver: str) -> tuple[int, str]:
    """Same-build-first tier (v1.6.0): 0 same, 1 near, 2 unknown, 3 different.

    Same = exact driver configuration (1DD is NOT 1DD+1PR).
    Near = same driver types with different counts (1DD+2BA vs
    1DD+3BA, 2DD vs 1DD), or differing only by a passive radiator.
    Unknown = either layout not in the database (neutral, labelled).
    Different = anything else: PEQ there is a tonal preview only.
    Cable material (e.g. silver-plated OFC) never defines build —
    it is not part of the acoustic tuning PEQ copies. Diaphragm /
    driver-lineage detail (e.g. EW200's SCP silicon-crystal
    diaphragm from the EA500 lineage) is not used yet: verified
    diaphragm data does not exist across the flagship pool, and
    using it for one brand only would bias ranking. If verified
    pool-wide diaphragm metadata arrives, it belongs as a tie-break
    inside the same-build tier, not as a new tier.
    """
    src = parse_driver_config(source_driver)
    tgt = parse_driver_config(target_driver)
    if src is None or tgt is None:
        return 2, "Build unknown"
    if src == tgt:
        return 0, "Same build"
    if set(src) == set(tgt):
        return 1, "Near build"
    only_pr = (set(src) ^ set(tgt)) == {"PR"} and all(
        src.get(k, 0) == tgt.get(k, 0)
        for k in (set(src) | set(tgt)) - {"PR"})
    if only_pr:
        return 1, "Near build"
    return 3, "Different build — tonal preview"


def architecture_score(source_driver: str, source_shell: str,
                       target_driver: str, target_shell: str) -> float:
    """0-100: similar driver layout and shell material score higher.

    An unknown driver or shell contributes a neutral 50 for that
    component only — unknown data must neither invent a match nor
    punish one.
    """
    unknown = ("", "—", "unknown")
    if source_driver.strip().lower() in unknown or \
            target_driver.strip().lower() in unknown:
        driver_score = 50.0
    else:
        tier, _label = build_tier(source_driver, target_driver)
        sf, tf = driver_family(source_driver), driver_family(target_driver)
        if tier == 0:
            driver_score = 100.0
        elif tier == 1:
            driver_score = 80.0
        elif {sf, tf} <= {"single-dd", "dual-dd"}:
            driver_score = 80.0
        elif {sf, tf} <= {"single-dd", "dual-dd", "hybrid", "tribrid", "ba"}:
            driver_score = 55.0
        elif "planar" in (sf, tf):
            driver_score = 30.0
        else:
            driver_score = 45.0
    ss, ts = source_shell.strip().lower(), target_shell.strip().lower()
    if ss in unknown or ts in unknown:
        shell_score = 50.0
    else:
        metal_like = ("metal", "alloy", "titanium", "brass", "zirconium",
                      "aluminium", "aluminum", "steel")
        if ss == ts:
            shell_score = 100.0
        elif any(m in ss for m in metal_like) and \
                any(m in ts for m in metal_like):
            # Same shell family: generic "Metal" vs a specific metal
            # (stainless steel, titanium...) is not a real difference.
            shell_score = 100.0
        elif ("resin" in ss and "wood" in ts) or \
                ("wood" in ss and "resin" in ts):
            shell_score = 60.0
        else:
            shell_score = 40.0
    return 0.7 * driver_score + 0.3 * shell_score


@dataclass
class MatchResult:
    record: object
    score: float
    curve_score: float
    architecture: float
    rmse_db: float
    reason: str
    higher_tier: bool = True  # False only for the already-top-tier fallback
    confidence: float = 1.0        # same-rig source factor applied
    confidence_label: str = ""     # plain-English source confidence
    alignment_db: float = 0.0      # best-level offset used in scoring
    tilt_score: float = 0.0        # bass-to-treble lean similarity
    tilt_delta: float = 0.0        # slope difference, dB/octave
    eq_score: float = 0.0          # how cleanly PEQ reaches target
    eq_residual_db: float = 0.0    # weighted RMSE left after fast solve
    max_delta_db: float = 0.0      # largest smoothed gap, 20 Hz-6 kHz
    build_tier: int = 2            # 0 same, 1 near, 2 unknown, 3 different
    build_label: str = "Build unknown"


def _band_mean(grid, db, lo, hi):
    mask = (grid >= lo) & (grid <= hi)
    return float(np.mean(db[mask]))


def plain_reason(source_db, target_db, grid, source, target) -> str:
    bass = _band_mean(grid, target_db, 20, 200) - _band_mean(grid, source_db, 20, 200)
    vocal = _band_mean(grid, target_db, 1000, 4000) - _band_mean(grid, source_db, 1000, 4000)
    treble = _band_mean(grid, target_db, 4000, 8000) - _band_mean(grid, source_db, 4000, 8000)
    parts = []
    if abs(bass) < 1.0:
        parts.append("bass weight is already close")
    elif bass > 0:
        parts.append(f"target has about {bass:.1f} dB more bass warmth")
    else:
        parts.append(f"target is about {abs(bass):.1f} dB leaner in the bass")
    if abs(vocal) < 1.0:
        parts.append("vocals sit in a similar place")
    elif vocal > 0:
        parts.append("vocals step a little more forward")
    else:
        parts.append("vocals sit a little further back")
    if abs(treble) < 1.0:
        parts.append("treble brightness is similar")
    elif treble > 0:
        parts.append("treble is a touch brighter")
    else:
        parts.append("treble is a touch smoother")
    if source.driver in ("", "—", "Unknown"):
        parts.append("your IEM's driver layout is not in the database, "
                     "so this match is based mainly on the curve")
    elif build_tier(source.driver, target.driver)[0] == 0:
        parts.append(f"same build ({target.driver}) as yours, so PEQ can move it near this tone")
    elif build_tier(source.driver, target.driver)[0] == 1:
        parts.append(f"near build ({target.driver}), so PEQ should get close in tone")
    else:
        parts.append(f"different build ({target.driver}) — tonal preview only, may sound smoother or muted")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:] + "."


def rank_flagships(source, candidates, grid: np.ndarray = GRID,
                   min_price: float = 200.0, top_n: int = 5) -> list[MatchResult]:
    """Nearest-similarity HIGHER-TIER matches for the entered IEM.

    Pool: known price >= $200, known driver, downloaded curve, never
    the entered IEM itself (shell may be unknown; that component is
    scored neutral). When the entered price is known, only MORE
    EXPENSIVE models count as higher tier. When it is unknown, the
    >= $200 pool is used. If the entered IEM is already at/above
    every pool price, the nearest flagships are returned with
    higher_tier=False so the UI can label them honestly instead of
    pretending they are a step up.

    Ordering is same-build-first (v1.6.0): exact driver
    configuration first, then near build, then unknown, then
    different build (tonal preview only); within a tier the score
    below decides. A same/near-build candidate whose curve is far
    away (curve score < 35, wRMSE > ~3.1 dB) loses its tier
    priority — same build cannot rescue an unrelated tuning.
    Score = (40% perceptual curve similarity + 15% tilt/slope +
    15% EQ feasibility + 30% driver/shell) x source-confidence
    factor (v1.5.0 formula). Curve
    similarity uses 1/6-octave smoothing, perceptual weights
    (differences where voices live count more; above 8 kHz counts
    zero) and best-level alignment bounded to +-3 dB. Tilt
    compares the overall bass-to-treble lean; EQ feasibility
    estimates how cleanly ten PEQ bands can reach the target
    (fast linearised solve, cached per pair; the selected match
    still gets the full solver). Confidence: same rig x1.00,
    cross-source x0.97, demo-involved x0.94 provisional.
    """
    source_db = normalized_on_grid(source.freq, source.db, grid)
    pool = []
    for cand in candidates:
        if (cand.name == source.name or not cand.price
                or cand.price < min_price
                or len(getattr(cand, "db", [])) < 2
                or cand.driver in ("", "—", "Unknown")):
            continue
        pool.append(cand)
    higher = [c for c in pool
              if not source.price or c.price > source.price]
    chosen, is_higher = (higher, True) if higher else (pool, False)
    # Demo curves never compete against measured ones when enough
    # measured candidates exist — a demo candidate could otherwise
    # outrank a real measurement on invented shape alone.
    measured = [c for c in chosen
                if getattr(c, "source_kind", "") != "demo"]
    if len(measured) >= top_n:
        chosen = measured
    results: list[MatchResult] = []
    for cand in chosen:
        cand_db = normalized_on_grid(cand.freq, cand.db, grid)
        err, offset = perceptual_rmse(source_db, cand_db, grid)
        curve_score = 100.0 * math.exp(-err / 3.0)
        tilt, tilt_delta = tilt_score(source_db, cand_db, grid)
        eq, eq_resid = eq_feasibility(
            source_db, cand_db, grid,
            cache_key=_pair_cache_key(source, cand, source_db, cand_db))
        arch = architecture_score(source.driver, source.shell,
                                  cand.driver, cand.shell)
        confidence, conf_label = source_confidence(
            getattr(source, "source_kind", ""),
            getattr(cand, "source_kind", ""))
        score = (0.40 * curve_score + 0.15 * tilt + 0.15 * eq
                 + 0.30 * arch) * confidence
        sm_src = smooth_fractional_octave(source_db, grid)
        sm_cand = smooth_fractional_octave(cand_db, grid)
        band = (grid >= 20.0) & (grid <= 6000.0)
        max_delta = float(np.max(np.abs(
            (sm_src - sm_cand - offset)[band])))
        tier, tier_label = build_tier(source.driver, cand.driver)
        results.append(MatchResult(
            record=cand, score=score, curve_score=curve_score,
            architecture=arch, rmse_db=err,
            reason=plain_reason(source_db, cand_db, grid, source, cand),
            higher_tier=is_higher, confidence=confidence,
            confidence_label=conf_label, alignment_db=offset,
            tilt_score=tilt, tilt_delta=tilt_delta, eq_score=eq,
            eq_residual_db=eq_resid, max_delta_db=max_delta,
            build_tier=tier, build_label=tier_label))
    def order_key(r):
        tier = r.build_tier
        if tier < 2 and r.curve_score < 35.0:
            tier = 3  # unrelated tuning: no same-build priority
        return (tier, -r.score, r.record.name)
    results.sort(key=order_key)
    return results[:top_n]


# ------------------------------------------------------------------ compare
# Bands used for the plain-English 2-IEM comparison. Treble stops at 8 kHz
# because measurements above that depend heavily on coupler and ear-tip fit.
COMPARE_BANDS = (
    ("bass", 20.0, 200.0),
    ("mids", 200.0, 2000.0),
    ("treble", 2000.0, 8000.0),
)


def compare_difference(source_db: np.ndarray, compare_db: np.ndarray,
                       grid: np.ndarray = GRID) -> dict[str, float]:
    """Average dB difference (compare minus source) per broad band.

    Both curves should already be normalized the same way (the app uses
    1 kHz = 0 dB), so the numbers describe tonal balance, not loudness.
    Positive means the compare IEM has more of that region.
    """
    return {
        name: _band_mean(grid, compare_db, lo, hi)
        - _band_mean(grid, source_db, lo, hi)
        for name, lo, hi in COMPARE_BANDS
    }


def _diff_phrase(name: str, diff: float) -> str:
    if abs(diff) < 0.7:
        return f"similar {name} ({diff:+.1f} dB)"
    direction = "more" if diff > 0 else "less"
    return f"about {diff:+.1f} dB {direction} {name}"


def plain_compare_summary(source_name: str, compare_name: str,
                          diffs: dict[str, float]) -> str:
    """Plain-English summary of compare-vs-source tonal differences."""
    if source_name == compare_name:
        return (f"{compare_name} is the same IEM as your {source_name}, "
                "so the curves overlap exactly. Pick a different IEM to "
                "compare.")
    bass, mids, treble = diffs["bass"], diffs["mids"], diffs["treble"]
    sentence = (
        f"{compare_name} vs your {source_name}: "
        f"{_diff_phrase('bass', bass)}, {_diff_phrase('mids', mids)}, "
        f"{_diff_phrase('treble', treble)}.")
    traits = []
    if bass >= 0.7:
        traits.append("warmer and fuller down low")
    elif bass <= -0.7:
        traits.append("leaner and tighter down low")
    if mids >= 0.7:
        traits.append("vocals a step more forward")
    elif mids <= -0.7:
        traits.append("vocals a step further back")
    if treble >= 0.7:
        traits.append("brighter up top")
    elif treble <= -0.7:
        traits.append("smoother and less bright up top")
    if traits:
        sentence += " In plain terms: " + ", ".join(traits) + "."
    else:
        sentence += (" In plain terms: a very similar overall balance — "
                     "differences would be subtle.")
    sentence += (" Averages over bass 20–200 Hz, mids 200 Hz–2 kHz, "
                 "treble 2–8 kHz, both curves matched at 1 kHz.")
    return sentence


def explain_result(source_name: str, target_name: str, before_rmse: float,
                   after_rmse: float, preamp: float) -> str:
    if before_rmse > 0:
        closer = max(0.0, (1.0 - after_rmse / before_rmse) * 100.0)
    else:
        closer = 0.0
    return (
        f"What this means: the PEQ moves your {source_name} about "
        f"{closer:.0f}% closer to the {target_name} balance between 20 Hz "
        f"and 6 kHz (average difference {before_rmse:.2f} dB before, "
        f"{after_rmse:.2f} dB after). EQ can copy the tonal balance; it "
        f"cannot copy detail, extension, soundstage size, or fit, and "
        f"may sound smoother or more muted, not premium. The "
        f"{preamp:.1f} dB preamp simply turns the overall level down first "
        f"so the boosts never clip — set your volume by ear."
    )
