# IEM Flagship Matcher & PEQ Studio

**Hear how your IEM would be tuned if it followed a higher-tier IEM's
tonal balance — explore before buying.** Type in one IEM — owned or
not, partial name works — and the app automatically finds the
nearest higher-tier (more expensive) IEM **with the same build first**, draws both
frequency-response curves on the graph as proof of the similarity, and
calculates a 10-band parametric EQ (PEQ) that moves your IEM toward
that IEM's tonal balance. Export is a universal EqualizerAPO-format
`.txt` file for any device or app that imports PEQ (DAPs, Bluetooth
DAC/amps, EQ apps). Clicking another Top-5 match card re-targets the
graph and the PEQ. If your IEM is already at the top of the price
pool, the nearest flagships are shown and plainly labelled as not a
step up.

**What this is not:** PEQ copies tonal balance only. It cannot copy
the other IEM's driver detail, soundstage, treble extension, or low
distortion — the qualities that usually make an expensive IEM feel
premium. In the builder's own listening test on a real device, the
full-strength result sounded smoother, even more muted or held back,
not premium. Treat this app as a way to preview a flagship's tuning
balance on the IEM you already own, and to explore before buying —
not as an upgrade. If the result feels muted, soften the PEQ in the
editor (lower the filter gains) and set your volume by ear; listening
level is your personal choice.

**Same build first (v1.6.0):** if your cheaper IEM has the same driver
layout as a more expensive one, the difference is mostly tuning — and
tuning is what PEQ can copy, so it can get near that tone. Matches are
ordered: exact same driver configuration first ("Same build"), then
near build (same driver types, different counts, or differing only by
a passive radiator), then build unknown, then different build
("Different build — tonal preview": balance only, may sound smoother
or muted, not premium). Within each group the similarity score
decides. A same/near-build IEM whose curve is far away (curve score
under 35) loses its priority. Unknown driver layouts are labelled,
never guessed.
Cable material (such as silver-plated OFC) does not define build match. Diaphragm/driver-lineage detail is not used yet because verified data does not exist across the whole pool; it would belong as a same-build tie-break once it does. 
![IEM Flagship Matcher & PEQ Studio](docs/Screenshot%202026-12-26%20at%2009.26.21.png)
![IEM Flagship Matcher & PEQ Studio](docs/Screenshot%202026-12-26%20at%2009.26.39.png)
![IEM Flagship Matcher & PEQ Studio](docs/Screenshot%202026-12-26%20at%2009.26.51.png)


A macOS desktop app (Apple Silicon friendly), written in Python with
PySide6. Measurements are by Crinacle (IEC60318-4 / 711 rig), downloaded
to your machine on first sync — no measurement files are bundled.
Example: the Simgot EW200 (1DD) now matches same-build 1DD flagships
first (Tanchjim Oxygen leads on the validation cache); the Simgot
EA1000 is 1DD+passive-radiator, so it is labelled near build, not same.

Author: Ronny Ryutanui. Current version: v1.6.0.

## Run it on your Mac

No Python or Xcode to install first.

1. Download the zip from the
   [latest release](https://github.com/ryutanui/iem-flagship-matcher-peq-studio/releases/tag/v1.5.1)
   and unzip it.
2. Double-click **`Run IEM PEQ Studio.command`** in the unzipped folder.
   If macOS Gatekeeper blocks it the first time, right-click the file →
   **Open**.
3. The first run fetches its own Python (3.12, via `uv`) and installs the
   dependencies into a local `.venv` folder; later runs reuse it and start
   straight away. If you already have Python 3.11+ installed, the launcher
   uses that instead.

This is a source release with a double-click launcher, not a packaged
`.app` bundle yet.

Prefer the terminal? Clone the repo and run the same launcher:

```bash
git clone https://github.com/ryutanui/iem-flagship-matcher-peq-studio.git
cd iem-flagship-matcher-peq-studio
./run_mac.sh
```

## What it does

1. **Put in your IEM** — type any name (partial works, owned or
   not). No brand/driver questions: the app knows the IEM from the
   database and shows its brand/model and known driver/shell/price
   ("—" only if truly unknown). After the first sync the picker
   searches the full Crinacle catalog (1,197 models in the
   IEC60318-4 / 711 index at last check); a catalog model's curve
   downloads on first use and is then cached offline.
2. **nearest higher-tier matches** (more expensive than the IEM you put in; flagship pool estimated $200 and up). #1 is selected automatically — the graph is the proof of the similarity, and the PEQ/export are based on it.
   Score = (40% perceptual curve similarity + 15% tilt/slope +
   15% EQ feasibility + 30% driver/shell) × measurement-source
   confidence — merged in v1.5.0. Curve similarity is perceptual (v1.4.0): 1/6-octave
   smoothing, differences where voices live (200 Hz–6 kHz) count
   more than deep bass or upper treble, above 8 kHz counts zero,
   curves level-aligned (best constant offset, bounded ±3 dB).
   Tilt compares the overall bass-to-treble lean (weighted slope
   fit, 100 Hz–6 kHz, dB/octave; score = 100·exp(−|Δslope|/0.6)).
   EQ feasibility estimates how cleanly ten PEQ bands can reach
   the target: a fast linearised gain-only solve over the pool
   (cached per pair; the selected match still gets the full
   nonlinear solver), scored 100·exp(−residual wRMSE/1.0 dB) minus
   penalties for extreme gains, overall gain effort and deep
   preamp. Same-rig pairs (both Crinacle 711) get full confidence;
   cross-source ×0.97, demo-involved ×0.94 labelled provisional.
   The flagship pool is a researched table of 79 higher-tier
   models in Crinacle's catalog (est. price / driver / shell, each
   verified from a manufacturer/retailer/review source in
   `flagship_pool.py`); Sync prefetches their curves politely and
   caches them. Each card shows a score bar, the component
   breakdown (RMSE/Tilt/EQ/Arch), a Same Rig / Cross-rig /
   Provisional badge, wRMSE + max Δ, curve source + confidence,
   and a plain-English explanation. Click a card to make it the
   target. Honest ceiling: similarity is tonal balance —
   detail, distortion, decay, extension and soundstage do not
   transfer via PEQ, and the result may sound smoother or more
   muted, not premium.
3. **PEQ is calculated for you** — 10 biquad filters (low shelf, peaking,
   high shelf) fitted with scipy. Automatic fitting stops at 7.5–8 kHz
   because measurements above that depend heavily on ear-tip fit and the
   measurement coupler; chasing them usually makes things worse.
4. **Optional age calibration** (ISO 7029 inspired): a gentle presence and
   air lift for older listeners. It is a preference adjustment, not a
   medical hearing correction. Default age is 50; adjust or switch off.
5. **Tuning preference**: Neutral / Reference, Wide Soundstage,
   Acoustic & Vocal, or Energetic / Bassy shaping on top of the match.
6. **Edit manually** in the 10-Band PEQ Editor — sliders update the graph
   in real time. The automatic preamp turns the overall level down first
   so boosts never clip digitally; set your volume by ear to
   compensate — listening level is your personal choice. If the
   full-strength PEQ feels muted or held back, soften the filter
   gains in the editor; partial correction often sounds better.
7. **Export PEQ (.txt)** in universal EqualizerAPO format, with a no-space
   suggested file name such as `EW200_Target_Oxygen_50plus.txt` for easy
   import across devices and firmware.

## Universal export — which devices?

The exported file is plain EqualizerAPO-format PEQ:

```
Preamp: -6.2 dB
Filter 1: ON LSC Fc 100 Hz Gain 2.1 dB Q 0.70
Filter 2: ON PK Fc 2500 Hz Gain -1.8 dB Q 1.20
...
```

It is compatible with devices and apps that import EqualizerAPO-format
PEQ — for example many DAPs (HiByOS, FiiO, Shanling, etc.), Bluetooth
DAC/amps (Qudelix-5K, etc.), and EQ apps (Poweramp EQ, Wavelet,
EqualizerAPO/Peace, Roon). Individual devices were not all tested; check
your device's PEQ import feature.

Devices differ in how many PEQ bands they accept, so the Preview & Export
tab offers **Universal 10-band** (default), **8-band**, and **5-band**
profiles. The smaller profiles keep only the most impactful filters —
fewer bands means a less precise match. The editor always keeps all
10 bands internally.

## Data honesty

**Measurements by Crinacle — [crinacle.com](https://crinacle.com/graphs/graphtool/)**
(IEC60318-4 / 711 in-ear rig) are the base data.

- On first launch (and on **Sync Database (Crinacle first)**) the app
  downloads Crinacle's 711 index
  (`https://crinacle.com/graphing/data/phone_book.json`, the manifest
  AutoEq's `dbtools/crinacle_crawler.py` uses) plus curves for the
  built-in models, into `~/.iem_peq_studio/cache/` with a SQLite index.
  Other catalog models download their curve on first use. After that,
  everything works from cache offline. Fetching is polite: only models
  needed, cached, clear User-Agent, one retry with backoff.
- **No Crinacle curve files are bundled in this zip.** They download on
  your machine. Every Crinacle curve is labelled
  "Measurements by Crinacle — crinacle.com (IEC60318-4 / 711 rig)".
- One consistent rig (711) is used for comparability. Note Crinacle's
  newer B&K 5128/4620 database is a different rig and is not mixed in.
- Fallbacks, each labelled as what it is and **never labelled
  Crinacle**: models Crinacle has not measured (or whose download is
  blocked — crinacle.com sits behind Cloudflare and occasionally
  challenges automated fetches) fall back to the squig.link main
  community database (not Crinacle's own subdomain; rig may vary),
  then AutoEq community sources (HypetheSonics, Super Review,
  RikudouGoku, ToneDeafMonk, kr0mka — Crinacle's raw data is not
  redistributed in AutoEq), then the built-in approximate demo curves.
  Pressing Sync again retries Crinacle first and upgrades fallbacks.
- The 14 built-in IEMs (Simgot EW200, 7Hz Elua Ultra, TinHiFi T3 Plus,
  Moondrop Aria 2021, BLON BL-03, Tripowin Lea, Truthear Crinacle Zero
  Blue, Tanchjim Oxygen, Simgot EA1000, Softears Twilight, Sennheiser
  IE 600, Moondrop Variations, Moondrop Illumination, Campfire Vega
  2020) ship with **approximate offline demo curves** so the app works
  before/without sync. 13 of the 14 are in Crinacle's 711 index (all
  except 7Hz Elua Ultra); "Crinacle" in *Truthear Crinacle Zero Blue*
  is part of the product name, not a measurement-source claim.
- Different measurement rigs give different curves, especially in the
  treble. Treat every curve as a guide, then trust your ears.
- Prices are USD estimates where known. Driver and shell details are
  best-known public specs for the built-ins, "—" where unknown.
  Top-5 flagship ranking only uses models with known price ($200+),
  driver/shell metadata and a downloaded curve.
- EQ can copy another IEM's tonal balance. It cannot copy driver
  detail or speed, soundstage size, treble extension, low
  distortion, or how an IEM fits your ear. Expect a tuning preview,
  not a premium upgrade; the result may sound smoother or more
  muted than your IEM stock.

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | App entry point |
| `ui_main.py` | Main window: sidebar, tabs, cards, editor |
| `graph_widget.py` | Interactive squiglink-style graph (pyqtgraph) |
| `database_manager.py` | Crinacle-first sync + catalog, SQLite cache, labelled community/demo fallbacks |
| `peq_solver.py` | Flagship matching, 2-IEM compare summary, 10-band biquad PEQ solver |
| `exporter.py` | Universal EqualizerAPO export + preset profiles |
| `requirements.txt` | PySide6, pyqtgraph, numpy, scipy, requests |
| `tests/check_app.py` | Headless verification checks |

## Verify it yourself

```bash
python tests/check_app.py
```

This checks matching, PEQ error reduction, preamp safety, exact export
format (10/8/5-band), preset save/load, offline fallback loading,
2-IEM compare differences and summary, Crinacle index parsing and
attribution labels, and the headless GUI compare flow (default
unchanged, compare any IEM, use-as-target, clear).
