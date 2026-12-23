# tempest-rs

An approachable TEMPEST / van-Eck video-recovery tool, written in Rust.

Goal: open a capture file (or an SDR) and get a stable picture with **zero manual
tuning** — auto-detected line rate, frame rate, line count, and automatic
horizontal/vertical scroll correction — while keeping every value overridable.

Features today: capture-file and live-SDR reconstruction, an egui GUI and a headless
CLI, automatic de-slant and optional image enhancement, a spectral **scan** that finds
and ranks video-leak frequencies, and **on-the-fly live retuning**. See
[`docs/PLAN.md`](docs/PLAN.md) for the roadmap, and [`docs/COMB.md`](docs/COMB.md) for
why video leaks show up as a line-rate comb and how tempest uses it.

## Workspace layout

| Crate | Role |
|-------|------|
| `tempest-dsp-math` | FFT / spectrum / peak-finding helpers (no I/O) |
| `tempest-core`     | DSP: types, auto-detection, raster reconstruction, scan, enhancement (no I/O, no GUI) |
| `tempest-source`   | I/Q sources: capture files (gqrx/WAV) + SoapySDR (feature `soapy`) |
| `tempest-cli`      | Headless `tempest` binary (detect, render, scan, capture, …) |
| `tempest-gui`      | egui front end (file + live playback) |

## Build & run

```sh
cargo build --release
cargo test

# Detect timing from a GQRX capture (settings read from the filename):
cargo run -p tempest-cli --release -- detect /path/gqrx_..._10000000_fc.raw

# Headerless raw needs the rate/format:
cargo run -p tempest-cli --release -- detect capture.cs16 --rate 10e6 --format i16

# Launch the GUI:
cargo run -p tempest-gui --release
```

The live SoapySDR source needs the SoapySDR C library and is behind a feature flag; add
`--features soapy` to the `tempest-cli` / `tempest-gui` build to enable `scan --from/--to`,
`capture`, `devices`, and the GUI's Live SDR panel:

```sh
cargo build --release --features soapy
```

## Scanning for video leaks

A leaking display shows up as a **comb** in the signal envelope (a line-rate spike and its
harmonics). A live range scan retunes the SDR across the range and evaluates each full tune
window, ranking candidates by **content coherence** (how well a real image locks there — the
best viewability predictor). A file scan instead channelizes the one capture into sub-bands
to localize where within its band a leak sits, ranked by comb SNR.

```sh
# Scan a capture file across its captured bandwidth:
tempest scan capture.raw [--channels 10] [--min-snr 11]

# Sweep a live frequency range on the SDR (needs --features soapy),
# reusing a saved device/tuning profile. --from/--to default to 150e6..1500e6:
tempest scan --profile "my-rig" [--from 150e6 --to 1500e6] [--dwell 0.5] [--step <hz>]
```

Each candidate row reports the frequency (or sub-band offset), line rate, image height,
frame rate, coherence, and comb SNR (dB), and the best candidate comes with a ready-to-run
`capture`/`detect` suggestion.

The same scan is available in the GUI under **Scan for leaks**: *Scan loaded file* for the
open capture, or (with `soapy`) a live **Scan range** that sweeps the SDR with a progress
readout and a cancellable sweep. Each result row has a **Tune** button that loads the
candidate's frequency and timing so you can **Go live** on it.

## Live tuning on the fly

In the GUI's **Live SDR** panel the Frequency row has a **Step** field and **– / +**
buttons that retune the SDR **while it is streaming** — no stop/restart. Pressing *Enter*
in the frequency field retunes to the typed value. The frame player re-anchors cleanly
across each hop, so you can hunt for the strongest image interactively.

## License

MIT — see [`LICENSE`](LICENSE).
