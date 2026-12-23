# Project plan: `tempest-rs` — an approachable TEMPEST video-recovery tool

**Decisions (locked):** License **MIT** · First usable version prioritizes **capture-file
playback** over live SDR · Primary OS **Linux** · GUI framework **egui/eframe** · SDR
abstraction **SoapySDR**.

## 1. Guiding principles
- **Zero-config happy path.** Open a file or an SDR and it detects everything and shows
  video. Every auto value is visible and overridable, never hidden.
- **One pipeline, two front ends.** The DSP core is identical for live SDR and file
  playback; only the *source* differs.
- **Everything observable.** Expose the spectra, the detected comb, and the sync error in
  the GUI so the user can see *why* a value was chosen.
- **Rust safety + real-time.** Lock-free ring buffers between threads; no allocation in
  the hot path.

## 2. Workspace layout
```
tempest-rs/
└── crates/
    ├── tempest-dsp-math # FFT, spectrum, peak-finding, resampling, PLL (no I/O)
    ├── tempest-core     # DSP: types, auto-detect, raster. No I/O, no GUI.
    ├── tempest-source   # IqSource trait + SoapySDR + file (wav/gqrx) impls
    ├── tempest-gui      # egui/eframe app
    └── tempest-cli      # headless: detect params, render frames to PNG (tests/CI)
```
Keeping `tempest-core` free of I/O and GUI makes it unit-testable against existing
captures and reusable headless.

## 3. Data flow
```
Source ──IQ blocks──▶ [ring buf] ──▶ DSP worker ──frames──▶ [ring buf] ──▶ GUI/renderer
  │                                      │
  └─ capture settings (fs, fc)           ├─ auto-detect (sliding window)
                                         └─ sync tracker (per-frame h/v correction)
```
Three threads: **source**, **DSP**, **GUI**, connected by SPSC ring buffers so the SDR
never blocks on the GUI.

## 4. Components

### 4.1 Source abstraction (`tempest-source`)
```rust
pub trait IqSource: Send {
    fn settings(&self) -> CaptureSettings;              // fs, center freq, format
    fn read(&mut self, buf: &mut [Complex<f32>]) -> Result<usize>;
}
```
- **SoapySdrSource** (feature `soapy`): one code path for RTL-SDR, RSPdx, Airspy, HackRF,
  USRP, … Device settings (bias-tee `biasT_ctrl`, `antenna=Antenna B`, gains) exposed as
  generic key→value.
- **FileSource**: mmap, convert format on the fly, **pace playback** to real time
  (pause/seek/loop). Must stream multi-GB files, never load whole. *(Priority: this is the
  first-class source for v1.)*

### 4.2 Capture-settings detection (file sources)
- **GQRX `.raw`**: parse `gqrx_YYYYMMDD_HHMMSS_<fc>_<rate>_fc.raw` → fc + rate, float32.
- **WAV / RF64** (SDRconnect): sample rate + bit depth from the header; RF64 (>4 GB) and
  the `auxi` chunk (center freq, timestamp) need a small chunk walker (hound won't do
  RF64). *(auxi center-freq parse: TODO after M1.)*
- Headerless raw (`.cs16`, `.iq`): no self-describing rate → require `--rate/--format`.
- Everything shown in the GUI with an override field.

### 4.3 DSP core (`tempest-core`)
- **Demod**: amplitude envelope `|z|` (default), optional bandpass to reject interferers
  and pick a sideband.
- **Resample to integer samples/line** via polyphase/fractional resampler.
- **Raster fold**: envelope → H×W, running frame average (EMA, adjustable persistence).
- `rayon` for per-line work; consider SIMD envelope.

### 4.4 Auto-detection (ported from `tempest_params.py`, hardened) — **implemented**
- **Line rate**: decimated-envelope comb, integer-line scoring, **odd-line octave
  promotion** (half-rate comb ⇒ promote the higher octave).
- **Frame rate**: low-frequency blanking peak, parabolic-interpolated.
- Produces a **ranked candidate list** surfaced in the UI; re-runs on a sliding window so
  it can lock onto a source appearing mid-capture.

### 4.5 Sync tracking — auto h/v scroll correction (the hard, high-value part)
- **Vertical (frame roll)**: cross-correlate each frame's row-mean profile against the
  running average; a PLL trims the frame period so the image stops drifting.
- **Horizontal (line shear/scroll)**: estimate sub-sample line-start phase (comb phase or
  per-line correlation); fractional-delay resample to align lines.
- Both are second-order control loops with a user-exposed loop bandwidth ("lock
  strength"); live sync-error plotted.
- 2-D phase-correlation registration as the batch "enhance" mode for static scenes (frame
  stacking) — reproduces the 0.998 half-split result from the Wyze work.

### 4.6 GUI (`tempest-gui`, egui/eframe + wgpu)
- **Video**: grayscale frame → wgpu texture each frame; contrast/gamma/zoom/rotation/aspect
  (Disp-Width equivalent).
- **Control panel**: source picker (SDR list / open file), tuning/gain/bias-tee/antenna,
  **Params panel** with per-field Auto↔Manual toggle (line rate, height, FPS, bandwidth,
  sideband, persistence, lock bandwidth).
- **Diagnostics tab**: live envelope spectrum with comb markers, frame/line sync-error
  plots, candidate list — the "show your work" that makes it approachable.
- Snapshot (PNG) / record (raw IQ) buttons.

### 4.7 Manual overrides & config
- Every auto value is a field with Auto↔Manual; manual freezes the detector for that field.
- Persist last-used settings + named **profiles** (serde + TOML), e.g. a seeded
  "Wyze Cam Pan v2 @ 891 MHz" profile.

## 5. Key crates
`soapysdr`, `num-complex`, `rustfft`/`realfft`, `rubato` (resampling), `egui`/`eframe`/
`wgpu`, `memmap2`, `hound`/`riff` (+custom RF64), `crossbeam`/`rtrb`, `rayon`, `clap`,
`serde`/`toml`, `anyhow`/`thiserror`, `tracing`.

## 6. Testing & validation
- **Ground truth in hand**: the Wyze GQRX capture (→ 1687×20.008) and `WYZE_TEMPEST.md`.
  `tempest detect` must reproduce them; wire into CI as a regression test.
- Golden-frame test: headless render → compare to stored PNG (SSIM threshold).
- Unit tests per detector on synthetic combs, including a deliberately **odd-line**
  synthetic to lock the octave rule.
- `cargo test` + `clippy` + `fmt` gates.

## 7. Milestones
1. **M1 — Headless core + file source.** Workspace, `IqSource`, FileSource (gqrx+wav),
   ported auto-detect, `tempest detect`. Reproduce the Wyze numbers. *(scaffolded)*
2. **M2 — Static reconstruction + PNG out.** Raster fold + averaging + registration;
   `tempest render` matches `gqrx_recovered.png`.
3. **M3 — GUI with file playback.** egui app, live frame display, params panel with
   overrides, diagnostics spectrum.
4. **M4 — Live sync tracking.** Vertical + horizontal PLLs; stable rolling video.
5. **M5 — SoapySDR live source.** Enumeration, tuning/gain/bias-tee; test on the RSPdx.
6. **M6 — Polish.** Profiles, recording, packaging (AppImage/.deb), docs.

## 8. Risks & mitigations
- **Octave/line-count ambiguity** (odd-line displays): promotion rule + always show
  alternates + one-click octave toggle.
- **eDP-scrambled laptop panels won't recover content**: documented; tool still locks
  timing. Target unscrambled sources (cameras, external HDMI/VGA/DVI).
- **SoapySDR C deps**: feature-gated so file-only builds need no SoapySDR; document
  per-platform install.
- **Real-time throughput at 10+ MS/s**: profile early; SIMD envelope, decimate before FFT,
  GPU upload off the DSP thread.
- **GUI/DSP coupling**: strict ring-buffer boundary; GUI drops frames rather than
  back-pressuring the SDR.

## 9. Status
- [x] Workspace scaffold, MIT license
- [x] `CaptureSettings` / `SampleFormat` / `IqSource`
- [x] GQRX filename + WAV header settings detection
- [x] FileSource (mmap) + format conversion
- [x] Auto-detection port (frame/line/height, octave promotion)
- [x] `tempest detect` CLI
- [x] Raster fold + frame averaging + vertical-roll registration (M2)
- [x] `tempest render` -> PNG (reproduces the Wyze scene from gqrx_recovered.png)
- [x] 2-D sub-sample registration (vertical + horizontal), bilinear (M4, batch)
- [x] TrackingLoop alpha-beta control loop primitive for live tracking (M4)
- [x] Live streaming tracker: FramePlayer drives per-axis TrackingLoops each frame
      (jitter rejection + drift tracking), with a lock-strength control (M4)
- [x] egui GUI: file open, detect/reconstruct off-thread, frame display, params
      panel with manual overrides, status line (M3)
- [x] GUI diagnostics: envelope spectrum + line-rate comb marker (M3)
- [x] Paced playback: FramePlayer streams registered, EMA-blended frames at the
      detected frame rate, with persistence control (M3)
- [x] GUI sync-error plot over time (vertical/horizontal residual) (M3/M4)
- [x] Sync-tracking loops driving live playback (TrackingLoop wired into FramePlayer) (M4)
- [x] SoapySDR source (M5): structured device enumeration, open/tune (freq, rate,
      bandwidth, antenna, manual-gain-or-AGC, bias-tee), robust streaming (overflow
      retry + count, timeout handling). Hardware-verified on the RSPdx.
- [x] CLI live commands (M5): `tempest devices` (enumerate) and `tempest capture`
      (stream a device to a GQRX-named .raw the file pipeline auto-detects).
- [x] GUI live-source wiring (M5): "Live SDR" panel (device picker, freq/rate/gain/
      antenna/bandwidth/bias-tee) streaming straight into the FramePlayer + diagnostics,
      behind the `soapy` feature. Hardware-verified live on the RSPdx.
- [x] Named profiles (M6): `Profile`/`ProfileStore` (serde + TOML) with a seeded
      "Wyze Cam Pan v2 @ 893 MHz" profile; `tempest profiles` lists them and
      `tempest capture --profile <name>` tunes a live capture from one flag.
- [x] GUI profile integration (M6): "Profiles" panel to pick/load, save the current
      fields as a named profile, and delete; persisted to the TOML store on disk.
- [x] Recording (raw IQ) + snapshot (PNG) in the GUI (M6): "Record raw I/Q"
      writes the live stream to a GQRX-named .raw (shared `gqrx_name` builder, so
      it auto-detects on replay); "Save PNG" exports the current frame. Live
      recording hardware-verified on the RSPdx (recorded file renders cleanly).
- [x] GUI usability fixes: scrollable left sidebar; live-adjustable timing overrides
      (DragValue + nudge buttons + Auto) shared with the playback thread so edits apply
      mid-stream; detected values shown. Live sync fix: a continuous reader thread drains
      the SDR gap-free so frames stay phase-aligned (no more jumping); the processor drops
      only whole frames when behind. Hardware-verified on the RSPdx (stable image, comb
      locks at 33752 Hz).
- [x] Auto-center (M6): the displayed frame is re-centered on its content each push
      (circular-centroid estimate, smoothed, display-only so it never fights the sync
      loops), toggled by "Auto-center image". Stops the recovered image floating around.
      Hardware-verified on the RSPdx.
- [x] Auto de-slant (M7): one-shot line-rate de-shear (`deshear_line_rate`) run at stream
      start, maximizing within-frame column-profile focus to remove the diagonal slant from
      a slightly-off detected rate. Unlike `refine_line_rate` (frame-to-frame correlation,
      blind to a consistent shear) it measures the shear directly. Toggle "Auto de-slant
      (line rate)" (default on, skipped when the rate is overridden); `render --deshear` in
      the CLI. Hardware-verified on the RSPdx (33772 -> 33752 Hz, image upright).
- [x] Classical image enhancement (M8): `enhance_gray` (`enhance` module) — denoise-forward
      and tuned for the noisy live single-frame case: an edge-preserving guided filter
      (applied twice) then a global percentile contrast stretch, blended by a strength.
      (Local-contrast/CLAHE and unsharp were dropped: they shine on a heavily averaged frame
      but amplify per-frame noise live.) Display-only (never touches the EMA or sync loops);
      toggle "Enhance image" (default off), `render --enhance` in the CLI. Classical/
      deterministic, so it cannot hallucinate detail (an off-the-shelf DL restorer did, see
      the tools/offline-enhance study). Also: Persistence slider now defaults to 0.0.
- [x] Spectral scan (M9): `scan_iq` (`scan` module) channelizes a captured band into
      sub-bands (mix + boxcar-decimate) and runs the comb detector on each, returning the
      sub-bands that show a line-rate comb, ranked by comb SNR; `dedup_hits` collapses the
      same leak seen in adjacent sub-bands / tune steps. CLI `tempest scan <file>` scans a
      capture across its band; `tempest scan --from <hz> --to <hz>` (soapy) retunes the SDR
      across a range (profile-aware) and ranks absolute candidate frequencies to capture
      from. Hardware-verified on the RSPdx (recovers the 33752 Hz Wyze comb across the band).
- [x] Spectral scan in the GUI (M10): a "Scan for leaks" panel runs the same scan off the
      UI thread — "Scan loaded file" for the open capture, and (soapy) a live "Scan range"
      that sweeps the SDR (using the Live SDR settings), with progress, a cancellable sweep,
      and a ranked candidate table whose "Tune" button loads a candidate's frequency/timing
      so the user can Go live on it.
- [x] On-the-fly live retune (M11): the Live SDR Frequency row gains a Step field and
      +/- buttons that retune the SDR mid-stream (Enter in the field does too). A shared
      atomic carries the desired center to the reader thread, which applies it before its
      next read and flags a stream gap so the raster phase re-anchors cleanly.
- [x] Scan accuracy + Tune crash fix (M12): the live range scan now evaluates each full tune
      window (`scan_center`) and reports real tunable centers ranked by `content_coherence`
      (the viewability score) instead of channelized sub-band offsets ranked by comb SNR,
      which pointed the SDR away from the leak. Tune-window overlap defaults to 50%. The GUI
      caps the display texture to the GPU's 8192 px limit (and clamps the height override), so
      a stray harmonic height can no longer crash the renderer.
- [ ] Packaging: AppImage / .deb, README + usage docs (M6)
- [ ] WAV `auxi` center-freq parse (TODO); CI golden-frame fixture (TODO)
