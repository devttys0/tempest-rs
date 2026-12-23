//! Background worker: file I/O + detection + reconstruction run off the UI thread, so
//! the GUI stays responsive. Results are sent back over a channel and the egui context
//! is woken with `request_repaint`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use tempest_core::{
    center_on_content, default_width, deshear_line_rate, detect, display_spectrum, reconstruct,
    scan_iq, CaptureSettings, DetectOpts, DetectedParams, FramePlayer, RasterParams, SampleFormat,
    ScanHit, ScanOpts, SpectrumView,
};
use tempest_source::{settings::detect_file_settings, FileSource};

/// A reconstructed image handed back to the UI (raw grayscale).
pub struct ImageMsg {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    /// Sync-tracking residual for this frame (0 for one-shot reconstruct).
    pub sync_v: f32,
    pub sync_h: f32,
}

/// Messages from the worker to the UI.
pub enum Msg {
    Status(String),
    Settings(CaptureSettings),
    Detected(DetectedParams),
    Spectrum(SpectrumView),
    Image(ImageMsg),
    /// Progress line during a scan.
    ScanProgress(String),
    /// Final ranked scan candidates.
    ScanDone(Vec<ScanHit>),
    /// The antenna and bandwidth (Hz) a live device is actually using, so the UI can show
    /// the driver's defaults in fields left on Auto.
    #[cfg_attr(not(feature = "soapy"), allow(dead_code))]
    LiveDevice {
        antenna: Option<String>,
        bandwidth: Option<f64>,
    },
    Error(String),
    Done,
}

/// Live-adjustable playback knobs, shared with the UI so changes take effect mid-stream.
/// Overrides are `None` to use the auto-detected value, `Some` to force a value.
#[derive(Clone, Copy)]
pub struct Tunables {
    pub line_rate: Option<f64>,
    pub height: Option<u32>,
    pub width: Option<u32>,
    pub persistence: f32,
    /// Re-center the displayed image on its content each frame.
    pub center: bool,
    /// De-shear the auto-detected line rate at stream start (removes the diagonal slant
    /// from a slightly-off detected rate). Ignored when `line_rate` is overridden.
    pub deshear: bool,
    /// Apply classical image enhancement (edge-preserving denoise + contrast) to the display.
    pub enhance: bool,
    /// Average each pair of adjacent rows (removes alternate-line stripes).
    pub merge_rows: bool,
}

impl Default for Tunables {
    fn default() -> Self {
        Tunables {
            line_rate: None,
            height: None,
            width: None,
            persistence: 0.85,
            center: true,
            deshear: true,
            enhance: false,
            merge_rows: false,
        }
    }
}

/// Build the enhancement params for a tunable state (None = disabled).
fn enhance_params(t: &Tunables) -> Option<tempest_core::EnhanceParams> {
    t.enhance.then(tempest_core::EnhanceParams::default)
}

/// A request to scan a capture file across its band for video-leak combs.
pub struct ScanFileJob {
    pub file: PathBuf,
    pub rate: Option<f64>,
    pub format: Option<String>,
    pub start_s: f64,
    pub seconds: f64,
    pub channels: usize,
    pub min_snr: f32,
}

/// Scan a capture file off-thread; sends [`Msg::ScanDone`] with ranked candidates.
pub fn spawn_scan_file(job: ScanFileJob, tx: Sender<Msg>, wake: impl Fn() + Send + 'static) {
    thread::spawn(move || {
        let send = |m: Msg| {
            let _ = tx.send(m);
            wake();
        };
        send(Msg::ScanProgress("scanning capture band...".into()));
        match run_scan_file(&job) {
            Ok(hits) => send(Msg::ScanDone(hits)),
            Err(e) => send(Msg::Error(format!("{e:#}"))),
        }
        send(Msg::Done);
    });
}

fn run_scan_file(job: &ScanFileJob) -> anyhow::Result<Vec<ScanHit>> {
    let mut settings = detect_file_settings(&job.file)?
        .ok_or_else(|| anyhow::anyhow!("unknown capture settings; set rate and format"))?;
    if let Some(rate) = job.rate {
        settings.sample_rate = rate;
    }
    if let Some(fmt) = &job.format {
        if let Some(f) = SampleFormat::parse(fmt) {
            settings.format = f;
        }
    }
    let src = FileSource::open(&job.file, settings.clone(), 0)?;
    let start = (job.start_s * settings.sample_rate) as usize;
    let count = (job.seconds * settings.sample_rate) as usize;
    let iq = src.read_window(start, count);
    anyhow::ensure!(!iq.is_empty(), "no samples in the chosen window");
    let opts = ScanOpts {
        channels: job.channels.max(1),
        min_comb_snr: job.min_snr,
        detect: DetectOpts::default(),
    };
    Ok(scan_iq(
        &iq,
        settings.sample_rate,
        settings.center_freq,
        &opts,
    ))
}

/// De-shear a detected line rate against a detection window, unless the user has forced a
/// line rate (then their value wins). Returns the rate to use as the raster base.
fn deshear_detected(
    iq: &[num_complex::Complex<f32>],
    rate: f64,
    det: &DetectedParams,
    t: &Tunables,
) -> f64 {
    if !t.deshear || t.line_rate.is_some() {
        return det.line_rate;
    }
    let p = RasterParams {
        sample_rate: rate,
        line_rate: det.line_rate,
        height: det.height,
        width: 2, // ignored by the focus metric (it uses its own internal width)
    };
    deshear_line_rate(iq, &p, 0.0015, 40)
}

/// Handle the UI and a playback thread share, so slider/override edits apply live.
pub type SharedTunables = Arc<Mutex<Tunables>>;

/// What the UI asks the worker to do.
pub struct Job {
    pub file: PathBuf,
    pub rate: Option<f64>,
    pub format: Option<String>,
    pub start_s: f64,
    pub seconds: f64,
    /// Reconstruct as well as detect, using these overrides where set.
    pub render: bool,
    pub line_rate: Option<f64>,
    pub height: Option<u32>,
    pub width: Option<u32>,
    pub frames: usize,
    /// Live-adjustable knobs for paced playback (ignored by one-shot detect/reconstruct).
    pub tune: SharedTunables,
}

fn resolve_settings(job: &Job) -> anyhow::Result<CaptureSettings> {
    let mut s = detect_file_settings(&job.file)?;
    if let Some(rate) = job.rate {
        match &mut s {
            Some(cs) => cs.sample_rate = rate,
            None => {
                s = Some(CaptureSettings {
                    sample_rate: rate,
                    center_freq: None,
                    format: SampleFormat::F32,
                })
            }
        }
    }
    if let Some(fmt) = &job.format {
        if let Some(f) = SampleFormat::parse(fmt) {
            if let Some(cs) = &mut s {
                cs.format = f;
            }
        }
    }
    s.ok_or_else(|| anyhow::anyhow!("unknown capture settings; set rate and format"))
}

/// Spawn the job on a background thread. `wake` is called after each message so the UI
/// can `request_repaint`.
pub fn spawn(job: Job, tx: Sender<Msg>, wake: impl Fn() + Send + 'static) {
    thread::spawn(move || {
        let send = |m: Msg| {
            let _ = tx.send(m);
            wake();
        };
        if let Err(e) = run(&job, &send) {
            send(Msg::Error(format!("{e:#}")));
        }
        send(Msg::Done);
    });
}

fn run(job: &Job, send: &impl Fn(Msg)) -> anyhow::Result<()> {
    send(Msg::Status("resolving settings...".into()));
    let settings = resolve_settings(job)?;
    send(Msg::Settings(settings.clone()));

    let src = FileSource::open(&job.file, settings.clone(), 0)?;
    let start = (job.start_s * settings.sample_rate) as usize;
    let count = (job.seconds * settings.sample_rate) as usize;
    send(Msg::Status(format!(
        "reading {:.1}s window...",
        job.seconds
    )));
    let iq = src.read_window(start, count);
    anyhow::ensure!(!iq.is_empty(), "no samples in the chosen window");

    send(Msg::Status("detecting timing...".into()));
    let opts = DetectOpts::default();
    let det = detect(&iq, settings.sample_rate, &opts)?;
    let (line_rate, height) = (
        job.line_rate.unwrap_or(det.line_rate),
        job.height.unwrap_or(det.height),
    );
    if let Some(mut sv) = display_spectrum(&iq, settings.sample_rate, &opts) {
        sv.line_rate_hz = line_rate;
        send(Msg::Spectrum(sv));
    }
    send(Msg::Detected(det));

    if job.render {
        let width = job.width.unwrap_or_else(|| default_width(line_rate));
        let params = RasterParams {
            sample_rate: settings.sample_rate,
            line_rate,
            height,
            width,
        };
        send(Msg::Status(format!(
            "reconstructing {height}x{width} (<= {} frames)...",
            job.frames
        )));
        let mut frame = reconstruct(&iq, &params, job.frames)
            .ok_or_else(|| anyhow::anyhow!("not enough samples to reconstruct"))?;
        let tune = *job.tune.lock().unwrap();
        if tune.center {
            // The fold starts at an arbitrary sample, so the raw frame usually shows its
            // halves swapped around the blanking band; roll the content to the middle.
            frame = center_on_content(&frame);
        }
        if tune.merge_rows {
            frame = tempest_core::merge_row_pairs(&frame);
        }
        let pixels = match enhance_params(&tune) {
            Some(ep) => tempest_core::enhance_gray(
                &frame.pixels,
                frame.width as usize,
                frame.height as usize,
                &ep,
            ),
            None => frame.pixels,
        };
        send(Msg::Image(ImageMsg {
            width: frame.width,
            height: frame.height,
            pixels,
            sync_v: 0.0,
            sync_h: 0.0,
        }));
        send(Msg::Status("done".into()));
    }
    Ok(())
}

/// Spawn paced playback: detect once, then stream averaged frames at the detected frame
/// rate, registering and EMA-blending each one, until `running` is cleared or the UI drops
/// it. Loops back to the start at EOF.
pub fn spawn_playback(
    job: Job,
    tx: Sender<Msg>,
    running: Arc<AtomicBool>,
    wake: impl Fn() + Send + 'static,
) {
    thread::spawn(move || {
        let send = |m: Msg| {
            let _ = tx.send(m);
            wake();
        };
        if let Err(e) = run_playback(&job, &send, &running) {
            send(Msg::Error(format!("{e:#}")));
        }
        send(Msg::Done);
    });
}

/// Resolve the effective raster params from the detected timing plus live overrides.
fn effective_params(rate: f64, det_line: f64, det_height: u32, t: &Tunables) -> RasterParams {
    let line_rate = t.line_rate.unwrap_or(det_line).max(1.0);
    let height = t.height.unwrap_or(det_height).max(2);
    let width = t.width.unwrap_or_else(|| default_width(line_rate)).max(2);
    RasterParams {
        sample_rate: rate,
        line_rate,
        height,
        width,
    }
}

fn run_playback(job: &Job, send: &impl Fn(Msg), running: &AtomicBool) -> anyhow::Result<()> {
    send(Msg::Status("resolving settings...".into()));
    let settings = resolve_settings(job)?;
    send(Msg::Settings(settings.clone()));
    let rate = settings.sample_rate;

    let src = FileSource::open(&job.file, settings.clone(), 0)?;
    let total = src.len_samples();
    let start = ((job.start_s * rate) as usize).min(total);

    // Detect timing (and the diagnostics spectrum) on an initial window.
    send(Msg::Status("detecting timing...".into()));
    let opts = DetectOpts::default();
    let det_win = src.read_window(start, (4.0 * rate) as usize);
    anyhow::ensure!(!det_win.is_empty(), "no samples at the chosen start");
    let det = detect(&det_win, rate, &opts)?;
    let mut tune = *job.tune.lock().unwrap();
    if tune.deshear && tune.line_rate.is_none() {
        send(Msg::Status("de-shearing line rate...".into()));
    }
    let det_line = deshear_detected(&det_win, rate, &det, &tune);
    let det_height = det.height;
    let mut params = effective_params(rate, det_line, det_height, &tune);
    if let Some(mut sv) = display_spectrum(&det_win, rate, &opts) {
        sv.line_rate_hz = params.line_rate;
        send(Msg::Spectrum(sv));
    }
    send(Msg::Detected(det));

    let mut player = FramePlayer::new(params, tune.persistence);
    let mut frame_len = player.frame_len();

    send(Msg::Status("playing...".into()));
    let mut cursor = start;
    // Real-time pacing: the stream position that should be on screen is tied to the wall
    // clock (`origin` + elapsed * rate). When processing keeps up, every frame is played;
    // when it cannot (e.g. Enhance on a large raster), whole frames are skipped to stay in
    // real time instead of drifting into slow motion. Whole-frame skips keep the raster
    // phase, and registration absorbs the small residual.
    let mut clock = Instant::now();
    let mut origin = start;
    let (mut window_t, mut window_played, mut window_skipped) = (Instant::now(), 0usize, 0usize);
    let mut reported_skipping = false;
    while running.load(Ordering::Relaxed) {
        // Pick up live edits; rebuild the player if the raster geometry changed.
        let now = *job.tune.lock().unwrap();
        let new_params = effective_params(rate, det_line, det_height, &now);
        if (new_params.line_rate, new_params.height, new_params.width)
            != (params.line_rate, params.height, params.width)
        {
            params = new_params;
            player = FramePlayer::new(params, now.persistence);
            frame_len = player.frame_len();
        }
        tune = now;

        // Behind real time by a frame or more: skip whole frames to catch up.
        let due = origin + (clock.elapsed().as_secs_f64() * rate) as usize;
        if due > cursor + frame_len {
            let skip = (due - cursor) / frame_len;
            cursor += skip * frame_len;
            window_skipped += skip;
        }

        // Looping back to the start breaks the raster phase but not the picture: re-sync
        // onto the averaged image rather than discarding it (no jump, no lost persistence).
        if cursor + frame_len + 2 > total {
            cursor = start;
            player.resync();
            clock = Instant::now();
            origin = start;
        }
        let iq = src.read_window(cursor, frame_len + 2);
        if iq.len() < frame_len {
            cursor = start;
            player.resync();
            clock = Instant::now();
            origin = start;
            continue;
        }
        player.set_persistence(tune.persistence);
        player.set_auto_center(tune.center);
        player.set_enhance(enhance_params(&tune));
        player.set_merge_rows(tune.merge_rows);
        let frame = player.push(&iq);
        let sync = player.last_sync();
        send(Msg::Image(ImageMsg {
            width: frame.width,
            height: frame.height,
            pixels: frame.pixels,
            sync_v: sync.v,
            sync_h: sync.h,
        }));
        cursor += frame_len;
        window_played += 1;

        // Report (every ~2 s) whether playback is keeping up without skipping.
        if window_t.elapsed() >= Duration::from_secs(2) {
            if window_skipped > 0 {
                send(Msg::Status(format!(
                    "playing in real time; processing is too slow for every frame \
                     (skipped {window_skipped} of {})",
                    window_played + window_skipped
                )));
                reported_skipping = true;
            } else if reported_skipping {
                send(Msg::Status("playing...".into()));
                reported_skipping = false;
            }
            (window_t, window_played, window_skipped) = (Instant::now(), 0, 0);
        }

        // Wait until the frame just shown is due to have finished, in stream time.
        let shown_until = (cursor - origin) as f64 / rate;
        let ahead = shown_until - clock.elapsed().as_secs_f64();
        if ahead > 0.0 {
            thread::sleep(Duration::from_secs_f64(ahead));
        }
    }
    send(Msg::Status("stopped".into()));
    Ok(())
}

// ---------------------------------------------------------------------------
// Live SoapySDR playback (feature = "soapy")
// ---------------------------------------------------------------------------

/// Device + tuning parameters for a live playback session.
#[cfg(feature = "soapy")]
pub struct LiveJob {
    /// SoapySDR argument string, or empty for the first device.
    pub device: String,
    pub freq: f64,
    pub rate: f64,
    /// Manual gain in dB, or `None` for hardware AGC.
    pub gain: Option<f64>,
    pub antenna: Option<String>,
    pub bandwidth: Option<f64>,
    pub bias_tee: bool,
    /// Live-adjustable timing/display knobs, shared with the UI.
    pub tune: SharedTunables,
    /// When set, record the live I/Q to a GQRX-named `.raw` file in this directory.
    pub record_dir: Option<PathBuf>,
    /// Desired center frequency (f64 bits), shared with the UI so it can retune the SDR
    /// mid-stream. The reader thread applies a change on its next read.
    pub retune: Arc<std::sync::atomic::AtomicU64>,
    /// Set by the UI to request a fresh timing auto-detection in place (e.g. after a Tune
    /// retune), without tearing down and reopening the device.
    pub redetect: Arc<AtomicBool>,
}

/// Encode/decode a frequency into the shared retune atomic.
#[cfg(feature = "soapy")]
pub fn freq_to_bits(hz: f64) -> u64 {
    hz.to_bits()
}

#[cfg(feature = "soapy")]
pub fn spawn_live_playback(
    job: LiveJob,
    tx: Sender<Msg>,
    running: Arc<AtomicBool>,
    wake: impl Fn() + Send + 'static,
) {
    thread::spawn(move || {
        let send = |m: Msg| {
            let _ = tx.send(m);
            wake();
        };
        if let Err(e) = run_live_playback(&job, &send, &running) {
            send(Msg::Error(format!("{e:#}")));
        }
        send(Msg::Done);
    });
}

/// A contiguous chunk of live samples, tagged so the processor knows whether the stream
/// was interrupted (an overflow dropout) just before it.
#[cfg(feature = "soapy")]
struct LiveChunk {
    samples: Vec<num_complex::Complex<f32>>,
    /// True if one or more overflow dropouts occurred immediately before this chunk, i.e.
    /// there is a gap in the stream here (so raster phase is broken and must re-anchor).
    gap_before: bool,
}

/// Reader thread: drain the SDR as fast as it arrives (no DSP), recording every sample
/// and forwarding contiguous chunks to the processor. Keeping this loop tight is what
/// fixes live sync: the processor's heavy per-frame work no longer stalls the stream and
/// drops a random number of samples between frames (which randomized the raster phase).
#[cfg(feature = "soapy")]
#[allow(clippy::too_many_arguments)]
fn spawn_reader(
    mut src: tempest_source::SoapySource,
    tx: std::sync::mpsc::Sender<LiveChunk>,
    running: Arc<AtomicBool>,
    recorder: Option<(std::io::BufWriter<std::fs::File>, std::path::PathBuf)>,
    overflows: Arc<std::sync::atomic::AtomicU64>,
    rec_samples: Arc<std::sync::atomic::AtomicU64>,
    retune: Arc<std::sync::atomic::AtomicU64>,
    tuned_hz: f64,
) -> thread::JoinHandle<()> {
    use std::io::Write;
    use tempest_source::IqSource;
    thread::spawn(move || {
        let mut recorder = recorder;
        let mut buf = vec![num_complex::Complex::new(0.0f32, 0.0f32); 1 << 16];
        let mut last_ov = 0u64;
        let mut tuned = tuned_hz;
        while running.load(Ordering::Relaxed) {
            // Apply an on-the-fly retune requested by the UI before the next read.
            let want = f64::from_bits(retune.load(Ordering::Relaxed));
            let mut retuned = false;
            if want > 0.0 && want != tuned {
                if src.set_frequency(want).is_ok() {
                    tuned = want;
                    retuned = true;
                } else {
                    tuned = want; // don't hammer a failing retune every loop
                }
            }
            let got = match src.read(&mut buf) {
                Ok(0) => continue, // transient timeout
                Ok(n) => n,
                Err(_) => break,
            };
            let ov = src.overflows();
            // A retune breaks raster phase (new signal content), so re-anchor after it too.
            let gap_before = ov != last_ov || retuned;
            last_ov = ov;
            overflows.store(ov, Ordering::Relaxed);
            let samples = buf[..got].to_vec();
            if let Some((w, _)) = &mut recorder {
                for c in &samples {
                    let _ = w.write_all(&c.re.to_le_bytes());
                    let _ = w.write_all(&c.im.to_le_bytes());
                }
                rec_samples.fetch_add(got as u64, Ordering::Relaxed);
            }
            if tx
                .send(LiveChunk {
                    samples,
                    gap_before,
                })
                .is_err()
            {
                break; // processor gone
            }
        }
        if let Some((mut w, _)) = recorder {
            let _ = w.flush();
        }
    })
}

/// Run the detector on a captured window, de-shear, and build the raster params + frame
/// player, sending Detected/Spectrum to the UI. Used at stream start and on an in-place
/// re-detect after a retune.
#[cfg(feature = "soapy")]
fn build_from_detection(
    acc: &[num_complex::Complex<f32>],
    rate: f64,
    job: &LiveJob,
    send: &impl Fn(Msg),
) -> anyhow::Result<(f64, u32, RasterParams, FramePlayer, usize)> {
    let opts = DetectOpts::default();
    let det = detect(acc, rate, &opts)?;
    let tune = *job.tune.lock().unwrap();
    if tune.deshear && tune.line_rate.is_none() {
        send(Msg::Status("de-shearing line rate...".into()));
    }
    let det_line = deshear_detected(acc, rate, &det, &tune);
    let det_height = det.height;
    let params = effective_params(rate, det_line, det_height, &tune);
    if let Some(mut sv) = display_spectrum(acc, rate, &opts) {
        sv.line_rate_hz = params.line_rate;
        send(Msg::Spectrum(sv));
    }
    send(Msg::Detected(det));
    let player = FramePlayer::new(params, tune.persistence);
    let frame_len = player.frame_len();
    Ok((det_line, det_height, params, player, frame_len))
}

/// Accumulate `det_n` samples for detection, restarting cleanly on a stream gap (so a window
/// gathered right after a retune contains only new-frequency data). Returns `None` if the
/// stream ended or the session was cancelled before enough samples arrived.
#[cfg(feature = "soapy")]
fn gather_detection_window(
    rx: &std::sync::mpsc::Receiver<LiveChunk>,
    running: &AtomicBool,
    det_n: usize,
) -> Option<Vec<num_complex::Complex<f32>>> {
    use std::sync::mpsc::RecvTimeoutError;
    let mut acc = Vec::with_capacity(det_n + (1 << 16));
    while acc.len() < det_n && running.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(c) => {
                if c.gap_before {
                    acc.clear(); // start clean on the far side of the retune gap
                }
                acc.extend_from_slice(&c.samples);
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
    (acc.len() >= det_n / 2).then_some(acc)
}

#[cfg(feature = "soapy")]
fn run_live_playback(
    job: &LiveJob,
    send: &impl Fn(Msg),
    running: &AtomicBool,
) -> anyhow::Result<()> {
    use std::io::BufWriter;
    use std::sync::atomic::AtomicU64;
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tempest_source::{IqSource, SoapyConfig, SoapySource};

    send(Msg::Status("opening device...".into()));
    let mut cfg = SoapyConfig::new(job.device.clone(), job.rate, job.freq);
    cfg.gain = job.gain;
    cfg.antenna = job.antenna.clone();
    cfg.bandwidth = job.bandwidth;
    cfg.bias_tee = job.bias_tee;
    let src = SoapySource::open(&cfg)?;
    let settings = src.settings();
    send(Msg::Settings(settings.clone()));
    let (antenna, bandwidth) = src.active_antenna_bandwidth();
    send(Msg::LiveDevice { antenna, bandwidth });
    let rate = settings.sample_rate;

    // Optional raw-I/Q recording to a GQRX-named file (auto-detected on replay).
    let mut rec_path = None;
    let recorder = if let Some(dir) = &job.record_dir {
        std::fs::create_dir_all(dir)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let name = tempest_source::settings::gqrx_name(job.freq, rate, now);
        let path = dir.join(name);
        let file = std::fs::File::create(&path)?;
        send(Msg::Status(format!("recording to {}", path.display())));
        rec_path = Some(path.clone());
        Some((BufWriter::with_capacity(1 << 22, file), path))
    } else {
        None
    };

    // Start the continuous reader thread; from here we only consume its chunks.
    let (tx, rx) = std::sync::mpsc::channel::<LiveChunk>();
    let run_flag = Arc::new(AtomicBool::new(true));
    let overflows = Arc::new(AtomicU64::new(0));
    let rec_samples = Arc::new(AtomicU64::new(0));
    let reader = spawn_reader(
        src,
        tx,
        run_flag.clone(),
        recorder,
        overflows.clone(),
        rec_samples.clone(),
        job.retune.clone(),
        job.freq,
    );

    // --- Accumulate a detection window from the gap-free stream. ---
    send(Msg::Status("detecting timing (reading ~3 s)...".into()));
    let det_n = (3.0 * rate) as usize;
    let mut acc: Vec<num_complex::Complex<f32>> = Vec::with_capacity(det_n + (1 << 16));
    while acc.len() < det_n && running.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(c) => acc.extend_from_slice(&c.samples),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    if acc.len() < det_n / 2 {
        run_flag.store(false, Ordering::Relaxed);
        let _ = reader.join();
        anyhow::bail!("device returned too few samples to detect timing");
    }
    if !running.load(Ordering::Relaxed) {
        run_flag.store(false, Ordering::Relaxed);
        let _ = reader.join();
        return Ok(());
    }

    let (mut det_line, mut det_height, mut params, mut player, mut frame_len) =
        build_from_detection(&acc, rate, job, send)?;

    // Fresh phase for playback.
    acc.clear();
    send(Msg::Status("live...".into()));
    while running.load(Ordering::Relaxed) {
        // A Tune retune requests a fresh timing auto-detection at the new center, in place
        // (no device teardown), so clicking through scan candidates "just works".
        if job.redetect.swap(false, Ordering::Relaxed) {
            send(Msg::Status(
                "re-detecting timing at new frequency...".into(),
            ));
            if let Some(win) = gather_detection_window(&rx, running, det_n) {
                match build_from_detection(&win, rate, job, send) {
                    Ok((dl, dh, p, pl, fl)) => {
                        det_line = dl;
                        det_height = dh;
                        params = p;
                        player = pl;
                        frame_len = fl;
                        send(Msg::Status("live...".into()));
                    }
                    Err(e) => send(Msg::Status(format!("no timing at this frequency ({e})"))),
                }
            }
            acc.clear();
            continue;
        }
        // Live edits: rebuild the raster if geometry changed.
        let now = *job.tune.lock().unwrap();
        let new_params = effective_params(rate, det_line, det_height, &now);
        if (new_params.line_rate, new_params.height, new_params.width)
            != (params.line_rate, params.height, params.width)
        {
            params = new_params;
            player = FramePlayer::new(params, now.persistence);
            frame_len = player.frame_len();
            acc.clear();
        }
        let tune = now;
        player.set_persistence(tune.persistence);
        player.set_auto_center(tune.center);
        player.set_enhance(enhance_params(&tune));
        player.set_merge_rows(tune.merge_rows);

        // Gather at least one frame; block briefly if the stream has not delivered yet.
        if acc.len() < frame_len {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(c) => {
                    if c.gap_before {
                        // Stream gap: the raster phase is broken here. Restart the frame
                        // boundary at this chunk and re-sync it onto the averaged image
                        // (resetting would make the picture jump and drop its persistence).
                        acc.clear();
                        player.resync();
                    }
                    acc.extend_from_slice(&c.samples);
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // Drain whatever else is queued without blocking.
        while let Ok(c) = rx.try_recv() {
            if c.gap_before {
                acc.clear();
                player.resync();
            }
            acc.extend_from_slice(&c.samples);
        }

        // Bound latency: if we have fallen behind, drop WHOLE frames from the front so the
        // raster phase stays aligned (a gap that is a multiple of frame_len does not shift
        // the image; the sync loop keeps tracking the slow residual drift).
        let max_acc = frame_len * 4;
        if acc.len() > max_acc {
            let extra_frames = (acc.len() - frame_len * 2) / frame_len;
            acc.drain(0..extra_frames * frame_len);
        }
        if acc.len() < frame_len {
            continue;
        }

        let frame = player.push(&acc[..frame_len]);
        acc.drain(0..frame_len);
        let sync = player.last_sync();
        send(Msg::Image(ImageMsg {
            width: frame.width,
            height: frame.height,
            pixels: frame.pixels,
            sync_v: sync.v,
            sync_h: sync.h,
        }));
    }

    // Stop the reader and report.
    run_flag.store(false, Ordering::Relaxed);
    let _ = reader.join();
    let ov = overflows.load(Ordering::Relaxed);
    match rec_path {
        Some(path) => send(Msg::Status(format!(
            "stopped ({ov} overflow dropouts); recorded {:.1} s to {}",
            rec_samples.load(Ordering::Relaxed) as f64 / rate,
            path.display()
        ))),
        None => send(Msg::Status(format!("stopped ({ov} overflow dropouts)"))),
    }
    Ok(())
}

/// A live frequency-range scan request.
#[cfg(feature = "soapy")]
pub struct ScanLiveJob {
    pub device: String,
    pub rate: f64,
    pub gain: Option<f64>,
    pub antenna: Option<String>,
    pub bandwidth: Option<f64>,
    pub bias_tee: bool,
    pub from: f64,
    pub to: f64,
    pub step: f64,
    pub dwell: f64,
    pub min_snr: f32,
}

/// Sweep the SDR across a frequency range off-thread, scanning each tune step for combs;
/// sends [`Msg::ScanProgress`] as it goes and [`Msg::ScanDone`] with ranked candidates.
/// Honors `running` so the UI can cancel mid-sweep.
#[cfg(feature = "soapy")]
pub fn spawn_scan_live(
    job: ScanLiveJob,
    tx: Sender<Msg>,
    running: Arc<AtomicBool>,
    wake: impl Fn() + Send + 'static,
) {
    thread::spawn(move || {
        let send = |m: Msg| {
            let _ = tx.send(m);
            wake();
        };
        match run_scan_live(&job, &send, &running) {
            Ok(hits) => send(Msg::ScanDone(hits)),
            Err(e) => send(Msg::Error(format!("{e:#}"))),
        }
        send(Msg::Done);
    });
}

#[cfg(feature = "soapy")]
fn run_scan_live(
    job: &ScanLiveJob,
    send: &impl Fn(Msg),
    running: &AtomicBool,
) -> anyhow::Result<Vec<ScanHit>> {
    use tempest_source::sdr::{SoapyConfig, SoapySource};
    use tempest_source::IqSource;

    anyhow::ensure!(job.to > job.from, "scan: 'to' must be greater than 'from'");
    // Overlap tune windows (half the sample rate) so a leak lands well inside some window
    // and its reported center resolves a picture when tuned there.
    let step = if job.step > 1.0 {
        job.step
    } else {
        job.rate * 0.5
    };
    let mut cfg = SoapyConfig::new(job.device.clone(), job.rate, job.from);
    cfg.gain = job.gain;
    cfg.antenna = job.antenna.clone();
    cfg.bandwidth = job.bandwidth;
    cfg.bias_tee = job.bias_tee;
    send(Msg::ScanProgress("opening device...".into()));
    let mut src = SoapySource::open(&cfg)?;

    let det_opts = DetectOpts::default();
    let dwell_n = (job.dwell * job.rate) as usize;
    let settle = (job.rate * 0.1) as usize;
    let mut all: Vec<ScanHit> = Vec::new();
    let mut buf = vec![num_complex::Complex::<f32>::new(0.0, 0.0); 1 << 16];
    let mut center = job.from;
    while center <= job.to + 1.0 && running.load(Ordering::Relaxed) {
        src.set_frequency(center)?;
        let mut acc: Vec<num_complex::Complex<f32>> = Vec::with_capacity(dwell_n + (1 << 16));
        let mut skipped = 0usize;
        while acc.len() < dwell_n && running.load(Ordering::Relaxed) {
            let n = src.read(&mut buf)?;
            if n == 0 {
                continue;
            }
            let mut chunk = &buf[..n];
            if skipped < settle {
                let drop = (settle - skipped).min(n);
                skipped += drop;
                chunk = &chunk[drop..];
            }
            acc.extend_from_slice(chunk);
        }
        if acc.len() >= dwell_n {
            // Evaluate the whole captured window (how the image is actually viewed), so the
            // reported candidate is this tune center.
            match tempest_core::scan_center(&acc, job.rate, center, &det_opts, job.min_snr) {
                Some(hit) => {
                    send(Msg::ScanProgress(format!(
                        "{:.3} MHz: coherence {:.3}",
                        center / 1e6,
                        hit.coherence
                    )));
                    all.push(hit);
                }
                None => send(Msg::ScanProgress(format!(
                    "{:.3} MHz: no comb",
                    center / 1e6
                ))),
            }
        }
        center += step;
    }
    all.sort_by(|a, b| {
        b.coherence
            .partial_cmp(&a.coherence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(all)
}

/// Enumerate connected SoapySDR devices for the device picker: `(label, args)` pairs.
#[cfg(feature = "soapy")]
pub fn list_devices() -> Vec<(String, String)> {
    tempest_source::enumerate_devices()
        .into_iter()
        .map(|d| {
            let label = if d.label.is_empty() {
                d.driver.clone()
            } else {
                d.label.clone()
            };
            (label, d.args)
        })
        .collect()
}
