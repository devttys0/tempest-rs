//! tempest-gui: egui front end (milestone M3).
//!
//! Open a capture file, auto-detect timing (with manual overrides), and either
//! reconstruct a single averaged frame or run paced playback (a [`FramePlayer`] streaming
//! registered, EMA-blended frames at the detected frame rate). A diagnostics panel plots
//! the envelope spectrum with the detected line-rate comb marked. All heavy work runs off
//! the UI thread. The live SDR source and loop-driven sync tracking come later (PLAN.md).
//!
//! [`FramePlayer`]: tempest_core::FramePlayer

mod worker;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use eframe::egui;
use tempest_core::{
    profile, CaptureSettings, DetectedParams, Profile, ProfileStore, SampleFormat, ScanHit,
    SpectrumView,
};
use tempest_source::detect_file_settings;
use worker::{spawn, spawn_playback, ImageMsg, Job, Msg, SharedTunables, Tunables};

/// A timing override that tracks the detected value until the user takes it manual.
#[derive(Clone, Copy)]
struct Ovr {
    /// True once the user has set this field; then `val` overrides auto-detection.
    manual: bool,
    /// Current value: the detected value while `!manual`, else the user's value.
    val: f64,
}

impl Ovr {
    fn new() -> Self {
        Ovr {
            manual: false,
            val: 0.0,
        }
    }
    /// The override to send downstream: `None` means "use auto-detect".
    fn get(&self) -> Option<f64> {
        self.manual.then_some(self.val)
    }
    /// Keep tracking the detected value while the user has not taken the field manual.
    fn follow(&mut self, detected: f64) {
        if !self.manual {
            self.val = detected;
        }
    }
}

/// A text field with an automatic default that is always shown in the field. Until the
/// user edits it, the field displays (and keeps tracking) the automatic value and nothing
/// is sent downstream, so the automatic behaviour applies; once edited, the user's text is
/// used. Auto restores the automatic value.
#[derive(Clone)]
struct AutoText {
    /// What the field shows: the automatic value while `!manual`, else the user's text.
    text: String,
    /// The automatic (default) value, shown whenever the field is not manual.
    auto_val: String,
    manual: bool,
}

impl AutoText {
    fn new(auto_val: &str) -> Self {
        AutoText {
            text: auto_val.into(),
            auto_val: auto_val.into(),
            manual: false,
        }
    }
    /// A field that starts out manual with `text` (e.g. set from a profile or env var).
    #[cfg_attr(not(feature = "soapy"), allow(dead_code))]
    fn manual(&mut self, text: String) {
        self.text = text;
        self.manual = true;
    }
    /// Update the automatic value (shown immediately unless the user has taken it manual).
    fn set_auto(&mut self, v: String) {
        self.auto_val = v;
        if !self.manual {
            self.text = self.auto_val.clone();
        }
    }
    /// Return to the automatic value.
    fn reset(&mut self) {
        self.manual = false;
        self.text = self.auto_val.clone();
    }
    /// The user's value, or `None` to use the automatic behaviour. A manual "auto"/"AGC"
    /// (any case) or a blank field also means automatic.
    fn value(&self) -> Option<&str> {
        let t = self.text.trim();
        let is_auto =
            t.is_empty() || t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("agc");
        (self.manual && !is_auto).then_some(t)
    }
}

fn main() -> eframe::Result {
    // Optional convenience: `tempest-gui [FILE]` pre-fills the capture path.
    let initial_path = std::env::args().nth(1).unwrap_or_default();
    // Headless testing/demo: TEMPEST_AUTOPLAY=1 starts playback on the first frame.
    let autoplay = std::env::var("TEMPEST_AUTOPLAY").is_ok() && !initial_path.is_empty();

    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 760.0]),
        ..Default::default()
    };
    eframe::run_native(
        "tempest-rs",
        opts,
        Box::new(move |_cc| {
            let mut app = App::new();
            app.path = initial_path;
            app.autoplay = autoplay;
            // Headless live testing: TEMPEST_LIVE=1 auto-starts live playback, with the
            // tuning taken from TEMPEST_FREQ / TEMPEST_RATE / TEMPEST_ANTENNA / TEMPEST_BIAS.
            #[cfg(feature = "soapy")]
            if std::env::var("TEMPEST_LIVE").is_ok() {
                app.live_autostart = true;
                if let Ok(f) = std::env::var("TEMPEST_FREQ") {
                    app.live_freq = f;
                }
                if let Ok(r) = std::env::var("TEMPEST_RATE") {
                    app.live_rate = r;
                }
                if let Ok(a) = std::env::var("TEMPEST_ANTENNA") {
                    app.live_antenna.manual(a);
                }
                if std::env::var("TEMPEST_BIAS").is_ok() {
                    app.live_bias = true;
                }
                if let Ok(dir) = std::env::var("TEMPEST_RECORD") {
                    app.live_record = true;
                    app.live_record_dir = dir;
                }
            }
            Ok(Box::new(app))
        }),
    )
}

struct App {
    // Inputs
    path: String,
    /// The path the rate/format defaults were last derived from.
    path_checked: String,
    rate: AutoText,
    format: AutoText,
    start_s: String,
    seconds: String,
    frames: String,
    // Manual timing overrides (track the detected value until taken manual).
    line_rate_ov: Ovr,
    height_ov: Ovr,
    width_ov: Ovr,
    /// EMA persistence for paced playback.
    persistence: f32,
    /// Re-center the displayed image on its content each frame.
    auto_center: bool,
    /// De-shear the auto-detected line rate at stream start (removes the diagonal slant).
    auto_deshear: bool,
    /// Apply classical image enhancement (denoise + contrast + sharpen) to the display.
    enhance_image: bool,
    merge_rows: bool,
    /// Shared with the playback thread so override/slider edits apply live.
    tunables: SharedTunables,

    // State
    status: String,
    settings: Option<CaptureSettings>,
    detected: Option<DetectedParams>,
    spectrum: Option<SpectrumView>,
    /// Recent per-frame sync residuals (v, h) for the diagnostics plot.
    sync_hist: VecDeque<(f32, f32)>,
    texture: Option<egui::TextureHandle>,
    /// Last frame's raw grayscale pixels (w, h, bytes) for PNG snapshots.
    last_frame: Option<(u32, u32, Vec<u8>)>,
    busy: bool,
    /// True while the current worker session reads the live SDR (not the capture file).
    session_live: bool,
    /// Set while a playback thread runs; clearing it stops that thread.
    playing: Option<Arc<AtomicBool>>,
    /// Start playback automatically on the first frame (set from env for testing).
    autoplay: bool,
    rx: Option<Receiver<Msg>>,

    // Profiles
    profiles: ProfileStore,
    profiles_path: PathBuf,
    selected_profile: String,
    new_profile_name: String,

    // Live SoapySDR inputs (feature = "soapy").
    #[cfg(feature = "soapy")]
    live_device: String,
    #[cfg(feature = "soapy")]
    live_freq: String,
    #[cfg(feature = "soapy")]
    live_rate: String,
    #[cfg(feature = "soapy")]
    live_gain: AutoText,
    #[cfg(feature = "soapy")]
    live_antenna: AutoText,
    #[cfg(feature = "soapy")]
    live_bw: AutoText,
    #[cfg(feature = "soapy")]
    live_bias: bool,
    /// Enumerated devices: (label, args).
    #[cfg(feature = "soapy")]
    devices: Vec<(String, String)>,
    /// Auto-start live playback on the first frame (set from env for testing).
    #[cfg(feature = "soapy")]
    live_autostart: bool,
    /// Record live I/Q to disk while streaming.
    #[cfg(feature = "soapy")]
    live_record: bool,
    #[cfg(feature = "soapy")]
    live_record_dir: String,
    /// Step for the live frequency +/- nudge buttons.
    #[cfg(feature = "soapy")]
    live_step: String,
    /// Shared desired center frequency (f64 bits), set while live playback runs so the
    /// +/- buttons retune the SDR on the fly.
    #[cfg(feature = "soapy")]
    live_retune: Option<Arc<std::sync::atomic::AtomicU64>>,
    /// Shared flag to request an in-place timing re-detection while live (set by Tune).
    #[cfg(feature = "soapy")]
    live_redetect: Option<Arc<AtomicBool>>,

    // Scan (for combs across a band / frequency range).
    scan_channels: String,
    scan_min_snr: String,
    #[cfg(feature = "soapy")]
    scan_from: String,
    #[cfg(feature = "soapy")]
    scan_to: String,
    #[cfg(feature = "soapy")]
    scan_step: String,
    #[cfg(feature = "soapy")]
    scan_dwell: String,
    /// Latest ranked scan candidates.
    scan_results: Vec<ScanHit>,
    /// Progress line during a scan.
    scan_progress: String,
    /// Set while a scan thread runs; clearing it cancels that scan.
    scanning: Option<Arc<AtomicBool>>,
}

impl App {
    fn new() -> Self {
        App {
            path: String::new(),
            path_checked: String::new(),
            rate: AutoText::new(""),
            format: AutoText::new(""),
            start_s: "2".into(),
            seconds: "5".into(),
            frames: "150".into(),
            line_rate_ov: Ovr::new(),
            height_ov: Ovr::new(),
            width_ov: Ovr::new(),
            persistence: 0.85,
            auto_center: true,
            auto_deshear: true,
            enhance_image: false,
            merge_rows: false,
            tunables: Arc::new(Mutex::new(Tunables::default())),
            status: "Open a capture file and press Detect.".into(),
            settings: None,
            detected: None,
            spectrum: None,
            sync_hist: VecDeque::with_capacity(256),
            texture: None,
            last_frame: None,
            busy: false,
            session_live: false,
            playing: None,
            autoplay: false,
            rx: None,
            profiles: {
                let path = profile::default_path();
                ProfileStore::load_or_seed(&path).unwrap_or_else(|_| ProfileStore::seeded())
            },
            profiles_path: profile::default_path(),
            selected_profile: String::new(),
            new_profile_name: String::new(),
            #[cfg(feature = "soapy")]
            live_device: String::new(),
            #[cfg(feature = "soapy")]
            live_freq: "893e6".into(),
            #[cfg(feature = "soapy")]
            live_rate: "10e6".into(),
            #[cfg(feature = "soapy")]
            live_gain: AutoText::new("AGC"),
            #[cfg(feature = "soapy")]
            live_antenna: AutoText::new("auto"),
            #[cfg(feature = "soapy")]
            live_bw: AutoText::new("auto"),
            #[cfg(feature = "soapy")]
            live_bias: false,
            #[cfg(feature = "soapy")]
            devices: Vec::new(),
            #[cfg(feature = "soapy")]
            live_autostart: false,
            #[cfg(feature = "soapy")]
            live_record: false,
            #[cfg(feature = "soapy")]
            live_record_dir: ".".into(),
            #[cfg(feature = "soapy")]
            live_step: "1e6".into(),
            #[cfg(feature = "soapy")]
            live_retune: None,
            #[cfg(feature = "soapy")]
            live_redetect: None,
            scan_channels: "8".into(),
            scan_min_snr: "11".into(),
            #[cfg(feature = "soapy")]
            scan_from: "150e6".into(),
            #[cfg(feature = "soapy")]
            scan_to: "1500e6".into(),
            #[cfg(feature = "soapy")]
            scan_step: "5e6".into(), // half the default 10 MHz rate (50% window overlap)
            #[cfg(feature = "soapy")]
            scan_dwell: "0.5".into(),
            scan_results: Vec::new(),
            scan_progress: String::new(),
            scanning: None,
        }
    }

    fn make_job(&self, render: bool) -> Job {
        Job {
            file: PathBuf::from(self.path.trim()),
            rate: self.rate.value().and_then(parse_hz),
            format: self.format.value().map(str::to_string),
            start_s: self.start_s.parse().unwrap_or(2.0),
            seconds: self.seconds.parse().unwrap_or(5.0),
            render,
            line_rate: self.line_rate_ov.get(),
            height: self.height_ov.get().map(|v| v as u32),
            width: self.width_ov.get().map(|v| v as u32),
            frames: self.frames.trim().parse().unwrap_or(150),
            tune: self.tunables.clone(),
        }
    }

    /// Push the current overrides + sliders into the shared tunables so a running
    /// playback thread picks them up on its next frame.
    fn sync_tunables(&self) {
        if let Ok(mut t) = self.tunables.lock() {
            t.line_rate = self.line_rate_ov.get();
            t.height = self.height_ov.get().map(|v| v as u32);
            t.width = self.width_ov.get().map(|v| v as u32);
            t.persistence = self.persistence;
            t.center = self.auto_center;
            t.deshear = self.auto_deshear;
            t.enhance = self.enhance_image;
            t.merge_rows = self.merge_rows;
        }
    }

    fn start_job(&mut self, ctx: &egui::Context, render: bool) {
        if self.path.trim().is_empty() {
            self.status = "Set a capture file path first.".into();
            return;
        }
        self.stop_playback();
        self.sync_tunables();
        let job = self.make_job(render);
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = channel();
        self.rx = Some(rx);
        self.busy = true;
        self.session_live = false;
        self.status = "working...".into();
        let ctx2 = ctx.clone();
        spawn(job, tx, move || ctx2.request_repaint());
    }

    fn start_playback(&mut self, ctx: &egui::Context) {
        if self.path.trim().is_empty() {
            self.status = "Set a capture file path first.".into();
            return;
        }
        self.stop_playback();
        self.sync_tunables();
        self.sync_hist.clear();
        let job = self.make_job(true);
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = channel();
        self.rx = Some(rx);
        self.busy = true;
        self.session_live = false;
        let running = Arc::new(AtomicBool::new(true));
        self.playing = Some(running.clone());
        let ctx2 = ctx.clone();
        spawn_playback(job, tx, running, move || ctx2.request_repaint());
    }

    #[cfg(feature = "soapy")]
    fn refresh_devices(&mut self) {
        self.devices = worker::list_devices();
        if self.devices.is_empty() {
            self.status = "No SoapySDR devices found.".into();
        } else {
            if self.live_device.trim().is_empty() {
                self.live_device = self.devices[0].1.clone();
            }
            self.status = format!("Found {} device(s).", self.devices.len());
        }
    }

    #[cfg(feature = "soapy")]
    fn start_live_playback(&mut self, ctx: &egui::Context) {
        let freq = match parse_hz(&self.live_freq) {
            Some(f) => f,
            None => {
                self.status = "Set a valid live frequency (Hz) first.".into();
                return;
            }
        };
        let rate = parse_hz(&self.live_rate).unwrap_or(10e6);
        self.stop_playback();
        self.sync_hist.clear();
        self.sync_tunables();
        let job = worker::LiveJob {
            device: self.live_device.trim().to_string(),
            freq,
            rate,
            gain: self.live_gain.value().and_then(parse_hz),
            antenna: self.live_antenna.value().map(str::to_string),
            bandwidth: self.live_bw.value().and_then(parse_hz),
            bias_tee: self.live_bias,
            tune: self.tunables.clone(),
            record_dir: self
                .live_record
                .then(|| PathBuf::from(self.live_record_dir.trim())),
            retune: {
                let a = Arc::new(std::sync::atomic::AtomicU64::new(worker::freq_to_bits(
                    freq,
                )));
                self.live_retune = Some(a.clone());
                a
            },
            redetect: {
                let a = Arc::new(AtomicBool::new(false));
                self.live_redetect = Some(a.clone());
                a
            },
        };
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = channel();
        self.rx = Some(rx);
        self.busy = true;
        self.session_live = true;
        let running = Arc::new(AtomicBool::new(true));
        self.playing = Some(running.clone());
        let ctx2 = ctx.clone();
        worker::spawn_live_playback(job, tx, running, move || ctx2.request_repaint());
    }

    fn stop_playback(&mut self) {
        if let Some(flag) = self.playing.take() {
            flag.store(false, Ordering::Relaxed);
        }
        #[cfg(feature = "soapy")]
        {
            self.live_retune = None;
            self.live_redetect = None;
        }
    }

    /// Set the live frequency field, and retune the running SDR immediately if live.
    #[cfg(feature = "soapy")]
    fn set_live_freq(&mut self, hz: f64) {
        let hz = hz.max(0.0);
        self.live_freq = fmt_num(hz);
        if let Some(a) = &self.live_retune {
            a.store(worker::freq_to_bits(hz), Ordering::Relaxed);
            self.status = format!("retuned to {:.4} MHz", hz / 1e6);
        }
    }

    /// Nudge the live frequency by `delta` Hz (used by the +/- buttons).
    #[cfg(feature = "soapy")]
    fn nudge_live_freq(&mut self, delta: f64) {
        let cur = parse_hz(&self.live_freq).unwrap_or(0.0);
        self.set_live_freq(cur + delta);
    }

    fn is_scanning(&self) -> bool {
        self.scanning.is_some()
    }

    #[cfg(feature = "soapy")]
    fn stop_scan(&mut self) {
        if let Some(flag) = self.scanning.take() {
            flag.store(false, Ordering::Relaxed);
        }
    }

    /// Scan the currently-loaded capture file across its band (off-thread).
    fn start_scan_file(&mut self, ctx: &egui::Context) {
        if self.path.trim().is_empty() {
            self.status = "Open a capture file first.".into();
            return;
        }
        self.stop_playback();
        self.scan_results.clear();
        self.scan_progress = "starting...".into();
        let job = worker::ScanFileJob {
            file: PathBuf::from(self.path.trim()),
            rate: self.rate.value().and_then(parse_hz),
            format: self.format.value().map(str::to_string),
            start_s: self.start_s.trim().parse().unwrap_or(2.0),
            seconds: self.seconds.trim().parse().unwrap_or(4.0),
            channels: self.scan_channels.trim().parse().unwrap_or(8),
            min_snr: tempest_core::snr_ratio(self.scan_min_snr.trim().parse().unwrap_or(11.0)),
        };
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = channel();
        self.rx = Some(rx);
        self.busy = true;
        self.session_live = false;
        let running = Arc::new(AtomicBool::new(true));
        self.scanning = Some(running);
        let ctx2 = ctx.clone();
        worker::spawn_scan_file(job, tx, move || ctx2.request_repaint());
    }

    /// Sweep the SDR across the scan frequency range (off-thread).
    #[cfg(feature = "soapy")]
    fn start_scan_live(&mut self, ctx: &egui::Context) {
        let (Some(from), Some(to)) = (parse_hz(&self.scan_from), parse_hz(&self.scan_to)) else {
            self.status = "Set valid scan From/To frequencies (Hz).".into();
            return;
        };
        let rate = parse_hz(&self.live_rate).unwrap_or(10e6);
        self.stop_playback();
        self.scan_results.clear();
        self.scan_progress = "opening device...".into();
        let job = worker::ScanLiveJob {
            device: self.live_device.trim().to_string(),
            rate,
            gain: self.live_gain.value().and_then(parse_hz),
            antenna: self.live_antenna.value().map(str::to_string),
            bandwidth: self.live_bw.value().and_then(parse_hz),
            bias_tee: self.live_bias,
            from,
            to,
            step: parse_hz(&self.scan_step).unwrap_or(0.0),
            dwell: self.scan_dwell.trim().parse().unwrap_or(0.5),
            min_snr: tempest_core::snr_ratio(self.scan_min_snr.trim().parse().unwrap_or(11.0)),
        };
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = channel();
        self.rx = Some(rx);
        self.busy = true;
        self.session_live = true;
        let running = Arc::new(AtomicBool::new(true));
        self.scanning = Some(running.clone());
        let ctx2 = ctx.clone();
        worker::spawn_scan_live(job, tx, running, move || ctx2.request_repaint());
    }

    /// Scan panel: find video-leak combs in the loaded file or across a live frequency
    /// range, and tune to a candidate with one click.
    fn scan_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(8.0);
        ui.separator();
        egui::CollapsingHeader::new("Scan for leaks")
            .default_open(false)
            .show(ui, |ui| {
                let scanning = self.is_scanning();
                let busy = self.busy;
                egui::Grid::new("scan_common")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Sub-bands");
                        ui.text_edit_singleline(&mut self.scan_channels)
                            .on_hover_text(
                                "file scan only: split the capture into this many sub-bands \
                             (the live range scan evaluates each full tune window instead)",
                            );
                        ui.end_row();
                        ui.label("Min comb SNR (dB)");
                        ui.text_edit_singleline(&mut self.scan_min_snr)
                            .on_hover_text("default 11 dB; raise to report only stronger combs");
                        ui.end_row();
                    });

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!busy, egui::Button::new("Scan loaded file"))
                        .on_hover_text("scan the open capture across its bandwidth")
                        .clicked()
                    {
                        self.start_scan_file(ctx);
                    }
                });

                #[cfg(feature = "soapy")]
                {
                    ui.add_space(4.0);
                    ui.small("Live range (uses the Live SDR device/rate/gain settings):");
                    egui::Grid::new("scan_live").num_columns(2).show(ui, |ui| {
                        ui.label("From (Hz)");
                        ui.text_edit_singleline(&mut self.scan_from);
                        ui.end_row();
                        ui.label("To (Hz)");
                        ui.text_edit_singleline(&mut self.scan_to);
                        ui.end_row();
                        ui.label("Step (Hz)");
                        ui.text_edit_singleline(&mut self.scan_step)
                            .on_hover_text("blank = ~85% of the sample rate (slight overlap)");
                        ui.end_row();
                        ui.label("Dwell (s)");
                        ui.text_edit_singleline(&mut self.scan_dwell);
                        ui.end_row();
                    });
                    ui.horizontal(|ui| {
                        if scanning {
                            if ui.button("Stop scan").clicked() {
                                self.stop_scan();
                            }
                        } else if ui
                            .add_enabled(!busy, egui::Button::new("Scan range"))
                            .on_hover_text("retune the SDR across the range and rank candidates")
                            .clicked()
                        {
                            self.start_scan_live(ctx);
                        }
                    });
                }

                if scanning {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.small(&self.scan_progress);
                    });
                }

                if !self.scan_results.is_empty() {
                    ui.add_space(6.0);
                    ui.small("Candidates (click Tune to load one):");
                    let results = self.scan_results.clone();
                    egui::Grid::new("scan_hits")
                        .num_columns(5)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.small(egui::RichText::new("freq/off").strong());
                            ui.small(egui::RichText::new("line Hz").strong());
                            ui.small(egui::RichText::new("H").strong());
                            ui.small(egui::RichText::new("coher.").strong())
                                .on_hover_text(
                                    "content coherence (viewability): higher = more likely to \
                                     resolve a picture here",
                                );
                            ui.small("");
                            ui.end_row();
                            for (i, h) in results.iter().enumerate().take(12) {
                                let label = match h.freq_hz {
                                    Some(f) => format!("{:.3} MHz", f / 1e6),
                                    None => format!("{:+.0} kHz", h.offset_hz / 1e3),
                                };
                                ui.small(label);
                                ui.small(format!("{:.1}", h.line_rate));
                                ui.small(format!("{}", h.height));
                                ui.small(format!("{:.3}", h.coherence));
                                if ui
                                    .small_button("Tune")
                                    .on_hover_text("load this candidate's frequency and timing")
                                    .clicked()
                                {
                                    self.tune_to_hit(i);
                                }
                                ui.end_row();
                            }
                        });
                }
            });
    }

    /// Load a scan candidate. For a live candidate (known RF center), retune the SDR to it and
    /// re-detect fresh timing there — restarting playback if it is already running, so clicking
    /// through candidates "just works" without a manual Stop/Start. For a file candidate (only
    /// a sub-band offset), seed the timing overrides.
    fn tune_to_hit(&mut self, idx: usize) {
        let Some(h) = self.scan_results.get(idx).cloned() else {
            return;
        };
        #[cfg(feature = "soapy")]
        if let Some(f) = h.freq_hz {
            // Let a fresh detection drive the geometry at the new center, rather than pinning
            // the scan's coarse per-step estimate.
            self.line_rate_ov = Ovr::new();
            self.height_ov = Ovr::new();
            self.set_live_freq(f); // updates the field and retunes the SDR in place if live
            if self.is_playing() {
                // Ask the running session to re-detect timing at the new center, so clicking
                // through candidates needs no manual Stop/Start.
                if let Some(rd) = &self.live_redetect {
                    rd.store(true, Ordering::Relaxed);
                }
                self.status = format!("retuning to {:.4} MHz and auto-detecting...", f / 1e6);
            } else {
                self.status = format!("loaded {:.4} MHz; press Go live.", f / 1e6);
            }
            return;
        }
        // File candidate: no absolute center to tune to, so apply its timing directly.
        self.line_rate_ov = Ovr {
            manual: true,
            val: h.line_rate,
        };
        self.height_ov = Ovr {
            manual: true,
            // Clamp to the display limit: a sub-band harmonic can report an absurd height.
            val: (h.height as f64).min(8192.0),
        };
        self.status = format!("loaded timing: line {:.1} Hz, H {}.", h.line_rate, h.height);
    }

    /// Fill the UI fields from a profile (only the fields the profile sets).
    fn apply_profile(&mut self, p: &Profile) {
        if let Some(v) = p.line_rate {
            self.line_rate_ov = Ovr {
                manual: true,
                val: v,
            };
        }
        if let Some(v) = p.height {
            self.height_ov = Ovr {
                manual: true,
                val: v as f64,
            };
        }
        if let Some(v) = p.width {
            self.width_ov = Ovr {
                manual: true,
                val: v as f64,
            };
        }
        if let Some(v) = p.persistence {
            self.persistence = v;
        }
        #[cfg(feature = "soapy")]
        {
            if let Some(v) = p.center_freq {
                self.live_freq = fmt_num(v);
            }
            if let Some(v) = p.sample_rate {
                self.live_rate = fmt_num(v);
            }
            match p.gain {
                Some(g) => self.live_gain.manual(fmt_num(g)),
                None => self.live_gain.reset(),
            }
            match &p.antenna {
                Some(a) => self.live_antenna.manual(a.clone()),
                None => self.live_antenna.reset(),
            }
            match p.bandwidth {
                Some(b) => self.live_bw.manual(fmt_num(b)),
                None => self.live_bw.reset(),
            }
            self.live_bias = p.bias_tee;
            if let Some(d) = &p.device {
                self.live_device = d.clone();
            }
        }
    }

    /// Build a profile from the current UI fields.
    fn build_profile(&self, name: String) -> Profile {
        let mut p = Profile::named(name);
        p.line_rate = self.line_rate_ov.get();
        p.height = self.height_ov.get().map(|v| v as u32);
        p.width = self.width_ov.get().map(|v| v as u32);
        p.persistence = Some(self.persistence);
        #[cfg(feature = "soapy")]
        {
            p.center_freq = parse_hz(&self.live_freq);
            p.sample_rate = parse_hz(&self.live_rate);
            p.gain = self.live_gain.value().and_then(parse_hz);
            p.antenna = self.live_antenna.value().map(str::to_string);
            p.bandwidth = self.live_bw.value().and_then(parse_hz);
            p.bias_tee = self.live_bias;
            p.device = non_empty(&self.live_device);
        }
        p
    }

    fn save_profiles(&mut self) {
        match self.profiles.save(&self.profiles_path) {
            Ok(()) => self.status = format!("saved profiles to {}", self.profiles_path.display()),
            Err(e) => self.status = format!("error saving profiles: {e}"),
        }
    }

    /// Profiles section: pick + load, save current fields as a named profile, delete.
    fn profile_controls(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.separator();
        egui::CollapsingHeader::new("Profiles")
            .default_open(false)
            .show(ui, |ui| {
                let names: Vec<String> = self
                    .profiles
                    .names()
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("prof")
                        .width(200.0)
                        .selected_text(if self.selected_profile.is_empty() {
                            "(select profile)"
                        } else {
                            self.selected_profile.as_str()
                        })
                        .show_ui(ui, |ui| {
                            for n in &names {
                                ui.selectable_value(&mut self.selected_profile, n.clone(), n);
                            }
                        });
                });
                ui.horizontal(|ui| {
                    let has_sel = !self.selected_profile.is_empty();
                    if ui.add_enabled(has_sel, egui::Button::new("Load")).clicked() {
                        if let Some(p) = self.profiles.get(&self.selected_profile).cloned() {
                            self.apply_profile(&p);
                            self.new_profile_name = p.name.clone();
                            self.status = format!("loaded profile \"{}\"", p.name);
                        }
                    }
                    if ui
                        .add_enabled(has_sel, egui::Button::new("Delete"))
                        .clicked()
                    {
                        let name = self.selected_profile.clone();
                        if self.profiles.remove(&name) {
                            self.selected_profile.clear();
                            self.save_profiles();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Name");
                    ui.text_edit_singleline(&mut self.new_profile_name);
                });
                if ui
                    .add_enabled(
                        !self.new_profile_name.trim().is_empty(),
                        egui::Button::new("Save current as profile"),
                    )
                    .on_hover_text("store the current fields under this name")
                    .clicked()
                {
                    let name = self.new_profile_name.trim().to_string();
                    let p = self.build_profile(name.clone());
                    self.profiles.upsert(p);
                    self.selected_profile = name;
                    self.save_profiles();
                }
            });
    }

    fn is_playing(&self) -> bool {
        self.playing
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn drain(&mut self, ctx: &egui::Context) {
        let mut image: Option<ImageMsg> = None;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    Msg::Status(s) => self.status = s,
                    Msg::Settings(s) => {
                        // A file's settings are its rate/format defaults: show them (a live
                        // session's settings describe the SDR, not the capture file).
                        if !self.session_live {
                            self.rate.set_auto(fmt_num(s.sample_rate));
                            self.format.set_auto(format_name(s.format).into());
                        }
                        self.settings = Some(s);
                    }
                    Msg::Detected(d) => {
                        // Seed the override fields so the user sees the detected values
                        // and can nudge them (until taken manual, they keep tracking).
                        self.line_rate_ov.follow(d.line_rate);
                        self.height_ov.follow(d.height as f64);
                        self.width_ov
                            .follow(tempest_core::default_width(d.line_rate) as f64);
                        self.detected = Some(d);
                    }
                    Msg::Spectrum(sv) => self.spectrum = Some(sv),
                    Msg::Image(im) => image = Some(im),
                    Msg::ScanProgress(s) => self.scan_progress = s,
                    Msg::ScanDone(hits) => {
                        self.status = format!("scan done: {} candidate(s)", hits.len());
                        self.scan_results = hits;
                    }
                    #[cfg(feature = "soapy")]
                    Msg::LiveDevice { antenna, bandwidth } => {
                        // Show what the driver chose in fields left on Auto.
                        if let Some(a) = antenna {
                            self.live_antenna.set_auto(a);
                        }
                        if let Some(b) = bandwidth {
                            self.live_bw.set_auto(fmt_num(b));
                        }
                    }
                    #[cfg(not(feature = "soapy"))]
                    Msg::LiveDevice { .. } => {}
                    Msg::Error(e) => self.status = format!("error: {e}"),
                    Msg::Done => {
                        self.busy = false;
                        self.playing = None;
                        self.scanning = None;
                    }
                }
            }
        }
        if let Some(im) = image {
            if self.is_playing() {
                if self.sync_hist.len() >= 240 {
                    self.sync_hist.pop_front();
                }
                self.sync_hist.push_back((im.sync_v, im.sync_h));
            }
            // Cap the uploaded texture to the GPU limit: a bad timing override can make the
            // raster taller/wider than wgpu's max texture dimension (8192), which would panic
            // on upload. Crop for display; keep the full-resolution frame for snapshots.
            const MAX_TEX: usize = 8192;
            let (fw, fh) = (im.width as usize, im.height as usize);
            let (cw, ch) = (fw.min(MAX_TEX), fh.min(MAX_TEX));
            let color = if cw == fw && ch == fh {
                let rgba: Vec<u8> = im.pixels.iter().flat_map(|&g| [g, g, g, 255]).collect();
                egui::ColorImage::from_rgba_unmultiplied([fw, fh], &rgba)
            } else {
                let mut rgba = Vec::with_capacity(cw * ch * 4);
                for y in 0..ch {
                    for &g in &im.pixels[y * fw..y * fw + cw] {
                        rgba.extend_from_slice(&[g, g, g, 255]);
                    }
                }
                self.status = format!("frame {fw}x{fh} exceeds the {MAX_TEX}px display limit; showing a {cw}x{ch} crop (check the height override)");
                egui::ColorImage::from_rgba_unmultiplied([cw, ch], &rgba)
            };
            self.texture = Some(ctx.load_texture("frame", color, egui::TextureOptions::LINEAR));
            self.last_frame = Some((im.width, im.height, im.pixels));
        }
    }

    /// Save the last displayed frame as a timestamped grayscale PNG in the working dir.
    fn save_snapshot(&mut self) {
        let Some((w, h, pixels)) = &self.last_frame else {
            self.status = "No frame to snapshot yet.".into();
            return;
        };
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let name = format!("tempest_snapshot_{secs}.png");
        match image::GrayImage::from_raw(*w, *h, pixels.clone()) {
            Some(img) => match img.save(&name) {
                Ok(()) => self.status = format!("saved snapshot {name}"),
                Err(e) => self.status = format!("error saving snapshot: {e}"),
            },
            None => self.status = "snapshot: frame buffer size mismatch".into(),
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("tempest-rs");
        ui.add_space(6.0);

        // --- Controls that apply to every source (capture file or live SDR). ---
        self.global_controls(ui);

        self.file_controls(ui, ctx);

        #[cfg(feature = "soapy")]
        self.live_controls(ui, ctx);

        self.scan_controls(ui, ctx);

        self.profile_controls(ui);

        if let Some(s) = &self.settings {
            ui.add_space(10.0);
            ui.separator();
            ui.label(egui::RichText::new("Capture").strong());
            ui.label(format!("rate: {:.4} MHz", s.sample_rate / 1e6));
            ui.label(format!("format: {:?}", s.format));
            if let Some(fc) = s.center_freq {
                ui.label(format!("center: {:.4} MHz", fc / 1e6));
            }
        }

        if let Some(d) = &self.detected {
            ui.add_space(10.0);
            ui.separator();
            ui.label(egui::RichText::new("Detected").strong());
            ui.label(format!("line rate: {:.3} Hz", d.line_rate));
            ui.label(format!("fps: {:.5}", d.frame_rate));
            ui.label(format!("height: {}", d.height));
            ui.label(format!("disp width: {}", d.disp_width));
            ui.label(format!(
                "comb SNR: {:.1} dB",
                tempest_core::snr_db(d.comb_snr)
            ));
            if !d.alternates.is_empty() {
                ui.small("alternates (if image looks doubled):");
                for c in &d.alternates {
                    ui.small(format!("  height {} ({:.2} Hz)", c.height, c.line_rate));
                }
            }
        }
    }

    /// Display, playback and timing controls shared by every source, kept at the top of
    /// the sidebar so they are reachable whichever input is in use.
    fn global_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Display Settings").strong());
        ui.checkbox(&mut self.auto_center, "Auto-center image")
            .on_hover_text(
                "keep the recovered image centered on its content as it drifts (also \
                 centers the Reconstruct image)",
            );
        ui.checkbox(&mut self.auto_deshear, "Auto de-slant (line rate)")
            .on_hover_text(
                "at stream start, refine the detected line rate to remove the diagonal \
                 slant from a slightly-off rate (ignored when line rate is overridden)",
            );
        ui.checkbox(&mut self.enhance_image, "Enhance image")
            .on_hover_text(
                "classical edge-preserving denoise + contrast stretch; tuned for noisy \
                 live frames; display-only, cannot invent detail",
            );
        ui.checkbox(&mut self.merge_rows, "Merge row pairs")
            .on_hover_text(
                "average each line with the next; removes fine horizontal stripes from \
                 sources that emit alternate lines differently, at a little vertical \
                 resolution; display-only",
            );
        ui.horizontal(|ui| {
            ui.label("Persistence");
            ui.add(egui::Slider::new(&mut self.persistence, 0.0..=0.98));
        });
        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.last_frame.is_some(), egui::Button::new("Save PNG"))
                .on_hover_text("save the current frame as a grayscale PNG in the working directory")
                .clicked()
            {
                self.save_snapshot();
            }
            if self.is_playing() && ui.button("Stop").clicked() {
                self.stop_playback();
            }
        });

        ui.add_space(8.0);
        ui.label(egui::RichText::new("Timing Overrides").strong());
        ui.small(
            "Drag a value or use +/- to adjust live. \"auto\" follows detection; \
             Reset returns an edited value to it.",
        );
        let det = self.detected.clone();
        egui::Grid::new("timing_overrides")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                ovr_row(
                    ui,
                    "Line rate (Hz)",
                    &mut self.line_rate_ov,
                    det.as_ref().map(|d| d.line_rate),
                    0.05,
                    &[-1.0, -0.1, 0.1, 1.0],
                    3,
                );
                ovr_row(
                    ui,
                    "Real height",
                    &mut self.height_ov,
                    det.as_ref().map(|d| d.height as f64),
                    1.0,
                    &[-1.0, 1.0],
                    0,
                );
                ovr_row(
                    ui,
                    "Disp width",
                    &mut self.width_ov,
                    None,
                    2.0,
                    &[-10.0, 10.0],
                    0,
                );
            });
    }

    /// Re-derive the sample rate / format defaults from the capture file's name or header
    /// (shown in those fields unless the user has set them).
    fn refresh_file_defaults(&mut self) {
        self.path_checked = self.path.clone();
        let path = self.path.trim();
        let found = if path.is_empty() {
            None
        } else {
            detect_file_settings(std::path::Path::new(path))
                .ok()
                .flatten()
        };
        match found {
            Some(s) => {
                self.rate.set_auto(fmt_num(s.sample_rate));
                self.format.set_auto(format_name(s.format).into());
            }
            None => {
                self.rate.set_auto(String::new());
                self.format.set_auto(String::new());
            }
        }
    }

    /// Capture-file inputs and actions (Detect / Reconstruct / Play), grouped the way the
    /// Live SDR section groups the live inputs.
    fn file_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.path != self.path_checked {
            self.refresh_file_defaults();
        }
        ui.add_space(8.0);
        ui.separator();
        egui::CollapsingHeader::new("Capture file")
            .default_open(true)
            .show(ui, |ui| {
                egui::Grid::new("io").num_columns(2).show(ui, |ui| {
                    ui.label("Capture file");
                    ui.add(egui::TextEdit::singleline(&mut self.path).desired_width(170.0))
                        .on_hover_text(self.path.clone());
                    ui.end_row();
                    let unknown = "from the gqrx file name or WAV header; required (no \
                                   default) for a headerless capture";
                    auto_text_row(ui, "Sample rate (Hz)", &mut self.rate, unknown);
                    auto_text_row(
                        ui,
                        "Format",
                        &mut self.format,
                        &format!("f32, i16, u16, i8 or u8: {unknown}"),
                    );
                    for (label, field) in [
                        ("Start (s)", &mut self.start_s),
                        ("Window (s)", &mut self.seconds),
                        ("Max frames", &mut self.frames),
                    ] {
                        ui.label(label);
                        ui.add(egui::TextEdit::singleline(field).desired_width(105.0));
                        ui.end_row();
                    }
                });

                ui.add_space(4.0);
                let playing = self.is_playing();
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!self.busy, |ui| {
                        if ui.button("Detect").clicked() {
                            self.start_job(ctx, false);
                        }
                        if ui.button("Reconstruct").clicked() {
                            self.start_job(ctx, true);
                        }
                    });
                    if playing && !self.session_live {
                        if ui.button("Stop").clicked() {
                            self.stop_playback();
                        }
                        ui.spinner();
                        ui.label("playing");
                    } else if ui
                        .add_enabled(!self.busy, egui::Button::new("Play"))
                        .on_hover_text("paced playback with persistence + per-frame registration")
                        .clicked()
                    {
                        self.start_playback(ctx);
                    }
                    if self.busy && !playing {
                        ui.spinner();
                    }
                });
            });
    }

    /// Live SoapySDR controls (device picker + tuning), shown only with the `soapy`
    /// feature. Streams straight into the same FramePlayer/diagnostics path as files.
    #[cfg(feature = "soapy")]
    fn live_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(8.0);
        ui.separator();
        egui::CollapsingHeader::new("Live SDR")
            .default_open(true)
            .show(ui, |ui| {
                let playing = self.is_playing();
                ui.horizontal(|ui| {
                    if ui.button("Refresh devices").clicked() {
                        self.refresh_devices();
                    }
                });
                if !self.devices.is_empty() {
                    let current = self.live_device.clone();
                    egui::ComboBox::from_id_salt("dev")
                        .width(260.0)
                        .selected_text(
                            self.devices
                                .iter()
                                .find(|(_, a)| *a == current)
                                .map(|(l, _)| l.as_str())
                                .unwrap_or("(select device)"),
                        )
                        .show_ui(ui, |ui| {
                            for (label, args) in &self.devices {
                                ui.selectable_value(&mut self.live_device, args.clone(), label);
                            }
                        });
                }
                egui::Grid::new("live_io").num_columns(2).show(ui, |ui| {
                    ui.label("Frequency (Hz)");
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.live_freq).desired_width(120.0),
                        );
                        // Enter in the field retunes to the typed value while live.
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            if let Some(f) = parse_hz(&self.live_freq) {
                                self.set_live_freq(f);
                            }
                        }
                        let step = parse_hz(&self.live_step).unwrap_or(1e6);
                        if ui
                            .button("–")
                            .on_hover_text("tune down by the step (live)")
                            .clicked()
                        {
                            self.nudge_live_freq(-step);
                        }
                        if ui
                            .button("+")
                            .on_hover_text("tune up by the step (live)")
                            .clicked()
                        {
                            self.nudge_live_freq(step);
                        }
                    });
                    ui.end_row();
                    ui.label("Step (Hz)");
                    ui.text_edit_singleline(&mut self.live_step)
                        .on_hover_text("increment for the +/- buttons, e.g. 1e6 = 1 MHz");
                    ui.end_row();
                    ui.label("Sample rate (Hz)");
                    ui.text_edit_singleline(&mut self.live_rate);
                    ui.end_row();
                    auto_text_row(
                        ui,
                        "Gain (dB)",
                        &mut self.live_gain,
                        "AGC = hardware automatic gain control; type a value in dB for \
                         manual gain",
                    );
                    auto_text_row(
                        ui,
                        "Antenna",
                        &mut self.live_antenna,
                        "driver-specific, e.g. \"Antenna B\"; auto = the driver's default \
                         (shown here once the device is open)",
                    );
                    auto_text_row(
                        ui,
                        "Bandwidth (Hz)",
                        &mut self.live_bw,
                        "auto = the driver's default analog bandwidth (shown here once the \
                         device is open)",
                    );
                });
                ui.checkbox(&mut self.live_bias, "Bias-tee (biasT_ctrl)");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.live_record, "Record raw I/Q")
                        .on_hover_text("write the live stream to a GQRX-named .raw file");
                    if self.live_record {
                        ui.text_edit_singleline(&mut self.live_record_dir);
                    }
                });
                ui.horizontal(|ui| {
                    if playing {
                        if ui.button("Stop live").clicked() {
                            self.stop_playback();
                        }
                    } else if ui
                        .add_enabled(!self.busy, egui::Button::new("Go live"))
                        .on_hover_text("open the SDR and stream into the frame player")
                        .clicked()
                    {
                        self.start_live_playback(ctx);
                    }
                });
            });
    }

    /// Diagnostics: envelope spectrum with a marker on the chosen line rate (and its
    /// half/double harmonics) so the detected comb is visible.
    fn draw_spectrum(&self, ui: &mut egui::Ui, sv: &SpectrumView) {
        ui.small("Envelope spectrum (dB above noise floor) - red = line rate");
        let desired = egui::vec2(ui.available_width(), 120.0);
        let (resp, painter) = ui.allocate_painter(desired, egui::Sense::hover());
        let rect = resp.rect;
        painter.rect_filled(rect, 2.0, egui::Color32::from_gray(16));

        let n = sv.mags_db.len();
        if n < 2 || sv.max_hz <= 0.0 {
            return;
        }
        let maxdb = sv.mags_db.iter().copied().fold(10.0f32, f32::max);
        let pts: Vec<egui::Pos2> = (0..n)
            .map(|i| {
                let x = rect.left() + rect.width() * i as f32 / (n - 1) as f32;
                let v = (sv.mags_db[i].max(0.0) / maxdb).clamp(0.0, 1.0);
                let y = rect.bottom() - v * rect.height();
                egui::pos2(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(
            pts,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(120, 220, 140)),
        ));

        if sv.line_rate_hz > 0.0 {
            for (mult, color) in [
                (0.5, egui::Color32::from_gray(90)),
                (1.0, egui::Color32::from_rgb(230, 80, 80)),
                (2.0, egui::Color32::from_gray(90)),
            ] {
                let f = sv.line_rate_hz * mult;
                if f <= sv.max_hz {
                    let x = rect.left() + rect.width() * (f / sv.max_hz) as f32;
                    painter.line_segment(
                        [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                        egui::Stroke::new(1.0, color),
                    );
                }
            }
            painter.text(
                rect.left_top() + egui::vec2(4.0, 2.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "line {:.0} Hz | span 0..{:.0} kHz",
                    sv.line_rate_hz,
                    sv.max_hz / 1e3
                ),
                egui::FontId::monospace(11.0),
                egui::Color32::from_gray(180),
            );
        }
    }

    /// Diagnostics: per-frame sync-tracking residual over time (vertical = green,
    /// horizontal = cyan). Flat near the zero line means the loops are locked.
    fn draw_sync(&self, ui: &mut egui::Ui) {
        ui.small("Sync error over time (rows/cols from lock) - green V, cyan H");
        let desired = egui::vec2(ui.available_width(), 56.0);
        let (resp, painter) = ui.allocate_painter(desired, egui::Sense::hover());
        let rect = resp.rect;
        painter.rect_filled(rect, 2.0, egui::Color32::from_gray(16));
        let n = self.sync_hist.len();
        if n < 2 {
            return;
        }
        // Symmetric vertical scale from the data (at least +/-1).
        let scale = self
            .sync_hist
            .iter()
            .map(|(v, h)| v.abs().max(h.abs()))
            .fold(1.0f32, f32::max);
        let mid = rect.center().y;
        painter.line_segment(
            [egui::pos2(rect.left(), mid), egui::pos2(rect.right(), mid)],
            egui::Stroke::new(1.0, egui::Color32::from_gray(70)),
        );
        let series = |sel: fn(&(f32, f32)) -> f32, color: egui::Color32| {
            let pts: Vec<egui::Pos2> = self
                .sync_hist
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let x = rect.left() + rect.width() * i as f32 / (n - 1) as f32;
                    let y = mid - (sel(p) / scale) * (rect.height() * 0.45);
                    egui::pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.0, color)));
        };
        series(|p| p.0, egui::Color32::from_rgb(120, 220, 140));
        series(|p| p.1, egui::Color32::from_rgb(110, 200, 230));
        painter.text(
            rect.left_top() + egui::vec2(4.0, 2.0),
            egui::Align2::LEFT_TOP,
            format!("+/-{scale:.1}"),
            egui::FontId::monospace(11.0),
            egui::Color32::from_gray(180),
        );
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain(&ctx);

        if self.autoplay {
            self.autoplay = false;
            self.start_playback(&ctx);
        }

        #[cfg(feature = "soapy")]
        if self.live_autostart {
            self.live_autostart = false;
            self.start_live_playback(&ctx);
        }

        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(340.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui, &ctx));
            });

        // Keep the shared tunables in step with the controls so a running playback
        // thread sees override/slider edits on its next frame.
        self.sync_tunables();

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Status:");
                ui.label(&self.status);
            });
        });

        if let Some(sv) = &self.spectrum {
            let show_sync = !self.sync_hist.is_empty();
            egui::Panel::bottom("diagnostics")
                .resizable(false)
                .exact_size(if show_sync { 235.0 } else { 150.0 })
                .show(ui, |ui| {
                    self.draw_spectrum(ui, sv);
                    if show_sync {
                        ui.add_space(4.0);
                        self.draw_sync(ui);
                    }
                });
        }

        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(tex) = &self.texture {
                let avail = ui.available_size();
                ui.add(
                    egui::Image::new(tex)
                        .maintain_aspect_ratio(true)
                        .max_width(avail.x)
                        .max_height(avail.y),
                );
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("No frame yet - press Reconstruct.");
                });
            }
        });
    }
}

#[cfg_attr(not(feature = "soapy"), allow(dead_code))]
fn non_empty(s: &str) -> Option<String> {
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// A grid row for an [`AutoText`] field: label, the field (showing the automatic value
/// until edited), and an Auto button that restores it.
fn auto_text_row(ui: &mut egui::Ui, label: &str, field: &mut AutoText, hover: &str) {
    ui.label(label);
    ui.horizontal(|ui| {
        let resp = ui
            .add(egui::TextEdit::singleline(&mut field.text).desired_width(105.0))
            .on_hover_text(hover);
        if resp.changed() {
            field.manual = true;
        }
        if ui
            .add_enabled(field.manual, egui::Button::new("Auto").small())
            .on_hover_text("go back to the automatic value")
            .clicked()
        {
            field.reset();
        }
    });
    ui.end_row();
}

/// The short name a sample format is typed as in the Format field.
fn format_name(f: SampleFormat) -> &'static str {
    match f {
        SampleFormat::F32 => "f32",
        SampleFormat::I16 => "i16",
        SampleFormat::U16 => "u16",
        SampleFormat::I8 => "i8",
        SampleFormat::U8 => "u8",
    }
}

/// One override row: a draggable value with +/- nudges, an Auto button that re-follows
/// the detector, and the detected value shown when the field is manual.
fn ovr_row(
    ui: &mut egui::Ui,
    label: &str,
    ov: &mut Ovr,
    detected: Option<f64>,
    speed: f64,
    nudges: &[f64],
    decimals: usize,
) {
    // One grid row: label | value + nudges (never wraps). While the value follows
    // detection the field itself says "auto" (before anything is detected) or shows the
    // detected value; only once it has been edited does a second row offer Reset, next to
    // the detected value it would return to. (A permanent "Auto" button beside an "auto"
    // field was redundant and made the line-rate row wrap.)
    ui.label(label);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        // Until something is detected or entered, the value means "auto-detect": say so
        // rather than showing a meaningless 0.
        let undetected = !ov.manual && ov.val == 0.0;
        let dv = egui::DragValue::new(&mut ov.val)
            .speed(speed)
            .max_decimals(decimals)
            .custom_formatter(move |v, _| {
                if undetected {
                    "auto".into()
                } else {
                    format!("{v:.decimals$}")
                }
            });
        if ui.add(dv).changed() {
            ov.manual = true;
        }
        for &n in nudges {
            let sign = if n >= 0.0 { "+" } else { "" };
            if ui.small_button(format!("{sign}{}", fmt_num(n))).clicked() {
                ov.val = (ov.val + n).max(0.0);
                ov.manual = true;
            }
        }
    });
    ui.end_row();
    if ov.manual {
        ui.label("");
        ui.horizontal(|ui| {
            if ui
                .small_button("Reset")
                .on_hover_text("drop the override and follow detection again")
                .clicked()
            {
                ov.manual = false;
            }
            match detected {
                Some(d) => ui.small(format!("detected: {d:.decimals$}")),
                None => ui.small("auto"),
            };
        });
        ui.end_row();
    }
}

/// Format a number for a text field: whole values without a decimal point (so
/// `893000000.0` shows as `893000000`), otherwise a compact decimal.
fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// Parse a frequency that may use scientific notation like `10e6`.
fn parse_hz(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        t.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_text_sends_nothing_until_edited() {
        let mut f = AutoText::new("AGC");
        assert_eq!(f.text, "AGC");
        assert_eq!(
            f.value(),
            None,
            "the shown default must not be sent as a value"
        );
        // A new automatic value (e.g. from the file or the driver) is shown, still unsent.
        f.set_auto("Antenna A".into());
        assert_eq!((f.text.as_str(), f.value()), ("Antenna A", None));
        // Once the user types, their value is used and later auto updates do not clobber it.
        f.text = "40".into();
        f.manual = true;
        f.set_auto("Antenna B".into());
        assert_eq!(f.value(), Some("40"));
        // Auto restores the latest automatic value.
        f.reset();
        assert_eq!((f.text.as_str(), f.value()), ("Antenna B", None));
    }

    #[test]
    fn auto_text_treats_typed_auto_or_blank_as_automatic() {
        for typed in ["auto", "AUTO", "agc", "  ", ""] {
            let mut f = AutoText::new("x");
            f.manual(typed.into());
            assert_eq!(f.value(), None, "{typed:?}");
        }
    }

    #[test]
    fn format_names_round_trip_through_the_parser() {
        for f in [
            SampleFormat::F32,
            SampleFormat::I16,
            SampleFormat::U16,
            SampleFormat::I8,
            SampleFormat::U8,
        ] {
            assert_eq!(SampleFormat::parse(format_name(f)), Some(f));
        }
    }
}
