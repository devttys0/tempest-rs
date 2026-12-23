//! Headless front end for tempest-rs.
//!
//! `tempest detect <file>` auto-detects capture settings and display timing and prints
//! the values to type into a TempestSDR-style UI, plus a RawFile parameter string.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use tempest_core::{
    center_on_content, detect, profile, reconstruct, refine_line_rate, scan_iq, CaptureSettings,
    DetectOpts, ProfileStore, RasterParams, SampleFormat, ScanHit, ScanOpts,
};
use tempest_source::{settings::detect_file_settings, FileSource};

#[derive(Parser)]
#[command(
    name = "tempest",
    version,
    about = "TEMPEST video-recovery toolkit (headless)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Detect capture settings and display timing from a capture file.
    Detect(DetectArgs),
    /// Reconstruct an averaged grayscale frame from a capture and save it as PNG.
    Render(RenderArgs),
    /// Scan a capture file (across its band) or a live frequency range for video-leak
    /// combs and rank candidate frequencies to capture from.
    Scan(ScanArgs),
    /// List saved capture/tuning profiles (and the profiles file path).
    Profiles,
    /// List connected SoapySDR devices.
    #[cfg(feature = "soapy")]
    Devices,
    /// Record live I/Q from a SoapySDR device to a GQRX-format .raw file.
    #[cfg(feature = "soapy")]
    Capture(CaptureArgs),
}

#[derive(Parser)]
struct RenderArgs {
    /// Capture file (GQRX .raw, WAV, or headerless .cs16/.iq with --rate/--format).
    file: PathBuf,
    /// Output PNG path.
    #[arg(short, long, default_value = "tempest_frame.png")]
    out: PathBuf,
    #[arg(long)]
    rate: Option<f64>,
    #[arg(long)]
    format: Option<String>,
    /// Analysis window start offset, seconds.
    #[arg(long, default_value_t = 2.0)]
    start: f64,
    /// Capture window length to reconstruct from, seconds.
    #[arg(long, default_value_t = 6.0)]
    seconds: f64,
    /// Max frames to average.
    #[arg(long, default_value_t = 240)]
    frames: usize,
    /// Override detected line rate (Hz).
    #[arg(long)]
    line_rate: Option<f64>,
    /// Override detected total line count.
    #[arg(long)]
    height: Option<u32>,
    /// Output pixel width (default: 70e6 / line rate, independent of the sample rate).
    #[arg(long)]
    width: Option<u32>,
    /// Opt-in half-split line-rate refinement search around the detected value.
    /// Off by default: the comb-measured line rate is already accurate, and image focus
    /// cannot disambiguate a (consistently) sheared image from a correct one.
    #[arg(long)]
    refine: bool,
    /// De-shear: find the line rate that removes raster slant (maximizes within-frame
    /// vertical-structure focus). Fixes the diagonal "slant" from a slightly-off rate.
    #[arg(long)]
    deshear: bool,
    /// Apply classical image enhancement (edge-preserving denoise + contrast) to the output.
    #[arg(long)]
    enhance: bool,
    /// Average each pair of adjacent rows: removes the fine horizontal stripes from sources
    /// that emit alternate scan lines differently, at a little vertical resolution.
    #[arg(long)]
    merge_rows: bool,
    /// Keep the raw fold instead of centering the image on its content. The fold starts at
    /// an arbitrary sample, so uncentered output usually shows the picture split in two
    /// around the blanking band.
    #[arg(long)]
    no_center: bool,
}

#[derive(Parser)]
struct DetectArgs {
    /// Capture file (GQRX .raw, WAV, or headerless .cs16/.iq with --rate/--format).
    file: PathBuf,
    /// Override/supply the sample rate in Hz (e.g. 10e6). Required for headerless files.
    #[arg(long)]
    rate: Option<f64>,
    /// Override/supply the sample format (f32,i16,u16,i8,u8).
    #[arg(long)]
    format: Option<String>,
    /// Analysis window start offset, seconds.
    #[arg(long, default_value_t = 2.0)]
    start: f64,
    /// Analysis window length, seconds.
    #[arg(long, default_value_t = 8.0)]
    seconds: f64,
    /// Display aspect ratio (W:H) for the Disp Width suggestion.
    #[arg(long, default_value_t = 4.0 / 3.0)]
    aspect: f64,
}

#[derive(Parser)]
struct ScanArgs {
    /// Capture file to scan across its band. Omit for a live range scan (needs --from/--to).
    file: Option<PathBuf>,
    /// Sample rate in Hz. File: override; live: the SDR rate (required unless a --profile
    /// sets it).
    #[arg(long)]
    rate: Option<f64>,
    /// Sample format for a headerless capture file (f32,i16,u16,i8,u8).
    #[arg(long)]
    format: Option<String>,
    /// File scan: number of sub-bands to split the captured band into (live scan evaluates
    /// each full tune window instead).
    #[arg(long, default_value_t = 8)]
    channels: usize,
    /// Minimum comb SNR to report a candidate, in dB (default 11).
    #[arg(long)]
    min_snr: Option<f32>,
    /// How many ranked candidates to print.
    #[arg(long, default_value_t = 10)]
    top: usize,
    // --- file mode ---
    /// Analysis window start offset, seconds (file mode).
    #[arg(long, default_value_t = 2.0)]
    start: f64,
    /// Analysis window length, seconds (file mode).
    #[arg(long, default_value_t = 4.0)]
    seconds: f64,
    // --- live mode (needs the `soapy` feature) ---
    /// Live scan: start of the frequency range, Hz (default 150e6).
    #[arg(long)]
    from: Option<f64>,
    /// Live scan: end of the frequency range, Hz (default 1500e6).
    #[arg(long)]
    to: Option<f64>,
    /// Live scan: tuning step, Hz (default: half the sample rate, for 50% window overlap).
    #[arg(long)]
    step: Option<f64>,
    /// Live scan: dwell time captured per tuning step, seconds.
    #[arg(long, default_value_t = 0.5)]
    dwell: f64,
    /// Live scan: load device/tuning defaults from this saved profile.
    #[arg(long)]
    profile: Option<String>,
    /// Live scan: SoapySDR device argument string.
    #[arg(long)]
    device: Option<String>,
    /// Live scan: manual gain in dB (omit for AGC).
    #[arg(long)]
    gain: Option<f64>,
    /// Live scan: antenna port name.
    #[arg(long)]
    antenna: Option<String>,
    /// Live scan: analog bandwidth in Hz.
    #[arg(long)]
    bandwidth: Option<f64>,
    /// Live scan: enable the antenna bias-tee.
    #[arg(long)]
    bias_tee: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Detect(a) => run_detect(a),
        Cmd::Render(a) => run_render(a),
        Cmd::Scan(a) => run_scan(a),
        Cmd::Profiles => run_profiles(),
        #[cfg(feature = "soapy")]
        Cmd::Devices => run_devices(),
        #[cfg(feature = "soapy")]
        Cmd::Capture(a) => run_capture(a),
    }
}

/// Resolve capture settings: auto-detected from file, then overridden by CLI flags.
fn resolve_settings(
    file: &Path,
    rate: Option<f64>,
    format: Option<&str>,
) -> Result<CaptureSettings> {
    let mut settings = detect_file_settings(file)?;
    if let Some(rate) = rate {
        match &mut settings {
            Some(cs) => cs.sample_rate = rate,
            None => {
                settings = Some(CaptureSettings {
                    sample_rate: rate,
                    center_freq: None,
                    format: SampleFormat::F32,
                })
            }
        }
    }
    if let Some(fmt) = format {
        let f = SampleFormat::parse(fmt).with_context(|| format!("unknown --format '{fmt}'"))?;
        if let Some(cs) = &mut settings {
            cs.format = f;
        }
    }
    settings.context("could not determine capture settings from the file; pass --rate and --format")
}

fn run_detect(a: DetectArgs) -> Result<()> {
    let settings = resolve_settings(&a.file, a.rate, a.format.as_deref())?;

    let src = FileSource::open(&a.file, settings.clone(), 0)?;
    let total_s = src.len_samples() as f64 / settings.sample_rate;

    let start = (a.start * settings.sample_rate) as usize;
    let count = (a.seconds * settings.sample_rate) as usize;
    let iq = src.read_window(start, count);
    anyhow::ensure!(!iq.is_empty(), "no samples read from analysis window");

    let opts = DetectOpts {
        aspect: a.aspect,
        ..Default::default()
    };
    let p = detect(&iq, settings.sample_rate, &opts)?;

    let bar = "=".repeat(60);
    println!("{bar}");
    println!("  Capture : {}", a.file.display());
    let fc = settings
        .center_freq
        .map(|f| format!("{:.6} MHz", f / 1e6))
        .unwrap_or_else(|| "unknown".into());
    println!(
        "  Format  : {:?}   Sample rate: {:.6} MHz   Center: {}",
        settings.format,
        settings.sample_rate / 1e6,
        fc
    );
    println!(
        "  Length  : {total_s:.1} s   Analyzed {:.1} s from t={:.1} s",
        a.seconds, a.start
    );
    println!("{}", "-".repeat(60));
    println!(
        "  Line rate : {:.4} Hz  (comb SNR {:.1} dB)",
        p.line_rate,
        tempest_core::snr_db(p.comb_snr)
    );
    println!(
        "  Samples/line : {:.2}  (native horizontal resolution)",
        p.samples_per_line
    );
    println!("  Frame peak SNR : {:.0}", p.frame_snr);
    println!("{bar}");
    println!("  TempestSDR boxes:");
    println!(
        "    Disp Width  : {}   (display-only stretch; adjust for aspect)",
        p.disp_width
    );
    println!("    Real Height : {}", p.height);
    println!("    FPS         : {:.6}", p.frame_rate);
    if !p.alternates.is_empty() {
        println!("{}", "-".repeat(60));
        println!("  Other plausible line counts (same FPS) - the correct one shows a");
        println!("  SINGLE, non-repeating frame; others show stacked/squished copies:");
        for c in &p.alternates {
            let r = c.height as f64 / p.height as f64;
            println!(
                "    Real Height {:<5} ({:.2}x, line rate {:.1} Hz, score {:.0})",
                c.height, r, c.line_rate, c.score
            );
        }
    }
    println!("{bar}");
    println!("  TempestSDR RawFile source string:");
    println!(
        "    \"{}\" {} {}",
        a.file.canonicalize().unwrap_or(a.file.clone()).display(),
        settings.sample_rate.round() as i64,
        settings.format.tempestsdr_label()
    );

    Ok(())
}

fn run_render(a: RenderArgs) -> Result<()> {
    let settings = resolve_settings(&a.file, a.rate, a.format.as_deref())?;
    let src = FileSource::open(&a.file, settings.clone(), 0)?;

    let start = (a.start * settings.sample_rate) as usize;
    let count = (a.seconds * settings.sample_rate) as usize;
    let iq = src.read_window(start, count);
    anyhow::ensure!(!iq.is_empty(), "no samples read from render window");

    // Determine timing: user overrides, else auto-detect.
    let (line_rate, height) = match (a.line_rate, a.height) {
        (Some(lr), Some(h)) => (lr, h),
        _ => {
            let d = detect(&iq, settings.sample_rate, &DetectOpts::default())?;
            (
                a.line_rate.unwrap_or(d.line_rate),
                a.height.unwrap_or(d.height),
            )
        }
    };
    let width = a
        .width
        .unwrap_or_else(|| tempest_core::default_width(line_rate));

    let mut params = RasterParams {
        sample_rate: settings.sample_rate,
        line_rate,
        height,
        width,
    };

    if a.refine {
        let refined = refine_line_rate(&iq, &params, 0.0015, 60);
        println!(
            "  line rate: {:.3} Hz -> refined {:.3} Hz",
            params.line_rate, refined
        );
        params.line_rate = refined;
    }

    if a.deshear {
        let fixed = tempest_core::deshear_line_rate(&iq, &params, 0.0015, 48);
        println!(
            "  line rate: {:.3} Hz -> de-sheared {:.3} Hz",
            params.line_rate, fixed
        );
        params.line_rate = fixed;
    }

    println!(
        "  Reconstructing: height={} line_rate={:.3} fps~{:.5} width={} (<= {} frames)",
        params.height,
        params.line_rate,
        params.line_rate / params.height as f64,
        params.width,
        a.frames
    );

    let mut frame =
        reconstruct(&iq, &params, a.frames).context("not enough samples to reconstruct a frame")?;
    if !a.no_center {
        frame = center_on_content(&frame);
    }
    if a.merge_rows {
        frame = tempest_core::merge_row_pairs(&frame);
    }

    let pixels = if a.enhance {
        println!("  enhancing (denoise + contrast)");
        tempest_core::enhance_gray(
            &frame.pixels,
            frame.width as usize,
            frame.height as usize,
            &tempest_core::EnhanceParams::default(),
        )
    } else {
        frame.pixels
    };

    image::GrayImage::from_raw(frame.width, frame.height, pixels)
        .context("frame buffer size mismatch")?
        .save(&a.out)
        .with_context(|| format!("save {}", a.out.display()))?;
    println!(
        "  saved {} ({}x{})",
        a.out.display(),
        frame.width,
        frame.height
    );
    Ok(())
}

fn run_scan(a: ScanArgs) -> Result<()> {
    // The user specifies the threshold in dB; the detector compares a linear power ratio.
    let min_snr = tempest_core::snr_ratio(a.min_snr.unwrap_or(11.0));
    if let Some(file) = a.file.clone() {
        // ----- file mode: scan across the captured band -----
        let settings = resolve_settings(&file, a.rate, a.format.as_deref())?;
        let src = FileSource::open(&file, settings.clone(), 0)?;
        let total_s = src.len_samples() as f64 / settings.sample_rate;
        let start = (a.start * settings.sample_rate) as usize;
        let count = (a.seconds * settings.sample_rate) as usize;
        let iq = src.read_window(start, count);
        anyhow::ensure!(!iq.is_empty(), "no samples in the chosen window");
        let opts = ScanOpts {
            channels: a.channels,
            min_comb_snr: min_snr,
            detect: DetectOpts::default(),
        };
        println!(
            "Scanning {} ({} sub-bands across {:.3} MHz; window {:.1}s at t={:.1}s of {:.1}s)",
            file.display(),
            a.channels,
            settings.sample_rate / 1e6,
            a.seconds,
            a.start,
            total_s
        );
        let hits = scan_iq(&iq, settings.sample_rate, settings.center_freq, &opts);
        print_scan_hits(&hits, a.top);
        Ok(())
    } else {
        run_scan_live(a, min_snr)
    }
}

/// Print a ranked candidate table. Absolute MHz when the capture center was known, else the
/// signed sub-band offset in kHz.
fn print_scan_hits(hits: &[ScanHit], top: usize) {
    if hits.is_empty() {
        println!("  No video-leak combs found above the SNR threshold.");
        return;
    }
    let have_freq = hits[0].freq_hz.is_some();
    let bar = "=".repeat(80);
    let col0 = if have_freq { "freq MHz" } else { "offset kHz" };
    println!("{bar}");
    println!(
        "  {:>3}  {:>12}  {:>11}  {:>6}  {:>8}  {:>7}  {:>9}",
        "#", col0, "line Hz", "height", "fps", "coher.", "comb dB"
    );
    println!("{}", "-".repeat(80));
    for (i, h) in hits.iter().take(top).enumerate() {
        let col = match h.freq_hz {
            Some(f) => format!("{:.4}", f / 1e6),
            None => format!("{:+.1}", h.offset_hz / 1e3),
        };
        println!(
            "  {:>3}  {:>12}  {:>11.1}  {:>6}  {:>8.3}  {:>7.3}  {:>9.1}",
            i + 1,
            col,
            h.line_rate,
            h.height,
            h.frame_rate,
            h.coherence,
            tempest_core::snr_db(h.comb_snr),
        );
    }
    println!("{bar}");
    println!("  (coher. = content coherence, ~[0,1]; the viewability score — higher resolves a clearer picture)");
    let best = &hits[0];
    match best.freq_hz {
        Some(f) => println!(
            "  Best candidate: {:.4} MHz (line {:.1} Hz, height {}).\n  \
             Try:  tempest capture --freq {:.0} --rate <rate> --seconds 12 -o .  \
             then  tempest detect <file>",
            f / 1e6,
            best.line_rate,
            best.height,
            f
        ),
        None => println!(
            "  Best candidate: offset {:+.1} kHz (line {:.1} Hz, height {}). \
             Re-tune your capture center by this offset.",
            best.offset_hz / 1e3,
            best.line_rate,
            best.height
        ),
    }
}

#[cfg(feature = "soapy")]
fn run_scan_live(a: ScanArgs, min_snr: f32) -> Result<()> {
    use tempest_source::sdr::{SoapyConfig, SoapySource};
    use tempest_source::IqSource;

    let prof = match &a.profile {
        Some(name) => {
            let store = ProfileStore::load_or_seed(&profile::default_path())?;
            Some(
                store
                    .get(name)
                    .cloned()
                    .with_context(|| format!("no profile named \"{name}\""))?,
            )
        }
        None => None,
    };
    let pget = |f: fn(&tempest_core::Profile) -> Option<f64>| prof.as_ref().and_then(f);
    let rate = a
        .rate
        .or_else(|| pget(|p| p.sample_rate))
        .context("no sample rate: pass --rate or a --profile that sets one")?;
    let device = a
        .device
        .clone()
        .or_else(|| prof.as_ref().and_then(|p| p.device.clone()))
        .unwrap_or_default();
    let gain = a.gain.or_else(|| pget(|p| p.gain));
    let antenna = a
        .antenna
        .clone()
        .or_else(|| prof.as_ref().and_then(|p| p.antenna.clone()));
    let bandwidth = a.bandwidth.or_else(|| pget(|p| p.bandwidth));
    let bias_tee = a.bias_tee || prof.as_ref().is_some_and(|p| p.bias_tee);

    let from = a.from.unwrap_or(150e6);
    let to = a.to.unwrap_or(1500e6);
    anyhow::ensure!(to > from, "--to must be greater than --from");
    // Overlap tune windows (half the sample rate) so a leak lands well inside some window
    // and its reported center resolves a picture when tuned there.
    let step = a.step.unwrap_or(rate * 0.5).max(1.0);

    let mut cfg = SoapyConfig::new(device.clone(), rate, from);
    cfg.gain = gain;
    cfg.antenna = antenna.clone();
    cfg.bandwidth = bandwidth;
    cfg.bias_tee = bias_tee;
    println!(
        "Opening {} @ {:.3} MS/s{}...",
        if device.is_empty() {
            "first device"
        } else {
            &device
        },
        rate / 1e6,
        match gain {
            Some(g) => format!(", gain {g} dB"),
            None => ", AGC".into(),
        }
    );
    let mut src = SoapySource::open(&cfg)?;

    let nsteps = ((to - from) / step).floor() as usize + 1;
    println!(
        "Scanning {:.3}..{:.3} MHz in {} steps of {:.3} MHz ({:.2}s dwell)...",
        from / 1e6,
        to / 1e6,
        nsteps,
        step / 1e6,
        a.dwell,
    );
    let det_opts = DetectOpts::default();
    let dwell_n = (a.dwell * rate) as usize;
    let settle = (rate * 0.1) as usize; // flush the pipeline + let the PLL/AGC settle after a retune
    let mut all: Vec<ScanHit> = Vec::new();
    let mut buf = vec![num_complex::Complex::<f32>::new(0.0, 0.0); 1 << 16];
    let mut center = from;
    while center <= to + 1.0 {
        src.set_frequency(center)?;
        let mut acc: Vec<num_complex::Complex<f32>> = Vec::with_capacity(dwell_n + (1 << 16));
        let mut skipped = 0usize;
        while acc.len() < dwell_n {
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
        use std::io::Write;
        match tempest_core::scan_center(&acc, rate, center, &det_opts, min_snr) {
            Some(hit) => {
                print!(
                    "\r  {:.3} MHz: coherence {:.3}          ",
                    center / 1e6,
                    hit.coherence
                );
                all.push(hit);
            }
            None => print!("\r  {:.3} MHz: no comb          ", center / 1e6),
        }
        let _ = std::io::stdout().flush();
        center += step;
    }
    println!();
    if let ov @ 1.. = src.overflows() {
        println!("  (note: {ov} overflow dropout(s) during the scan)");
    }
    all.sort_by(|a, b| {
        b.coherence
            .partial_cmp(&a.coherence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    print_scan_hits(&all, a.top);
    Ok(())
}

#[cfg(not(feature = "soapy"))]
fn run_scan_live(_a: ScanArgs, _min_snr: f32) -> Result<()> {
    anyhow::bail!(
        "live scan needs the `soapy` feature (build with --features soapy); \
         otherwise pass a capture file to scan"
    )
}

fn run_profiles() -> Result<()> {
    let path = profile::default_path();
    let store = ProfileStore::load_or_seed(&path)?;
    println!("Profiles file: {}", path.display());
    if !path.exists() {
        println!("  (not created yet; showing built-in defaults)");
    }
    println!("{}", "-".repeat(60));
    if store.profiles.is_empty() {
        println!("  (no profiles)");
        return Ok(());
    }
    for p in &store.profiles {
        println!("  {}", p.name);
        if let Some(fc) = p.center_freq {
            let rate = p
                .sample_rate
                .map(|r| format!(" @ {:.3} MS/s", r / 1e6))
                .unwrap_or_default();
            println!("     {:.4} MHz{rate}", fc / 1e6);
        }
        if let (Some(lr), Some(h)) = (p.line_rate, p.height) {
            println!("     line {lr:.1} Hz, height {h}");
        }
        let mut dev = Vec::new();
        if let Some(a) = &p.antenna {
            dev.push(format!("antenna {a}"));
        }
        if p.bias_tee {
            dev.push("bias-tee".into());
        }
        match p.gain {
            Some(g) => dev.push(format!("gain {g} dB")),
            None if p.device.is_some() => dev.push("AGC".into()),
            None => {}
        }
        if !dev.is_empty() {
            println!("     {}", dev.join(", "));
        }
        if let Some(n) = &p.note {
            println!("     note: {n}");
        }
    }
    Ok(())
}

#[cfg(feature = "soapy")]
#[derive(Parser)]
struct CaptureArgs {
    /// Load tuning defaults from this saved profile (see `tempest profiles`).
    /// Explicit flags below override the profile.
    #[arg(long)]
    profile: Option<String>,
    /// Center frequency in Hz (e.g. 891e6). Required unless supplied by --profile.
    #[arg(long)]
    freq: Option<f64>,
    /// Sample rate in Hz (e.g. 10e6). Required unless supplied by --profile.
    #[arg(long)]
    rate: Option<f64>,
    /// Capture duration in seconds.
    #[arg(long, default_value_t = 4.0)]
    seconds: f64,
    /// SoapySDR device argument string (default: profile's, else first device found).
    #[arg(long)]
    device: Option<String>,
    /// Manual gain in dB. Omit to use hardware AGC where supported.
    #[arg(long)]
    gain: Option<f64>,
    /// Antenna port name (driver-specific, e.g. "Antenna B").
    #[arg(long)]
    antenna: Option<String>,
    /// Analog bandwidth in Hz (driver may round to a supported value).
    #[arg(long)]
    bandwidth: Option<f64>,
    /// Enable the antenna bias-tee (driver setting biasT_ctrl), where supported.
    #[arg(long)]
    bias_tee: bool,
    /// Output directory for the GQRX-named .raw file (created if missing).
    #[arg(short, long, default_value = ".")]
    out_dir: PathBuf,
}

#[cfg(feature = "soapy")]
fn run_devices() -> Result<()> {
    let devs = tempest_source::sdr::enumerate();
    if devs.is_empty() {
        println!("No SoapySDR devices found.");
        return Ok(());
    }
    println!("Found {} SoapySDR device(s):", devs.len());
    for (i, d) in devs.iter().enumerate() {
        println!("  [{i}] driver={}  label={}", d.driver, d.label);
        if !d.serial.is_empty() {
            println!("       serial={}", d.serial);
        }
        println!("       args: {}", d.args);
    }
    Ok(())
}

#[cfg(feature = "soapy")]
fn run_capture(a: CaptureArgs) -> Result<()> {
    use std::io::{BufWriter, Write};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tempest_source::sdr::{SoapyConfig, SoapySource};
    use tempest_source::IqSource;

    // Resolve tuning: explicit flags win, else the named profile, else defaults.
    let prof = match &a.profile {
        Some(name) => {
            let store = ProfileStore::load_or_seed(&profile::default_path())?;
            Some(
                store
                    .get(name)
                    .cloned()
                    .with_context(|| format!("no profile named \"{name}\""))?,
            )
        }
        None => None,
    };
    let pget = |f: fn(&tempest_core::Profile) -> Option<f64>| prof.as_ref().and_then(f);

    let freq = a
        .freq
        .or_else(|| pget(|p| p.center_freq))
        .context("no frequency: pass --freq or a --profile that sets one")?;
    let rate = a
        .rate
        .or_else(|| pget(|p| p.sample_rate))
        .context("no sample rate: pass --rate or a --profile that sets one")?;
    let device = a
        .device
        .clone()
        .or_else(|| prof.as_ref().and_then(|p| p.device.clone()))
        .unwrap_or_default();
    let gain = a.gain.or_else(|| pget(|p| p.gain));
    let antenna = a
        .antenna
        .clone()
        .or_else(|| prof.as_ref().and_then(|p| p.antenna.clone()));
    let bandwidth = a.bandwidth.or_else(|| pget(|p| p.bandwidth));
    let bias_tee = a.bias_tee || prof.as_ref().is_some_and(|p| p.bias_tee);

    let mut cfg = SoapyConfig::new(device.clone(), rate, freq);
    cfg.gain = gain;
    cfg.antenna = antenna.clone();
    cfg.bandwidth = bandwidth;
    cfg.bias_tee = bias_tee;

    println!(
        "Opening {} @ {:.6} MHz, {:.3} MS/s{}...",
        if device.is_empty() {
            "first device"
        } else {
            &device
        },
        freq / 1e6,
        rate / 1e6,
        match gain {
            Some(g) => format!(", gain {g} dB"),
            None => ", AGC".into(),
        }
    );
    let mut src = SoapySource::open(&cfg)?;
    if let Ok((lo, hi)) = src.gain_range() {
        println!(
            "  gain range: {lo:.0}..{hi:.0} dB   antennas: {:?}",
            src.antennas()
        );
    }

    std::fs::create_dir_all(&a.out_dir)
        .with_context(|| format!("create {}", a.out_dir.display()))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let name = tempest_source::settings::gqrx_name(freq, rate, now);
    let path = a.out_dir.join(&name);

    let target = (a.seconds * rate) as usize;
    let file =
        std::fs::File::create(&path).with_context(|| format!("create {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 22, file);

    let mut buf = vec![num_complex::Complex::<f32>::new(0.0, 0.0); 1 << 16];
    let mut written = 0usize;
    // Drop the first ~100 ms: SDR front ends settle (AGC, DC) after activation.
    let settle = (rate * 0.1) as usize;
    let mut skipped = 0usize;
    while written < target {
        let n = src.read(&mut buf)?;
        if n == 0 {
            continue; // transient timeout
        }
        let mut chunk = &buf[..n];
        if skipped < settle {
            let drop = (settle - skipped).min(n);
            skipped += drop;
            chunk = &chunk[drop..];
        }
        let take = chunk.len().min(target - written);
        for c in &chunk[..take] {
            w.write_all(&c.re.to_le_bytes())?;
            w.write_all(&c.im.to_le_bytes())?;
        }
        written += take;
    }
    w.flush()?;

    let bytes = (written as u64) * 8;
    println!(
        "Captured {written} samples ({:.2} s, {:.1} MiB) -> {}",
        written as f64 / rate,
        bytes as f64 / (1 << 20) as f64,
        path.display()
    );
    let ov = src.overflows();
    if ov > 0 {
        println!("  WARNING: {ov} overflow dropout(s) during capture (samples lost).");
    }
    println!("Detect it with:  tempest detect \"{}\"", path.display());
    Ok(())
}
