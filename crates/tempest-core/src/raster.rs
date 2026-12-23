//! Raster reconstruction: fold the amplitude envelope into H lines x W samples and
//! average many frames, correcting vertical roll between them.
//!
//! This is the M2 engine: envelope -> per-frame fold -> vertical-roll registration ->
//! average -> contrast-normalized grayscale. Horizontal sub-sample phase tracking and
//! full 2-D registration are M4 (see docs/PLAN.md).

use num_complex::Complex;
use rayon::prelude::*;
use tempest_dsp_math as dm;

/// Parameters driving the raster fold.
#[derive(Clone, Copy, Debug)]
pub struct RasterParams {
    pub sample_rate: f64,
    pub line_rate: f64,
    pub height: u32,
    /// Output pixel width (resampled from native samples-per-line).
    pub width: u32,
}

/// Output columns per second of line time used for the default raster width.
///
/// 70 M columns/s is 7 columns per sample at 10 MS/s, the rate the original default
/// (`7 x samples/line`) was tuned on. Fixing it in time rather than in samples keeps the
/// picture's aspect independent of the capture sample rate: a 2.4 MS/s capture of the same
/// display used to come out at ~1/4 the width (squished).
pub const DEFAULT_COLUMN_RATE: f64 = 70e6;

/// Default output width for a raster at `line_rate`: [`DEFAULT_COLUMN_RATE`] over the line
/// rate, independent of the sample rate.
pub fn default_width(line_rate: f64) -> u32 {
    (DEFAULT_COLUMN_RATE / line_rate.max(1.0)).round().max(2.0) as u32
}

/// A single reconstructed grayscale frame (row-major, 0..=255).
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Fold one frame's worth of envelope into a `height x width` float image starting at
/// sample offset `start`. Returns row-major f32 values (not yet normalized).
fn fold_raw(env: &[f32], start: f64, p: &RasterParams) -> Vec<f32> {
    let spl = p.sample_rate / p.line_rate; // native samples per line
    let (w, h) = (p.width as usize, p.height as usize);
    let col_step = spl / w as f64;
    let mut out = vec![0.0f32; w * h];
    // Rows are independent: fold them in parallel (identical per-pixel arithmetic).
    out.par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(row, line)| {
            let base = start + row as f64 * spl;
            for (col, px) in line.iter_mut().enumerate() {
                let pos = base + col as f64 * col_step;
                let i0 = pos as usize;
                if i0 + 1 >= env.len() {
                    break;
                }
                let frac = (pos - i0 as f64) as f32;
                *px = env[i0] * (1.0 - frac) + env[i0 + 1] * frac;
            }
        });
    out
}

/// Amplitude envelope `|z|` of the I/Q (computed in parallel).
fn envelope(iq: &[Complex<f32>]) -> Vec<f32> {
    iq.par_iter().map(|c| c.norm()).collect()
}

/// Row-mean profile of a raw frame (mean-removed): the vertical silhouette, for
/// vertical-roll alignment.
fn row_profile(frame: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut p: Vec<f32> = (0..h)
        .into_par_iter()
        .map(|r| frame[r * w..(r + 1) * w].iter().sum::<f32>() / w as f32)
        .collect();
    let mean = p.iter().sum::<f32>() / h as f32;
    for v in &mut p {
        *v -= mean;
    }
    p
}

/// Column-mean profile of a raw frame (mean-removed): the horizontal silhouette, for
/// horizontal-scroll alignment.
fn col_profile(frame: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut p = vec![0.0f32; w];
    for row in 0..h {
        for (col, pc) in p.iter_mut().enumerate() {
            *pc += frame[row * w + col];
        }
    }
    let mean = p.iter().sum::<f32>() / w as f32;
    for v in &mut p {
        *v = *v / h as f32 - mean / h as f32;
    }
    p
}

/// Reference (per-pixel) form of the resampling in [`for_each_shifted`], kept for tests.
#[cfg(test)]
/// Bilinear sample of a frame at fractional (row, col) with wrap-around in both axes
/// (each axis is one period: a frame vertically, a line horizontally).
fn sample_wrap(frame: &[f32], w: usize, h: usize, row: f64, col: f64) -> f32 {
    let r0 = row.floor();
    let c0 = col.floor();
    let fr = (row - r0) as f32;
    let fc = (col - c0) as f32;
    let r0 = (r0 as isize).rem_euclid(h as isize) as usize;
    let c0 = (c0 as isize).rem_euclid(w as isize) as usize;
    let r1 = (r0 + 1) % h;
    let c1 = (c0 + 1) % w;
    let v00 = frame[r0 * w + c0];
    let v01 = frame[r0 * w + c1];
    let v10 = frame[r1 * w + c0];
    let v11 = frame[r1 * w + c1];
    let top = v00 * (1.0 - fc) + v01 * fc;
    let bot = v10 * (1.0 - fc) + v11 * fc;
    top * (1.0 - fr) + bot * fr
}

/// For every pixel `(r, c)`, call `f(&mut out[r * w + c], v)` where `v` is `frame` resampled
/// at the fractional offset `(sv, sh)` with wrap-around, i.e.
/// `sample_wrap(frame, w, h, r + sv, c + sh)`. Identical arithmetic to [`sample_wrap`], but
/// the wrapped indices and fractions are computed once per row/column instead of per
/// pixel, and rows run in parallel.
fn for_each_shifted<T: Send>(
    frame: &[f32],
    w: usize,
    h: usize,
    (sv, sh): (f64, f64),
    out: &mut [T],
    f: impl Fn(&mut T, f32) + Sync,
) {
    // Same index/fraction derivation as sample_wrap, hoisted out of the pixel loop.
    let axis = |n: usize, shift: f64| -> Vec<(usize, usize, f32)> {
        (0..n)
            .map(|i| {
                let x = i as f64 + shift;
                let x0 = x.floor();
                let fr = (x - x0) as f32;
                let i0 = (x0 as isize).rem_euclid(n as isize) as usize;
                (i0, (i0 + 1) % n, fr)
            })
            .collect()
    };
    let rows = axis(h, sv);
    let cols = axis(w, sh);
    out.par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(row, line)| {
            let (r0, r1, fr) = rows[row];
            let (top, bot) = (&frame[r0 * w..r0 * w + w], &frame[r1 * w..r1 * w + w]);
            for (d, &(c0, c1, fc)) in line.iter_mut().zip(&cols) {
                let t = top[c0] * (1.0 - fc) + top[c1] * fc;
                let b = bot[c0] * (1.0 - fc) + bot[c1] * fc;
                f(d, t * (1.0 - fr) + b * fr);
            }
        });
}

/// Reconstruct an averaged frame with 2-D sub-sample registration (M4).
///
/// Each frame is folded, then registered against the running reference in both axes:
/// a fractional vertical shift (roll) from the row profile and a fractional horizontal
/// shift (scroll/shear) from the column profile, applied by bilinear resampling before
/// accumulation. Sub-sample alignment stops frame-to-frame jitter from blurring the
/// average, which is the main quality win over the M2 integer-roll reconstruction.
pub fn reconstruct(iq: &[Complex<f32>], p: &RasterParams, max_frames: usize) -> Option<Frame> {
    let env = envelope(iq);
    let spl = p.sample_rate / p.line_rate;
    let frame_len = spl * p.height as f64;
    if (env.len() as f64) < frame_len * 1.5 {
        return None;
    }
    let (w, h) = (p.width as usize, p.height as usize);
    let nf = (((env.len() as f64 - 2.0) / frame_len) as usize)
        .saturating_sub(1)
        .min(max_frames)
        .max(1);

    let reference = fold_raw(&env, 0.0, p);
    let ref_row = row_profile(&reference, w, h);
    let ref_col = col_profile(&reference, w, h);

    let mut acc = vec![0.0f64; w * h];
    for i in 0..nf {
        let frame = fold_raw(&env, i as f64 * frame_len, p);
        // Fractional offsets that align this frame onto the reference.
        let sv = dm::best_circular_shift_f(&row_profile(&frame, w, h), &ref_row);
        let sh = dm::best_circular_shift_f(&col_profile(&frame, w, h), &ref_col);
        for_each_shifted(&frame, w, h, (sv, sh), &mut acc, |a, s| *a += s as f64);
    }
    let avg: Vec<f32> = acc.iter().map(|&v| (v / nf as f64) as f32).collect();

    Some(Frame {
        width: p.width,
        height: p.height,
        pixels: normalize_u8(&avg),
    })
}

/// Normalize to zero mean, unit std.
fn zscore(a: &[f64]) -> Vec<f64> {
    let n = a.len().max(1) as f64;
    let mean = a.iter().sum::<f64>() / n;
    let var = a.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let sd = var.sqrt().max(1e-12);
    a.iter().map(|&v| (v - mean) / sd).collect()
}

/// Half-split content correlation: average even and odd frames into two independent images
/// (with vertical-roll correction) and correlate them. This peaks sharply at the correct
/// line rate - real repeatable content lines up, while a mis-locked rate decorrelates.
/// Uses a low internal width for speed; returns a correlation in roughly [-1, 1].
fn half_split_corr(iq: &[Complex<f32>], p: &RasterParams, frames: usize) -> f32 {
    let env = envelope(iq);
    let spl = p.sample_rate / p.line_rate;
    let frame_len = spl * p.height as f64;
    if (env.len() as f64) < frame_len * 2.5 {
        return -1.0;
    }
    // Low internal resolution is enough to judge lock and keeps the scan fast.
    let lp = RasterParams {
        width: (spl.round() as u32).clamp(32, 512),
        ..*p
    };
    let (w, h) = (lp.width as usize, lp.height as usize);
    let nf = (((env.len() as f64 - 2.0) / frame_len) as usize)
        .min(frames)
        .max(2);
    let reference = fold_raw(&env, 0.0, &lp);
    let ref_prof = row_profile(&reference, w, h);

    let mut even = vec![0.0f64; w * h];
    let mut odd = vec![0.0f64; w * h];
    for i in 0..nf {
        let frame = fold_raw(&env, i as f64 * frame_len, &lp);
        let prof = row_profile(&frame, w, h);
        let shift = dm::best_circular_shift(&prof, &ref_prof);
        let dst = if i % 2 == 0 { &mut even } else { &mut odd };
        for row in 0..h {
            let src = ((row as isize + shift).rem_euclid(h as isize)) as usize;
            for col in 0..w {
                dst[row * w + col] += frame[src * w + col] as f64;
            }
        }
    }
    // Guard against degenerate (near-flat) halves: an empty/no-signal sub-band has no real
    // structure, and z-scoring near-constant data would otherwise report spurious correlation.
    let var = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
        v.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / v.len().max(1) as f64
    };
    if var(&even) < 1e-9 || var(&odd) < 1e-9 {
        return 0.0;
    }
    let (a, b) = (zscore(&even), zscore(&odd));
    (a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() / (w * h) as f64) as f32
}

/// Content coherence in roughly `[-1, 1]`: reconstruct two independent halves of the stream
/// at `p` (even vs. odd frames, vertical-roll corrected) and correlate them. It is high only
/// when a real, repeatable image is actually locked at this geometry; a strong but incoherent
/// RFI comb, or a wrong line rate, scores near zero. This tracks "will a picture resolve here"
/// far better than a comb-spike SNR, so it is the right score for ranking scan candidates.
pub fn content_coherence(iq: &[Complex<f32>], p: &RasterParams, frames: usize) -> f32 {
    half_split_corr(iq, p, frames)
}

/// Refine the line rate by maximizing half-split content correlation over a small relative
/// range. Returns the best line rate found.
pub fn refine_line_rate(
    iq: &[Complex<f32>],
    p: &RasterParams,
    rel_range: f64,
    steps: usize,
) -> f64 {
    let frames = 24;
    let mut best = p.line_rate;
    let mut best_s = f32::MIN;
    for k in 0..=steps {
        let frac = -rel_range + 2.0 * rel_range * k as f64 / steps as f64;
        let lr = p.line_rate * (1.0 + frac);
        let trial = RasterParams {
            line_rate: lr,
            ..*p
        };
        let s = half_split_corr(iq, &trial, frames);
        if s > best_s {
            best_s = s;
            best = lr;
        }
    }
    best
}

/// Within-frame vertical-structure focus at a given line rate: fold-average `frames`
/// frames (vertical-roll aligned) at low internal width and return the gradient power of
/// the column-mean profile.
///
/// A wrong line rate *shears* the raster (line `r` starts at sample `r*spl`, so a `spl`
/// error drifts the start-of-line linearly with row). Shear smears vertical features
/// across columns, flattening the column-mean profile; the de-sheared rate maximizes this
/// metric. Unlike [`half_split_corr`], it responds to a *consistent* shear (identical in
/// every frame), which frame-to-frame correlation is blind to.
fn col_focus(env: &[f32], p: &RasterParams, frames: usize) -> f32 {
    let spl = p.sample_rate / p.line_rate;
    let frame_len = spl * p.height as f64;
    if (env.len() as f64) < frame_len * 2.5 {
        return 0.0;
    }
    let lp = RasterParams {
        width: (spl.round() as u32).clamp(64, 512),
        ..*p
    };
    let (w, h) = (lp.width as usize, lp.height as usize);
    let nf = (((env.len() as f64 - 2.0) / frame_len) as usize)
        .min(frames)
        .max(2);
    let reference = fold_raw(env, 0.0, &lp);
    let ref_prof = row_profile(&reference, w, h);

    let mut acc = vec![0.0f64; w * h];
    for i in 0..nf {
        let frame = fold_raw(env, i as f64 * frame_len, &lp);
        let prof = row_profile(&frame, w, h);
        let shift = dm::best_circular_shift(&prof, &ref_prof);
        for row in 0..h {
            let src = ((row as isize + shift).rem_euclid(h as isize)) as usize;
            for col in 0..w {
                acc[row * w + col] += frame[src * w + col] as f64;
            }
        }
    }
    let avg: Vec<f32> = acc.iter().map(|&v| (v / nf as f64) as f32).collect();
    let cp = col_profile(&avg, w, h);
    // Gradient power of the column-mean profile. (col_profile is already mean-removed.)
    cp.windows(2).map(|x| (x[1] - x[0]) * (x[1] - x[0])).sum()
}

/// De-shear the line rate: find the rate that removes raster shear (the diagonal "slant"
/// seen when the detected line rate is slightly off) by maximizing [`col_focus`] over a
/// small relative range around `p.line_rate`. A coarse scan then a fine scan around the
/// best coarse point. One-shot and bounded — it does not run continuously, so it cannot
/// drift or fight the running average the way a feedback loop can.
///
/// This complements [`refine_line_rate`]: that one maximizes frame-to-frame content
/// correlation (good for jitter, blind to a consistent shear); this one measures the shear
/// itself. Returns the best line rate found.
pub fn deshear_line_rate(
    iq: &[Complex<f32>],
    p: &RasterParams,
    rel_range: f64,
    steps: usize,
) -> f64 {
    let env = envelope(iq);
    let frames = 16;
    let eval = |lr: f64| {
        col_focus(
            &env,
            &RasterParams {
                line_rate: lr,
                ..*p
            },
            frames,
        )
    };
    // Coarse scan over the full range.
    let mut best = p.line_rate;
    let mut best_s = f32::MIN;
    for k in 0..=steps {
        let frac = -rel_range + 2.0 * rel_range * k as f64 / steps as f64;
        let lr = p.line_rate * (1.0 + frac);
        let s = eval(lr);
        if s > best_s {
            best_s = s;
            best = lr;
        }
    }
    // Fine scan +/- one coarse step around the best, for ~Hz precision.
    let coarse_step = 2.0 * rel_range / steps as f64 * p.line_rate;
    let (mut bl, mut bs) = (best, best_s);
    for k in 0..=steps {
        let lr = best - coarse_step + 2.0 * coarse_step * k as f64 / steps as f64;
        let s = eval(lr);
        if s > bs {
            bs = s;
            bl = lr;
        }
    }
    bl
}

/// Correct a total line count by measuring the raster's vertical roll in the time domain.
///
/// The spectral detector derives the height as line rate / frame rate, and the frame rate
/// comes from a ~20-60 Hz peak that a few-second window only resolves to a few hundredths
/// of a Hz. One line of height moves the frame rate by far less than that, so the height
/// is often off by several lines. A wrong height `h` makes every frame fold one roll of
/// exactly `true_h - h` rows from the previous one, so measuring that roll between
/// consecutive frames gives the correction directly. Requires a few frames of consistent
/// rolls (a static picture with some vertical structure); otherwise returns `height`
/// unchanged.
pub fn refine_height(iq: &[Complex<f32>], sample_rate: f64, line_rate: f64, height: u32) -> u32 {
    let env = envelope(iq);
    let spl = sample_rate / line_rate;
    let w = (spl.round() as usize).clamp(32, 512);
    let mut h = height;
    // Two passes: the second confirms the correction (the roll should now be ~0).
    for _ in 0..2 {
        if h < 16 {
            return h;
        }
        let p = RasterParams {
            sample_rate,
            line_rate,
            height: h,
            width: w as u32,
        };
        let frame_len = spl * h as f64;
        let nf = ((env.len() as f64 - 2.0) / frame_len) as usize;
        let nf = nf.min(13);
        if nf < 4 {
            return h;
        }
        let profs: Vec<Vec<f32>> = (0..nf)
            .map(|i| row_profile(&fold_raw(&env, i as f64 * frame_len, &p), w, h as usize))
            .collect();
        let mut rolls: Vec<f64> = profs
            .windows(2)
            .map(|pair| dm::best_circular_shift_f(&pair[1], &pair[0]))
            .collect();
        rolls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = rolls[rolls.len() / 2];
        // Trust it only if most frame pairs agree (a real roll, not noise or motion) and it
        // is a plausible height error rather than an aliased large shift.
        let agree = rolls.iter().filter(|&&r| (r - med).abs() < 0.5).count();
        if agree * 3 < rolls.len() * 2 || med.abs() > h as f64 / 8.0 {
            return h;
        }
        let corr = med.round() as i64;
        if corr == 0 {
            return h;
        }
        h = (h as i64 + corr).max(2) as u32;
    }
    h
}

/// Refine a line rate by measuring the raster's horizontal drift in the time domain.
///
/// A line rate off by a few hundredths of a Hz (well inside the spectral estimate's
/// window-to-window wander) makes the folded frame period `height * rate / line_rate` a
/// fraction of a sample too long or short, so each frame lands shifted sideways from the
/// previous one and the raster is faintly sheared. The shear is invisible across a frame,
/// but where a fold's last and first rows meet (mid-picture once the image is centered) it
/// shows as a horizontal tear. A drift of `d` samples per frame means the true frame
/// length is `L + d`, which gives the corrected line rate directly. Requires a few frames
/// of consistent drift; otherwise returns `line_rate` unchanged.
pub fn refine_line_rate_drift(
    iq: &[Complex<f32>],
    sample_rate: f64,
    line_rate: f64,
    height: u32,
) -> f64 {
    let env = envelope(iq);
    let h = height as usize;
    let mut lr = line_rate;
    // Two passes: the second confirms the correction (the drift should now be ~0).
    for _ in 0..2 {
        if h < 16 {
            return lr;
        }
        let spl = sample_rate / lr;
        // Fine columns (several per sample) so a fraction of a sample is measurable.
        let w = ((spl * 4.0).round() as usize).clamp(64, 2048);
        let cols_per_sample = w as f64 / spl;
        let p = RasterParams {
            sample_rate,
            line_rate: lr,
            height,
            width: w as u32,
        };
        let frame_len = spl * h as f64;
        let nf = (((env.len() as f64 - 2.0) / frame_len) as usize).min(13);
        if nf < 4 {
            return lr;
        }
        let profs: Vec<Vec<f32>> = (0..nf)
            .map(|i| col_profile(&fold_raw(&env, i as f64 * frame_len, &p), w, h))
            .collect();
        let mut drifts: Vec<f64> = profs
            .windows(2)
            .map(|pair| dm::best_circular_shift_f(&pair[1], &pair[0]) / cols_per_sample)
            .collect();
        drifts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = drifts[drifts.len() / 2]; // samples per frame
                                            // Trust it only if most frame pairs agree (a stream dropout or a picture change
                                            // spoils a pair or two) and it is a small correction, not an aliased shift.
        let agree = drifts.iter().filter(|&&d| (d - med).abs() < 0.25).count();
        if agree * 3 < drifts.len() * 2 || med.abs() > spl / 4.0 {
            return lr;
        }
        if med.abs() < 0.02 {
            return lr;
        }
        lr = sample_rate * h as f64 / (frame_len + med);
    }
    lr
}

/// Per-frame sync-tracking error (residual after the loops' prediction), in native rows
/// (vertical) and output columns (horizontal). Near zero when the loops are locked.
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncError {
    pub v: f32,
    pub h: f32,
}

/// Incremental player for paced playback (M3) with live sync tracking (M4).
///
/// Each [`push`](FramePlayer::push) folds one frame of IQ and registers it onto the running
/// averaged image by the sub-sample offset *measured* against that image (as batch
/// [`reconstruct`] does), then EMA-blends it (`persistence` = history weight).
///
/// The measurement is taken against the accumulated average, so it is already precise;
/// low-passing it through a control loop (the earlier design) made the applied offset lag
/// a free-running raster's steady drift, so every blended frame landed shifted and higher
/// persistence only smeared more. The per-axis [`TrackingLoop`]s now only *predict* where
/// the next frame should land. They serve as a glitch gate: a measurement that jumps from
/// the prediction by more than a fixed tolerance (4% of the frame/line) (a corrupted frame, a burst of
/// interference) is left out of the average while the loops coast, and a jump that
/// persists for several frames is accepted as a real re-sync.
/// [`last_sync`](FramePlayer::last_sync) reports the measured-minus-predicted residual.
pub struct FramePlayer {
    params: RasterParams,
    /// Running averaged *raw* (unnormalized) frame; `None` until the first push.
    ema: Option<Vec<f32>>,
    /// History weight in `[0, 0.98]`: higher = smoother, more persistence.
    persistence: f32,
    v_loop: crate::sync::TrackingLoop,
    h_loop: crate::sync::TrackingLoop,
    /// Consecutive frames whose measurement was rejected by the gate.
    rejected_run: u32,
    /// The last rejected frame's measured offset (rows, cols): if the next frame lands in
    /// the same place, the jump is real (a stream dropout) and is accepted at once.
    pending: Option<(f64, f64)>,
    /// Accept the next measurement unconditionally (set after a stream discontinuity).
    force_resync: bool,
    last_sync: SyncError,
    /// When true, the displayed frame is re-centered on its own content each push.
    auto_center: bool,
    /// Held content centroid (row, col) the display is centered on (with hysteresis).
    center_v: Option<f64>,
    center_h: Option<f64>,
    /// When set, apply classical image enhancement to the displayed frame.
    enhance: Option<crate::enhance::EnhanceParams>,
    /// When true, average each pair of adjacent rows in the displayed frame.
    merge_rows: bool,
}

impl FramePlayer {
    pub fn new(params: RasterParams, persistence: f32) -> Self {
        FramePlayer {
            params,
            ema: None,
            persistence: persistence.clamp(0.0, 0.98),
            v_loop: crate::sync::TrackingLoop::new(PREDICT_BW, 0.0),
            h_loop: crate::sync::TrackingLoop::new(PREDICT_BW, 0.0),
            rejected_run: 0,
            pending: None,
            force_resync: false,
            last_sync: SyncError::default(),
            auto_center: false,
            center_v: None,
            center_h: None,
            enhance: None,
            merge_rows: false,
        }
    }

    pub fn params(&self) -> &RasterParams {
        &self.params
    }

    pub fn set_persistence(&mut self, p: f32) {
        self.persistence = p.clamp(0.0, 0.98);
    }

    /// Enable/disable re-centering the displayed frame on its content (M6 auto-center).
    pub fn set_auto_center(&mut self, on: bool) {
        self.auto_center = on;
    }

    /// Enable/disable classical image enhancement of the displayed frame (display-only;
    /// it never touches the running EMA or the sync loops).
    pub fn set_enhance(&mut self, params: Option<crate::enhance::EnhanceParams>) {
        self.enhance = params;
    }

    /// Enable/disable merging adjacent row pairs in the displayed frame (see
    /// [`merge_row_pairs`]; display-only, like enhancement).
    pub fn set_merge_rows(&mut self, on: bool) {
        self.merge_rows = on;
    }

    /// Latest per-frame sync residual (measured offset minus the loop's prediction).
    pub fn last_sync(&self) -> SyncError {
        self.last_sync
    }

    /// Native samples in one frame.
    pub fn frame_len(&self) -> usize {
        (self.params.sample_rate / self.params.line_rate * self.params.height as f64).ceil()
            as usize
    }

    /// The input stream had a discontinuity (dropped samples, a loop back to the start):
    /// the next frame's raster phase is arbitrary. Keep the averaged image, and accept the
    /// next frame's measured offset unconditionally (bypassing the glitch gate) so it is
    /// registered straight back onto the image. Unlike [`reset`](FramePlayer::reset), the
    /// picture neither jumps nor loses its persistence.
    pub fn resync(&mut self) {
        self.force_resync = true;
    }

    /// Clear accumulated history and loop state (e.g. on loop/seek).
    pub fn reset(&mut self) {
        self.ema = None;
        self.v_loop = crate::sync::TrackingLoop::new(PREDICT_BW, 0.0);
        self.h_loop = crate::sync::TrackingLoop::new(PREDICT_BW, 0.0);
        self.rejected_run = 0;
        self.pending = None;
        self.force_resync = false;
        self.last_sync = SyncError::default();
        self.center_v = None;
        self.center_h = None;
    }

    /// Fold one frame of IQ (needs at least `frame_len` samples), register it by its
    /// measured offset (glitch-gated against the loop prediction), EMA-blend, and return the
    /// display frame.
    pub fn push(&mut self, iq: &[Complex<f32>]) -> Frame {
        let env = envelope(iq);
        let (w, h) = (self.params.width as usize, self.params.height as usize);
        let raw = fold_raw(&env, 0.0, &self.params);

        let a = self.persistence;
        let ema = match self.ema.take() {
            None => raw,
            Some(mut prev) => {
                // Measure this frame's offset from the anchored running image.
                let sv_meas =
                    dm::best_circular_shift_f(&row_profile(&raw, w, h), &row_profile(&prev, w, h));
                let sh_meas =
                    dm::best_circular_shift_f(&col_profile(&raw, w, h), &col_profile(&prev, w, h));
                // Offsets are circular (a frame vertically, a line horizontally): compare
                // with the prediction the short way round.
                let (hp, wp) = (h as f64, w as f64);
                let v_pred = self.v_loop.predict();
                let h_pred = self.h_loop.predict();
                let ev = crate::sync::wrap_signed(sv_meas - v_pred, hp);
                let eh = crate::sync::wrap_signed(sh_meas - h_pred, wp);
                self.last_sync = SyncError {
                    v: ev as f32,
                    h: eh as f32,
                };
                let glitch = ev.abs() > GLITCH_GATE * hp || eh.abs() > GLITCH_GATE * wp;
                let forced = std::mem::take(&mut self.force_resync);
                // A real jump (e.g. samples dropped from the stream) puts consecutive frames
                // at the same new offset, apart from the learned per-frame drift; a one-off
                // glitch does not. So once two rejected frames in a row agree, accept the
                // second immediately. The frame containing the dropout itself is part old,
                // part new phase and is always left out.
                let confirmed = self.pending.is_some_and(|(pv, ph)| {
                    let dv = crate::sync::wrap_signed(sv_meas - (pv + self.v_loop.freq()), hp);
                    let dh = crate::sync::wrap_signed(sh_meas - (ph + self.h_loop.freq()), wp);
                    dv.abs() <= (RESYNC_AGREE * hp).max(1.5)
                        && dh.abs() <= (RESYNC_AGREE * wp).max(1.5)
                });
                if glitch && !forced && !confirmed && self.rejected_run < RESYNC_AFTER {
                    // Implausible jump: leave this frame out of the average entirely (it is
                    // likely corrupt, and if the jump is real, placing it at the prediction
                    // would blend in a misaligned copy) and coast the loops.
                    self.rejected_run += 1;
                    self.pending = Some((sv_meas, sh_meas));
                    self.v_loop.update_wrapped(v_pred, hp);
                    self.h_loop.update_wrapped(h_pred, wp);
                    prev
                } else {
                    if glitch {
                        // A confirmed (or long-persisting) jump is a real re-sync. Re-seed
                        // the loops on it (keeping the learned drift) rather than fighting it.
                        self.v_loop.set_phase(sv_meas - self.v_loop.freq());
                        self.h_loop.set_phase(sh_meas - self.h_loop.freq());
                    }
                    self.rejected_run = 0;
                    self.pending = None;
                    self.v_loop.update_wrapped(sv_meas, hp);
                    self.h_loop.update_wrapped(sh_meas, wp);
                    // Register by the measurement itself, exactly as batch reconstruct does.
                    let off = (sv_meas, sh_meas);
                    for_each_shifted(&raw, w, h, off, &mut prev, |d, s| {
                        *d = *d * a + s * (1.0 - a)
                    });
                    prev
                }
            }
        };

        let mut pixels = if self.merge_rows {
            normalize_u8(&row_pair_mean(&ema, w, h))
        } else {
            normalize_u8(&ema)
        };
        if self.auto_center {
            // Re-center the *display* on the image content (a view transform that never
            // touches the running EMA or the sync loops, so it cannot fight them). The
            // content centroid is estimated circularly (the raster wraps); the pixels are
            // circularly rolled to bring it to the frame center.
            //
            // The averaged image is anchored (frames are registered onto it), so its
            // content does not move; but its activity centroid wanders a few rows/cols as
            // the noise in the average changes. Following that every frame made the
            // picture jitter up and down, so the centering is held and only moves (with
            // hysteresis) when the content has really shifted, e.g. after a reset.
            let (cv, ch) = content_centroid(&ema, w, h);
            let hold = |held: Option<f64>, c: f64, n: f64| match held {
                Some(p) if crate::sync::wrap_signed(c - p, n).abs() <= n * CENTER_HYSTERESIS => p,
                _ => c,
            };
            let sv = hold(self.center_v, cv, h as f64);
            let sh = hold(self.center_h, ch, w as f64);
            self.center_v = Some(sv);
            self.center_h = Some(sh);
            let dv = (h as f64 / 2.0 - sv).round() as isize;
            let dh = (w as f64 / 2.0 - sh).round() as isize;
            if dv != 0 || dh != 0 {
                pixels = roll_u8(&pixels, w, h, dv, dh);
            }
        }
        self.ema = Some(ema);
        if let Some(ep) = self.enhance {
            pixels = crate::enhance::enhance_gray(&pixels, w, h, &ep);
        }
        Frame {
            width: self.params.width,
            height: self.params.height,
            pixels,
        }
    }
}

/// Bandwidth of the prediction-only tracking loops (the gate's reference, not the
/// registration): fast enough to learn a free-running raster's drift in a few frames.
const PREDICT_BW: f64 = 0.3;
/// Glitch-gate tolerance, as a fraction of the frame (rows) / line (cols): a frame whose
/// measured offset is further than this from the loop's prediction is left out of the
/// average. Normal frame-to-frame residuals are a fraction of a row and a few columns
/// (well under 1%); a typical glitch is a few percent of the frame.
const GLITCH_GATE: f64 = 0.04;
/// Auto-center re-centers only when the content centroid has moved more than this fraction
/// of the frame/line from the held center (absorbs the centroid's noise wander).
const CENTER_HYSTERESIS: f64 = 0.06;
/// Two consecutive rejected frames whose offsets agree within this fraction of the
/// frame/line (at least 1.5 rows/cols) confirm a real jump.
const RESYNC_AGREE: f64 = 0.005;
/// Fallback: consecutive gated frames after which a jump is accepted even if the
/// measurements never agreed (so playback cannot stall on a changed picture).
const RESYNC_AFTER: u32 = 3;

/// Re-center a reconstructed frame on its content: circularly roll it so the image (rather
/// than the blanking interval) sits in the middle. The fold starts at an arbitrary sample,
/// so without this a still frame typically shows its halves swapped around a noise band.
pub fn center_on_content(frame: &Frame) -> Frame {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let img: Vec<f32> = frame.pixels.iter().map(|&v| v as f32).collect();
    let (cv, ch) = content_centroid(&img, w, h);
    let dv = (h as f64 / 2.0 - cv).round() as isize;
    let dh = (w as f64 / 2.0 - ch).round() as isize;
    Frame {
        width: frame.width,
        height: frame.height,
        pixels: roll_u8(&frame.pixels, w, h, dv, dh),
    }
}

/// Merge adjacent row pairs: each output row is the mean of itself and the row below
/// (circularly, so the result is the same size and the raster's wrap is respected), then
/// the contrast is re-stretched.
///
/// Some sources emit alternate scan lines differently (in the reference capture the even
/// and odd lines show the same scene but with different brightness mapping and contrast:
/// lines two apart correlate ~0.95, adjacent lines ~0.02), which shows as fine horizontal
/// stripes. This is in the signal, not the processing, so it cannot be registered away;
/// averaging each line with its neighbour removes the stripes and keeps detail from both
/// line sets, at the cost of a little vertical resolution. Opt-in.
pub fn merge_row_pairs(frame: &Frame) -> Frame {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let img: Vec<f32> = frame.pixels.iter().map(|&v| v as f32).collect();
    Frame {
        width: frame.width,
        height: frame.height,
        pixels: normalize_u8(&row_pair_mean(&img, w, h)),
    }
}

/// `out[r] = (img[r] + img[(r + 1) % h]) / 2`, row by row.
fn row_pair_mean(img: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; img.len()];
    if w == 0 || h == 0 {
        return out;
    }
    out.par_chunks_mut(w).enumerate().for_each(|(r, line)| {
        let a = &img[r * w..r * w + w];
        let n = (r + 1) % h;
        let b = &img[n * w..n * w + w];
        for ((o, &x), &y) in line.iter_mut().zip(a).zip(b) {
            *o = 0.5 * (x + y);
        }
    });
    out
}

/// Circular centroid (row, col) of the image's *activity* (absolute deviation from the
/// mean), each computed as a circular mean so a wrap-around active region is handled.
fn content_centroid(img: &[f32], w: usize, h: usize) -> (f64, f64) {
    let mean = img.iter().sum::<f32>() / img.len().max(1) as f32;
    // Same per-element accumulation order as a serial row-major sweep (each row sum runs
    // left to right, each column sum top to bottom), just split across threads.
    let row_e: Vec<f64> = (0..h)
        .into_par_iter()
        .map(|r| {
            img[r * w..r * w + w]
                .iter()
                .fold(0f64, |acc, &v| acc + (v - mean).abs() as f64)
        })
        .collect();
    let mut col_e = vec![0f64; w];
    col_e
        .par_chunks_mut(64)
        .enumerate()
        .for_each(|(chunk, sums)| {
            let c0 = chunk * 64;
            for r in 0..h {
                let line = &img[r * w + c0..r * w + c0 + sums.len()];
                for (s, &v) in sums.iter_mut().zip(line) {
                    *s += (v - mean).abs() as f64;
                }
            }
        });
    (circular_mean(&row_e), circular_mean(&col_e))
}

/// Circular mean position of a nonnegative weight distribution over indices `0..n`,
/// returned in `[0, n)`. Robust to a distribution that straddles the wrap boundary.
fn circular_mean(weights: &[f64]) -> f64 {
    let n = weights.len();
    if n == 0 {
        return 0.0;
    }
    let (mut sx, mut sy) = (0f64, 0f64);
    for (i, &wgt) in weights.iter().enumerate() {
        let ang = std::f64::consts::TAU * i as f64 / n as f64;
        sx += wgt * ang.cos();
        sy += wgt * ang.sin();
    }
    if sx == 0.0 && sy == 0.0 {
        return 0.0;
    }
    let a = sy.atan2(sx).rem_euclid(std::f64::consts::TAU);
    a / std::f64::consts::TAU * n as f64
}

/// Circularly shift a grayscale image by `(dv, dh)` rows/cols (wrapping both axes).
fn roll_u8(src: &[u8], w: usize, h: usize, dv: isize, dh: isize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    if w == 0 || h == 0 {
        return out;
    }
    // out[r][c] = src[(r - dv) mod h][(c - dh) mod w]: each output row is its source row
    // rotated right by dh, i.e. two contiguous copies.
    let k = dh.rem_euclid(w as isize) as usize;
    out.par_chunks_mut(w).enumerate().for_each(|(r, line)| {
        let sr = (r as isize - dv).rem_euclid(h as isize) as usize;
        let row = &src[sr * w..sr * w + w];
        line[k..].copy_from_slice(&row[..w - k]);
        line[..k].copy_from_slice(&row[w - k..]);
    });
    out
}

/// Percentile-clipped contrast normalization to 0..=255.
fn normalize_u8(a: &[f32]) -> Vec<u8> {
    if a.is_empty() {
        return Vec::new();
    }
    // The 1st/99th percentile values, found by selection (O(n)) rather than a full sort:
    // the same elements a sort would put at those indices.
    let cmp = |x: &f32, y: &f32| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    let mut scratch = a.to_vec();
    let n = scratch.len();
    let lo_i = (n as f64 * 0.01) as usize;
    let hi_i = ((n as f64 * 0.99) as usize).min(n - 1);
    let hi = *scratch.select_nth_unstable_by(hi_i, cmp).1;
    // Everything before index hi_i is <= hi, so the lower percentile lies in that prefix.
    let lo = *scratch[..=hi_i].select_nth_unstable_by(lo_i, cmp).1;
    let span = (hi - lo).max(1e-6);
    a.par_iter()
        .map(|&v| (((v - lo) / span) * 255.0).clamp(0.0, 255.0) as u8)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> RasterParams {
        RasterParams {
            sample_rate: 1_000_000.0,
            line_rate: 10_000.0,
            height: 50,
            width: 40,
        }
    }

    /// A frame's worth of IQ with a fixed per-position pattern (a vertical ramp in rows).
    fn frame_iq(p: &RasterParams) -> Vec<Complex<f32>> {
        let n = (p.sample_rate / p.line_rate * p.height as f64).ceil() as usize + 4;
        let spl = p.sample_rate / p.line_rate;
        (0..n)
            .map(|i| {
                let row = (i as f64 / spl) as usize;
                Complex::new(1.0 + row as f32 * 0.1, 0.0)
            })
            .collect()
    }

    #[test]
    fn frame_player_outputs_sized_frame() {
        let p = params();
        let iq = frame_iq(&p);
        let mut fp = FramePlayer::new(p, 0.5);
        let f = fp.push(&iq);
        assert_eq!(f.width, p.width);
        assert_eq!(f.height, p.height);
        assert_eq!(f.pixels.len(), (p.width * p.height) as usize);
    }

    #[test]
    fn frame_player_is_stable_on_identical_frames() {
        // Feeding the same frame repeatedly must converge, not drift: the registered EMA
        // of identical frames stays identical.
        let p = params();
        let iq = frame_iq(&p);
        let mut fp = FramePlayer::new(p, 0.8);
        let first = fp.push(&iq).pixels;
        let mut last = first.clone();
        for _ in 0..5 {
            last = fp.push(&iq).pixels;
        }
        let diff: u32 = first
            .iter()
            .zip(&last)
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs())
            .sum();
        assert!(diff <= first.len() as u32, "excess drift: {diff}");
    }

    #[test]
    fn deshear_recovers_true_line_rate() {
        // Synthetic raster with a single bright vertical bar (strong vertical structure)
        // whose true line rate is 10 kHz. A line-rate error shears the bar; de-shear
        // should walk a mistuned start rate back to ~10 kHz.
        let sample_rate = 1_000_000.0;
        let lr_true = 10_000.0;
        let h = 48usize;
        let spl = sample_rate / lr_true; // 100
        let n = (spl * h as f64 * 40.0) as usize;
        let iq: Vec<Complex<f32>> = (0..n)
            .map(|i| {
                let fi = (i as f64 % spl) / spl; // fraction across the line
                let row = ((i as f64 / spl) as usize) % h;
                let bar = if (0.40..0.48).contains(&fi) { 2.5 } else { 0.4 };
                // Row-dependent brightness gives the vertical-roll aligner something to lock.
                let v = bar * (1.0 + 0.4 * (std::f64::consts::TAU * row as f64 / h as f64).sin());
                Complex::new(v as f32, 0.0)
            })
            .collect();
        let p = RasterParams {
            sample_rate,
            line_rate: 10_080.0, // start 0.8% high (sheared)
            height: h as u32,
            width: 100,
        };
        let got = deshear_line_rate(&iq, &p, 0.01, 40);
        assert!(
            (got - lr_true).abs() < 20.0,
            "deshear got {got}, want ~{lr_true}"
        );
    }

    #[test]
    fn circular_mean_centers_and_wraps() {
        // A blob around index 5 of 10 -> centroid ~5.
        let mut w = vec![0.0; 10];
        w[4] = 1.0;
        w[5] = 2.0;
        w[6] = 1.0;
        assert!((circular_mean(&w) - 5.0).abs() < 0.3);
        // A blob straddling the wrap (indices 9,0,1) -> centroid ~0, not ~5.
        let mut w2 = vec![0.0; 10];
        w2[9] = 1.0;
        w2[0] = 2.0;
        w2[1] = 1.0;
        let c = circular_mean(&w2);
        assert!(c < 0.4 || c > 9.6, "wrap centroid off: {c}");
    }

    #[test]
    fn auto_center_moves_blob_to_middle() {
        let (w, h) = (40usize, 50usize);
        // A bright square in the top-left quadrant of an otherwise dark frame.
        let mut img = vec![0.1f32; w * h];
        for r in 4..12 {
            for c in 4..12 {
                img[r * w + c] = 5.0;
            }
        }
        let (cv, ch) = content_centroid(&img, w, h);
        assert!(
            cv < h as f64 / 2.0 && ch < w as f64 / 2.0,
            "blob should start off-center"
        );
        let px = normalize_u8(&img);
        let dv = (h as f64 / 2.0 - cv).round() as isize;
        let dh = (w as f64 / 2.0 - ch).round() as isize;
        let rolled = roll_u8(&px, w, h, dv, dh);
        // The brightest region is now near the center.
        let (mut sr, mut sc, mut sw) = (0f64, 0f64, 0f64);
        for r in 0..h {
            for c in 0..w {
                let v = rolled[r * w + c] as f64;
                sr += v * r as f64;
                sc += v * c as f64;
                sw += v;
            }
        }
        assert!((sr / sw - h as f64 / 2.0).abs() < 4.0);
        assert!((sc / sw - w as f64 / 2.0).abs() < 4.0);
    }

    /// IQ for one frame of a two-block test pattern, offset by `(dv, dx)`: `dv` rows and
    /// `dx` of a line (fraction), wrapping in both axes.
    fn pattern_frame_iq(p: &RasterParams, dv: f64, dx: f64) -> Vec<Complex<f32>> {
        let spl = p.sample_rate / p.line_rate;
        let h = p.height as f64;
        let n = (spl * h).ceil() as usize + 4;
        (0..n)
            .map(|i| {
                let r = ((i as f64 / spl).floor() - dv).rem_euclid(h);
                let x = ((i as f64 % spl) / spl - dx).rem_euclid(1.0);
                let lit = ((10.0..25.0).contains(&r) && (0.2..0.5).contains(&x))
                    || ((30.0..35.0).contains(&r) && (0.6..0.9).contains(&x));
                Complex::new(if lit { 3.0 } else { 0.5 }, 0.0)
            })
            .collect()
    }

    fn corr_u8(a: &[u8], b: &[u8]) -> f64 {
        let n = a.len() as f64;
        let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
        let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
        let (mut s, mut sa, mut sb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64 - ma, y as f64 - mb);
            s += x * y;
            sa += x * x;
            sb += y * y;
        }
        s / (sa * sb).sqrt()
    }

    #[test]
    fn frame_player_stays_sharp_on_drifting_raster() {
        // A free-running raster drifts every frame (here 3 rows and 3% of a line). With
        // high persistence the average must stay registered on the first frame instead of
        // smearing (the old loop-filtered registration lagged the drift and blurred).
        let p = params();
        let mut fp = FramePlayer::new(p, 0.9);
        let first = fp.push(&pattern_frame_iq(&p, 0.0, 0.0)).pixels;
        let mut last = first.clone();
        for k in 1..60 {
            last = fp
                .push(&pattern_frame_iq(&p, 3.0 * k as f64, 0.03 * k as f64))
                .pixels;
        }
        let c = corr_u8(&first, &last);
        assert!(c > 0.9, "drifting average smeared: corr {c:.3}");
    }

    #[test]
    fn frame_player_skips_glitch_then_resyncs() {
        let p = params();
        let mut fp = FramePlayer::new(p, 0.8);
        let steady = pattern_frame_iq(&p, 0.0, 0.0);
        let jumped = pattern_frame_iq(&p, 20.0, 0.0); // 40% of the frame: far outside gate
        for _ in 0..5 {
            fp.push(&steady);
        }
        let before = fp.push(&steady).pixels;
        // A one-off jump is left out of the average entirely.
        let during = fp.push(&jumped).pixels;
        assert_eq!(before, during, "glitch frame was blended in");
        assert!(fp.last_sync().v.abs() > 10.0);
        let after = fp.push(&steady).pixels;
        assert!(corr_u8(&before, &after) > 0.99);
        // A jump that persists is accepted as a real re-sync: the first jumped frame is
        // left out; the second agrees with it and is accepted, re-seeding the loops, so the
        // third already lands on the prediction (the old 3-frame rule would still reject it).
        let held = fp.push(&jumped).pixels;
        assert_eq!(after, held, "first jumped frame was blended in");
        fp.push(&jumped);
        fp.push(&jumped);
        assert!(
            fp.last_sync().v.abs() < 1.0,
            "not re-synced by the third jumped frame: residual {}",
            fp.last_sync().v
        );
    }

    #[test]
    fn dropout_frame_with_partial_offset_costs_two_frames() {
        // A dropout mid-frame gives one frame measured at an in-between offset, then
        // steady frames at the new one: leave out the partial frame and the first new one,
        // accept the second (it agrees with the first), never blending a mismatched frame.
        let p = params();
        let mut fp = FramePlayer::new(p, 0.8);
        let steady = pattern_frame_iq(&p, 0.0, 0.0);
        let new = pattern_frame_iq(&p, 16.0, 0.0);
        for _ in 0..6 {
            fp.push(&steady);
        }
        let base = fp.push(&steady).pixels;
        assert_eq!(base, fp.push(&pattern_frame_iq(&p, 8.0, 0.0)).pixels);
        assert_eq!(base, fp.push(&new).pixels);
        let accepted = fp.push(&new).pixels;
        assert!(
            corr_u8(&base, &accepted) > 0.99,
            "re-synced frame misaligned"
        );
        fp.push(&new);
        assert!(
            fp.last_sync().v.abs() < 1.0,
            "second agreeing frame was not accepted: residual {}",
            fp.last_sync().v
        );
    }

    #[test]
    fn center_on_content_unsplits_frame() {
        // Content straddling the top/bottom wrap (as a fold starting mid-picture gives)
        // is rolled back into one piece in the middle.
        let (w, h) = (20usize, 40usize);
        let mut px = vec![10u8; w * h];
        for r in (0..8).chain(32..40) {
            for c in 5..15 {
                px[r * w + c] = 250;
            }
        }
        let f = center_on_content(&Frame {
            width: w as u32,
            height: h as u32,
            pixels: px,
        });
        let lit: Vec<usize> = (0..h).filter(|&r| f.pixels[r * w + 10] == 250).collect();
        assert_eq!(lit.len(), 16);
        assert_eq!(lit[15] - lit[0], 15, "content still split: rows {lit:?}");
        assert!(
            (lit[0] as isize - 12).abs() <= 1,
            "not centered: rows {lit:?}"
        );
    }

    /// A continuous stream whose raster has `true_h` lines per frame (the two-block
    /// pattern, plus a little deterministic per-sample noise when `noise` is set).
    fn pattern_stream(
        p: &RasterParams,
        true_h: u32,
        frames: usize,
        noise: f32,
    ) -> Vec<Complex<f32>> {
        let spl = p.sample_rate / p.line_rate;
        let n = (spl * true_h as f64 * frames as f64) as usize;
        let mut seed = 0x2545_f491u32;
        (0..n)
            .map(|i| {
                let r = (i as f64 / spl).floor().rem_euclid(true_h as f64);
                let x = (i as f64 % spl) / spl;
                let lit = ((10.0..25.0).contains(&r) && (0.2..0.5).contains(&x))
                    || ((30.0..35.0).contains(&r) && (0.6..0.9).contains(&x));
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let nz = noise * ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5);
                Complex::new(if lit { 3.0 } else { 0.5 } + nz, 0.0)
            })
            .collect()
    }

    #[test]
    fn refine_height_corrects_a_few_lines_either_way() {
        let p = params(); // 100 samples/line
        let iq = pattern_stream(&p, 50, 16, 0.0);
        for start in [46u32, 50, 53, 55] {
            let got = refine_height(&iq, p.sample_rate, p.line_rate, start);
            assert_eq!(got, 50, "refine from {start} gave {got}");
        }
    }

    #[test]
    fn auto_center_holds_still_on_a_noisy_stationary_picture() {
        // The averaged image is anchored, so the centered display must not move frame to
        // frame even though noise makes the content centroid wander.
        let p = params();
        let iq = pattern_stream(&p, 50, 40, 4.0);
        let mut fp = FramePlayer::new(p, 0.85);
        fp.set_auto_center(true);
        let flen = fp.frame_len();
        let (w, h) = (p.width as usize, p.height as usize);
        let mut prev: Option<Vec<f32>> = None;
        for k in 0..38 {
            let f = fp.push(&iq[k * 5000..k * 5000 + flen]);
            let cur: Vec<f32> = f.pixels.iter().map(|&v| v as f32).collect();
            if let (Some(pr), true) = (&prev, k > 3) {
                let dv =
                    dm::best_circular_shift_f(&row_profile(&cur, w, h), &row_profile(pr, w, h));
                let dh =
                    dm::best_circular_shift_f(&col_profile(&cur, w, h), &col_profile(pr, w, h));
                assert!(
                    dv.abs() < 0.5 && dh.abs() < 0.5,
                    "display moved ({dv:.2}, {dh:.2}) at {k}"
                );
            }
            prev = Some(cur);
        }
    }

    #[test]
    fn resync_keeps_the_picture_across_a_stream_gap() {
        let p = params();
        let mut fp = FramePlayer::new(p, 0.8);
        let steady = pattern_frame_iq(&p, 0.0, 0.0);
        for _ in 0..6 {
            fp.push(&steady);
        }
        let before = fp.push(&steady).pixels;
        // After a gap the raster phase is arbitrary (here a 40%-of-frame roll, far past
        // the glitch gate); resync must register it straight back onto the image.
        fp.resync();
        let after = fp.push(&pattern_frame_iq(&p, 20.0, 0.37)).pixels;
        let c = corr_u8(&before, &after);
        assert!(c > 0.98, "picture lost across the gap: corr {c:.3}");
    }

    #[test]
    fn fast_paths_match_reference_bit_for_bit() {
        let (w, h) = (37usize, 23usize);
        let img: Vec<f32> = (0..w * h)
            .map(|i| ((i * 2_654_435_761usize) % 1009) as f32 / 97.0)
            .collect();
        // Resampling: for_each_shifted == per-pixel sample_wrap, incl. negative/large shifts.
        for &(sv, sh) in &[(0.0, 0.0), (3.25, -7.5), (-40.7, 101.3), (0.999, 36.001)] {
            let mut fast = vec![0f32; w * h];
            for_each_shifted(&img, w, h, (sv, sh), &mut fast, |d, v| *d = v);
            for r in 0..h {
                for c in 0..w {
                    let want = sample_wrap(&img, w, h, r as f64 + sv, c as f64 + sh);
                    assert_eq!(
                        fast[r * w + c].to_bits(),
                        want.to_bits(),
                        "({sv},{sh}) at {r},{c}"
                    );
                }
            }
        }
        // normalize_u8: selection gives the same percentiles as a full sort.
        let mut sorted = img.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = sorted.len();
        let (lo, hi) = (
            sorted[(n as f64 * 0.01) as usize],
            sorted[(n as f64 * 0.99) as usize],
        );
        let span = (hi - lo).max(1e-6);
        let want: Vec<u8> = img
            .iter()
            .map(|&v| (((v - lo) / span) * 255.0).clamp(0.0, 255.0) as u8)
            .collect();
        assert_eq!(normalize_u8(&img), want);
        // roll_u8: slice rotation == per-pixel wrapped indexing.
        let px = normalize_u8(&img);
        for &(dv, dh) in &[(0isize, 0isize), (5, -3), (-30, 80), (23, 37)] {
            let fast = roll_u8(&px, w, h, dv, dh);
            for r in 0..h {
                for c in 0..w {
                    let sr = (r as isize - dv).rem_euclid(h as isize) as usize;
                    let sc = (c as isize - dh).rem_euclid(w as isize) as usize;
                    assert_eq!(fast[r * w + c], px[sr * w + sc]);
                }
            }
        }
    }

    #[test]
    fn refine_line_rate_drift_recovers_true_rate_and_ignores_noise() {
        let p = params(); // 1 MS/s, true line rate 10 kHz (100 samples/line), 50 lines
        let iq = pattern_stream(&p, 50, 16, 0.0);
        // Off by +-0.01% (half a sample of frame-length error per frame): pulled back.
        for rel in [1e-4, -1e-4, 3e-5] {
            let start = p.line_rate * (1.0 + rel);
            let got = refine_line_rate_drift(&iq, p.sample_rate, start, 50);
            assert!(
                (got - p.line_rate).abs() < p.line_rate * 2e-6,
                "from {start} got {got}, want ~{}",
                p.line_rate
            );
        }
        // Already right: left alone.
        let got = refine_line_rate_drift(&iq, p.sample_rate, p.line_rate, 50);
        assert!((got - p.line_rate).abs() < p.line_rate * 1e-6);
        // No picture at all (pure noise): no consistent drift, so no change.
        let mut seed = 0x1234_5678u32;
        let noise: Vec<Complex<f32>> = (0..iq.len())
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                Complex::new(1.0 + (seed >> 8) as f32 / (1u32 << 24) as f32, 0.0)
            })
            .collect();
        let start = p.line_rate * (1.0 + 1e-4);
        assert_eq!(
            refine_line_rate_drift(&noise, p.sample_rate, start, 50),
            start
        );
    }

    #[test]
    fn merge_row_pairs_removes_alternating_stripes() {
        // A smooth horizontal ramp, with every other row brightened (the stripe pattern).
        let (w, h) = (40usize, 31usize);
        let mut px = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                px[r * w + c] = (c * 4) as u8 + if r % 2 == 0 { 60 } else { 0 };
            }
        }
        let f = Frame {
            width: w as u32,
            height: h as u32,
            pixels: px,
        };
        let m = merge_row_pairs(&f);
        assert_eq!(
            (m.width, m.height, m.pixels.len()),
            (f.width, f.height, w * h)
        );
        // Away from the wrap (odd height puts two even rows together there), adjacent
        // rows are now identical: the stripes are gone, the ramp is kept.
        for r in 0..h - 2 {
            assert_eq!(
                m.pixels[r * w..r * w + w],
                m.pixels[(r + 1) * w..(r + 2) * w]
            );
        }
        assert!(m.pixels[w - 1] > m.pixels[0] + 100, "ramp contrast kept");
    }
}
