//! Automatic timing detection: frame rate, line rate, and total line count.
//!
//! This is a Rust port of the `tempest_params.py` prototype. Method:
//!   1. Take the amplitude envelope `|z|` of the I/Q and remove its mean.
//!   2. Box-decimate so the FFT is long but cheap, keeping Nyquist above `line_max`.
//!   3. Frame rate = strongest low-frequency peak (blanking periodicity).
//!   4. Score every integer line count by comb energy at `height*fps` and harmonics.
//!   5. Promote the higher octave when a strong half-rate comb is present
//!      (odd-/interlaced-line sources leak a comb at half the true line rate).
//!   6. Correct the height in the time domain: a wrong line count makes the folded raster
//!      roll by exactly the error each frame ([`crate::raster::refine_height`]).
//!   7. Correct the line rate in the time domain: a slightly wrong rate makes each frame
//!      drift sideways by the frame-length error ([`crate::raster::refine_line_rate_drift`]).

use num_complex::Complex;
use tempest_dsp_math as dm;

use crate::types::{Candidate, DetectedParams};

/// Tunable search bounds for detection.
#[derive(Clone, Copy, Debug)]
pub struct DetectOpts {
    pub line_min: f64,
    pub line_max: f64,
    pub frame_min: f64,
    pub frame_max: f64,
    /// Display aspect (W:H) used for the cosmetic `disp_width` suggestion.
    pub aspect: f64,
}

impl Default for DetectOpts {
    fn default() -> Self {
        DetectOpts {
            line_min: 10_000.0,
            line_max: 150_000.0,
            frame_min: 8.0,
            frame_max: 145.0,
            aspect: 4.0 / 3.0,
        }
    }
}

struct Spectrum {
    spec: Vec<f32>,
    fsd: f64,
    len: usize,
    floor: f32,
}

impl Spectrum {
    fn bin(&self, f: f64) -> usize {
        let b = (f * self.len as f64 / self.fsd).round();
        if b < 0.0 {
            0
        } else {
            (b as usize).min(self.spec.len().saturating_sub(1))
        }
    }

    fn freq(&self, bin_f: f32) -> f64 {
        bin_f as f64 * self.fsd / self.len as f64
    }

    /// Peak frequency and SNR in `[lo, hi]`.
    fn peak_in(&self, lo: f64, hi: f64) -> Option<(f64, f32)> {
        let (l, h) = (self.bin(lo), self.bin(hi));
        let k = dm::argmax_range(&self.spec, l, h + 1)?;
        let f = self.freq(dm::parabolic_peak(&self.spec, k));
        Some((f, self.spec[k] / self.floor))
    }

    /// Max comb energy (÷ floor) within ±`bw` Hz of `f`.
    fn line_at(&self, f: f64, bw: f64) -> f32 {
        if f <= 0.0 {
            return 0.0;
        }
        let lo = self.bin(f - bw);
        let hi = self.bin(f + bw);
        if lo >= self.spec.len() {
            return 0.0;
        }
        let peak = self.spec[lo..=hi.min(self.spec.len() - 1)]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        peak / self.floor
    }
}

fn build_spectrum(iq: &[Complex<f32>], sample_rate: f64, opts: &DetectOpts) -> Option<Spectrum> {
    if iq.len() < 1 << 14 {
        return None;
    }
    // Envelope, mean-removed.
    let mut env: Vec<f32> = iq.iter().map(|c| c.norm()).collect();
    let mean = env.iter().sum::<f32>() / env.len() as f32;
    for e in &mut env {
        *e -= mean;
    }

    // Decimate so Nyquist stays above line_max.
    let d = ((sample_rate / (2.6 * opts.line_max)) as usize).max(1);
    let ed = dm::decimate_mean(&env, d);
    let fsd = sample_rate / d as f64;

    let l = dm::prev_pow2(ed.len());
    if l < 1 << 12 {
        return None;
    }
    let spec = dm::power_spectrum(&ed[..l]);

    // Noise floor = median over the line band.
    let lo = (opts.line_min * 0.5 * l as f64 / fsd) as usize;
    let hi = ((opts.line_max * l as f64 / fsd) as usize).min(spec.len());
    let floor = if lo < hi {
        dm::median(&spec[lo..hi]).max(1e-20)
    } else {
        1e-20
    };

    Some(Spectrum {
        spec,
        fsd,
        len: l,
        floor,
    })
}

/// Convert a linear power-ratio SNR (as carried in [`DetectedParams::comb_snr`] and
/// [`crate::ScanHit::comb_snr`]) to decibels, for display.
pub fn snr_db(ratio: f32) -> f32 {
    10.0 * ratio.max(1e-12).log10()
}

/// Inverse of [`snr_db`]: a dB SNR back to the linear power ratio the detector compares.
pub fn snr_ratio(db: f32) -> f32 {
    10f32.powf(db / 10.0)
}

/// A downsampled envelope spectrum for the diagnostics display.
///
/// `mags_db` are evenly spaced over `[0, max_hz]` in dB above the noise floor (each
/// bucket holds the peak of the underlying bins, so comb teeth survive downsampling).
pub struct SpectrumView {
    pub max_hz: f64,
    pub mags_db: Vec<f32>,
    /// Chosen line rate to mark (0.0 = none).
    pub line_rate_hz: f64,
}

/// Build a compact envelope spectrum for plotting in the GUI.
pub fn display_spectrum(
    iq: &[Complex<f32>],
    sample_rate: f64,
    opts: &DetectOpts,
) -> Option<SpectrumView> {
    let sp = build_spectrum(iq, sample_rate, opts)?;
    let max_hz = opts.line_max.min(sp.fsd / 2.0 * 0.99);
    let n = 600usize;
    let native_bw = sp.fsd / sp.len as f64;
    let bucket = (max_hz / n as f64).max(native_bw);
    let mags_db: Vec<f32> = (0..n)
        .map(|i| {
            let f = max_hz * i as f64 / (n - 1) as f64;
            let ratio = sp.line_at(f.max(1.0), bucket);
            (10.0 * (ratio.max(1e-3) as f64).log10()) as f32
        })
        .collect();
    Some(SpectrumView {
        max_hz,
        mags_db,
        line_rate_hz: 0.0,
    })
}

/// Detect timing parameters from a window of baseband I/Q.
pub fn detect(
    iq: &[Complex<f32>],
    sample_rate: f64,
    opts: &DetectOpts,
) -> anyhow::Result<DetectedParams> {
    let sp = build_spectrum(iq, sample_rate, opts)
        .ok_or_else(|| anyhow::anyhow!("capture window too short to analyze"))?;

    let (frame_rate, frame_snr) = sp
        .peak_in(opts.frame_min, opts.frame_max)
        .ok_or_else(|| anyhow::anyhow!("no frame-rate peak found"))?;

    // Find comb teeth (strong local maxima), merge clusters within 200 Hz.
    let nyq = sp.fsd / 2.0;
    let hi = opts.line_max.min(nyq * 0.95);
    let (bl, bh) = (sp.bin(opts.line_min), sp.bin(hi));
    let thr = 300.0 * sp.floor;
    let mut teeth: Vec<(f64, f32)> = Vec::new();
    for k in bl..bh.min(sp.spec.len().saturating_sub(1)) {
        if k == 0 {
            continue;
        }
        let v = sp.spec[k];
        if v > thr && v >= sp.spec[k - 1] && v >= sp.spec[k + 1] {
            let f = sp.freq(dm::parabolic_peak(&sp.spec, k));
            let snr = v / sp.floor;
            match teeth.last_mut() {
                Some(last) if (f - last.0).abs() < 200.0 => {
                    if snr > last.1 {
                        *last = (f, snr);
                    }
                }
                _ => teeth.push((f, snr)),
            }
        }
    }
    anyhow::ensure!(!teeth.is_empty(), "no line-rate comb found in range");
    let comb_snr = teeth.iter().map(|t| t.1).fold(0.0f32, f32::max);

    // Score each measured comb tooth as a candidate *line rate* by its harmonic sum.
    // Probing the real tooth frequencies (not height*fps) makes this immune to the
    // small frame-rate measurement error that would otherwise shift the probe off the
    // comb. A tooth and its subharmonic score similarly; the octave is resolved below.
    let harmonic_sum = |l: f64| -> f32 { (1..=6).map(|k| sp.line_at(k as f64 * l, 5.0)).sum() };
    let mut cands: Vec<(f64, f32)> = teeth
        .iter()
        .filter(|&&(f, _)| f >= opts.line_min * 0.9)
        .map(|&(f, _)| (f, harmonic_sum(f)))
        .collect();
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    anyhow::ensure!(!cands.is_empty(), "no usable line-rate candidate");

    // Octave resolution. The single strongest tooth is usually a frame-comb *sideband*
    // (an exact integer x fps), which hides the odd-line case. So refine the candidate to
    // the power-weighted centroid of its local picket fence (±~1 frame spacing): for an
    // odd/interlaced-line source that centroid lands on a half-integer x fps, meaning the
    // tooth is at half the true line rate -> use 2x.
    let tooth = cands[0].0;
    // Derive a frame rate *consistent with the sharp tooth* (tooth / integer). The
    // octave test below then measures the centroid's offset *from the tooth*, so it is
    // insensitive to the absolute frame-rate measurement error (which, multiplied by a
    // large line count, would otherwise swamp the half-integer signal).
    let h_tooth = (tooth / frame_rate).round().max(1.0);
    let frame_ref = tooth / h_tooth;

    let cwin = (1.6 * frame_ref).max(10.0);
    let center = {
        let (lo, hi) = (
            sp.bin(tooth - cwin),
            sp.bin(tooth + cwin).min(sp.spec.len() - 1),
        );
        let (num, den) = (lo..=hi).fold((0.0f64, 0.0f64), |(n, d), k| {
            let p = sp.spec[k] as f64;
            (n + sp.freq(k as f32) * p, d + p)
        });
        if den > 0.0 {
            num / den
        } else {
            tooth
        }
    };
    let frac = {
        let h = center / frame_ref;
        h - h.floor()
    };
    let mut line = if frac > 0.35 && frac < 0.65 {
        2.0 * center // odd/interlaced: tooth is at half the true line rate
    } else {
        tooth // even-line: trust the sharp tooth frequency
    };
    // Snap to the actual spectral line under the estimate. Every line sits on a multiple
    // of the frame rate, so neighbours are only ~1 fps apart: search ±fps/2 of the raw
    // spectrum (not the merged `teeth`, which keep one tooth per 200 Hz cluster and so
    // can hand back a frame sideband a full fps away; a line-rate error of one fps
    // shears the raster by a whole frame-length and is beyond the drift refinement).
    {
        let half = 0.5 * frame_rate.max(frame_ref);
        let (lo, hi) = (
            sp.bin(line - half),
            sp.bin(line + half).min(sp.spec.len() - 1),
        );
        if let Some(k) = dm::argmax_range(&sp.spec, lo, hi + 1) {
            if sp.spec[k] > thr {
                line = sp.freq(dm::parabolic_peak(&sp.spec, k));
            }
        }
    }
    // Pick the line rate by harmonic consistency. Everything in the spectrum sits on a
    // multiple of the frame rate, so the line rate's neighbours (`L ± fps`) are spectral
    // lines too, and screen content can make one of them the brightest: a diagonal edge
    // puts an envelope line exactly one fps above the line rate. That line can outrank
    // the comb, hide the true tooth from `teeth` (so the strongest candidate is `2L`), or
    // skew the centroid test above. What singles out the true line rate is that its
    // harmonics land on the main line of each harmonic cluster, *across the whole comb*:
    // a sideband `L + jF` probes `kL + kjF`, drifting off the clusters' main lines; `2L`
    // never probes the odd harmonics; and the half-rate tooth of an odd-line source
    // (`L/2 ± F/2`) has even harmonics `kL ± kF/2` that miss the line-rate clusters.
    // So each significant cluster scores +1/2 when the probe is its main line and down to
    // -1/2 when the probe misses it, and the best-scoring nearby tooth wins.
    {
        let f = frame_ref;
        let limit = nyq * 0.95;
        // How far (in fps) a candidate may sit from the truth; sets the cluster windows.
        const R: f64 = 3.5;
        let peak_near = |g: f64, half: f64| -> f32 {
            let (lo, hi) = (sp.bin(g - half), sp.bin(g + half).min(sp.spec.len() - 1));
            dm::argmax_range(&sp.spec, lo, hi + 1).map_or(0.0, |k| sp.spec[k])
        };
        let consistency = |c: f64| -> f32 {
            (1..=8)
                .map(|k| k as f64)
                .take_while(|k| k * c < limit)
                .map(|k| {
                    let g = k * c;
                    let cluster = peak_near(g, (k * R + 0.5) * f);
                    if cluster <= thr {
                        return 0.0; // nothing there to explain
                    }
                    // Amplitude ratio of the probed line to the cluster's main line.
                    (peak_near(g, 0.25 * f) / cluster).sqrt() - 0.5
                })
                .sum()
        };
        let base = consistency(line);
        let mut best = (line, base);
        for anchor in [0.5 * tooth, tooth, 2.0 * tooth] {
            for j in -3..=3 {
                let g = anchor + j as f64 * f;
                let (lo, hi) = (sp.bin(g - 0.25 * f), sp.bin(g + 0.25 * f));
                let Some(k) = dm::argmax_range(&sp.spec, lo, hi.min(sp.spec.len() - 1) + 1) else {
                    continue;
                };
                let c = sp.freq(dm::parabolic_peak(&sp.spec, k));
                if sp.spec[k] <= thr || c < opts.line_min * 0.9 || c > opts.line_max {
                    continue;
                }
                let s = consistency(c);
                if s > best.1 {
                    best = (c, s);
                }
            }
        }
        // Keep the octave/snap result unless another tooth is clearly more consistent.
        if best.1 > base + 0.1 {
            line = best.0;
        }
    }
    // The spectral height is only as good as the coarse frame-rate peak (often several
    // lines off); pin it down from the raster's measured frame-to-frame roll.
    let height =
        crate::raster::refine_height(iq, sample_rate, line, (line / frame_ref).round() as u32);
    // Likewise the line rate wanders by a few hundredths of a Hz between windows, enough to
    // shear the raster (a visible tear where the fold's ends meet); pin it down from the
    // frame-to-frame horizontal drift.
    let line_rate = crate::raster::refine_line_rate_drift(iq, sample_rate, line, height);
    let frame_rate = line_rate / height as f64; // refine fps from the sharp line rate
    let samples_per_line = sample_rate / line_rate;
    let disp_width = (height as f64 * opts.aspect).round() as u32;

    // Alternates: the half and double octaves (what to try if the image looks wrong).
    let mut alternates = Vec::new();
    for (h, lr) in [
        (height / 2, line_rate / 2.0),
        (height.saturating_mul(2), line_rate * 2.0),
    ] {
        if h >= 100 {
            alternates.push(Candidate {
                height: h,
                fps: frame_rate,
                line_rate: lr,
                score: harmonic_sum(lr),
            });
        }
    }

    Ok(DetectedParams {
        frame_rate,
        line_rate,
        height,
        samples_per_line,
        disp_width,
        comb_snr,
        frame_snr,
        alternates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    /// Build a synthetic capture whose envelope has a line comb + frame blanking.
    fn synth(sample_rate: f64, fps: f64, height: u32, secs: f64) -> Vec<Complex<f32>> {
        let line_rate = fps * height as f64;
        let spl = sample_rate / line_rate; // samples per line
        let n = (sample_rate * secs) as usize;
        let frame_len = spl * height as f64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let line_phase = (i as f64 % spl) / spl;
            // Narrow pulse once per line (horizontal blanking edge).
            // Positive baseline so the magnitude |z| does not rectify (which would
            // double the frame rate) - a real envelope is strictly positive.
            let mut v = 2.0 + (-((line_phase - 0.0).min(1.0 - line_phase) * 40.0)).exp() as f32;
            // Once-per-frame modulation (vertical blanking), energy at the fundamental.
            let frame_phase = (i as f64 % frame_len) / frame_len;
            v += 0.8 * (2.0 * std::f64::consts::PI * frame_phase).cos() as f32;
            // Put the amplitude on a carrier so |z| recovers the envelope.
            let carrier = 2.0 * PI * 0.17 * i as f32;
            out.push(Complex::new(v * carrier.cos(), v * carrier.sin()));
        }
        out
    }

    #[test]
    fn detects_even_line_source() {
        let iq = synth(2_400_000.0, 60.0, 500, 2.0);
        let p = detect(&iq, 2_400_000.0, &DetectOpts::default()).unwrap();
        assert!((p.frame_rate - 60.0).abs() < 0.5, "fps {}", p.frame_rate);
        assert!((p.height as i64 - 500).abs() <= 2, "height {}", p.height);
    }

    #[test]
    fn detects_higher_resolution() {
        // ~720-line @ 50 Hz at 6 MS/s (line rate 36 kHz).
        let iq = synth(6_000_000.0, 50.0, 720, 2.0);
        let p = detect(&iq, 6_000_000.0, &DetectOpts::default()).unwrap();
        assert!((p.frame_rate - 50.0).abs() < 0.5, "fps {}", p.frame_rate);
        assert!((p.height as i64 - 720).abs() <= 2, "height {}", p.height);
    }

    /// Synthetic odd-line source. Content on alternate rows (restarting each frame, so the
    /// signal is still frame-periodic) puts the strongest comb at *half* the line rate,
    /// between two frame-comb teeth - the case [`detect`] has to promote by an octave.
    /// `diag` adds a diagonal stripe (one extra cycle per frame at the line rate), whose
    /// envelope line sits exactly one fps *above* the true line rate: a frame-comb
    /// sideband that can outshine the line-rate tooth itself, as on real screen content.
    fn synth_odd(
        sample_rate: f64,
        fps: f64,
        height: u32,
        secs: f64,
        diag: f32,
    ) -> Vec<Complex<f32>> {
        use std::f64::consts::TAU;
        let spl = sample_rate / (fps * height as f64);
        let frame_len = spl * height as f64;
        let n = (sample_rate * secs) as usize;
        let blank = height / 25;
        (0..n)
            .map(|i| {
                let t = i as f64 % frame_len;
                let row = (t / spl) as u32;
                let lp = (t % spl) / spl;
                // Smooth once-per-frame term so the frame-rate peak is the fundamental.
                let mut v = 1.5 + 0.5 * (TAU * t / frame_len).cos() as f32;
                if row < height - blank {
                    if lp < 0.08 {
                        v += 1.0; // horizontal sync
                    } else if row.is_multiple_of(2) && lp > 0.2 && lp < 0.7 {
                        v += 0.6; // alternate-row content -> half-rate comb
                    }
                    v += diag * (TAU * (lp + row as f64 / height as f64)).cos() as f32;
                }
                let c = 2.0 * PI * 0.17 * i as f32;
                Complex::new(v * c.cos(), v * c.sin())
            })
            .collect()
    }

    fn assert_odd_detected(fps: f64, height: u32, diag: f32) {
        let sr = 2_400_000.0;
        let iq = synth_odd(sr, fps, height, 2.0, diag);
        let p = detect(&iq, sr, &DetectOpts::default()).unwrap();
        let true_lr = fps * height as f64;
        assert_eq!(
            p.height, height,
            "{fps} fps x {height}: height (line rate {:.3})",
            p.line_rate
        );
        // A wrong frame-comb tooth is a whole fps off; the real error is ~mHz.
        assert!(
            (p.line_rate - true_lr).abs() < 0.05,
            "{fps} fps x {height}: line rate {:.4}, want {true_lr:.4}",
            p.line_rate
        );
    }

    #[test]
    fn detects_odd_line_source() {
        // Half-rate comb must be promoted to the true (odd) line count.
        assert_odd_detected(20.0072, 1687, 0.0);
        assert_odd_detected(59.94, 1125, 0.0);
    }

    #[test]
    fn odd_line_rate_ignores_brighter_frame_sideband() {
        // Regression: the octave-promoted rate was snapped to the strongest tooth of its
        // 200 Hz cluster - here the stripe's sideband one fps above the line rate - giving
        // height+1 and a line rate one fps high (a raster sheared by a whole frame-length).
        // Seen on a 2.4 MS/s capture of a 1687-line, 20.007 fps camera.
        for &(fps, h) in &[(20.0072, 1687), (20.0, 1687), (59.94, 1125), (75.0, 805)] {
            assert_odd_detected(fps, h, 0.15);
        }
    }

    #[test]
    fn odd_line_octave_ignores_brighter_frame_sideband() {
        // Regression: the same sideband can also hide the true tooth from the merged
        // `teeth` (so the strongest candidate is the 2L tooth) and skew the centroid
        // octave test, which doubled the line count.
        for &(fps, h) in &[(24.97, 1351), (15.01, 2251), (50.0, 625), (60.0, 525)] {
            assert_odd_detected(fps, h, 0.15);
        }
    }

    #[test]
    fn line_rate_survives_dominant_frame_sideband() {
        // Regression: a sideband several times the line-rate tooth outranked the comb and
        // was taken as the line rate (height+1). At 59.94 x 1125 it also coincides with a
        // harmonic of the half-rate tooth, which must not win either.
        for &(fps, h) in &[(20.0072, 1687), (59.94, 1125), (75.0, 805), (50.0, 625)] {
            assert_odd_detected(fps, h, 0.8);
        }
    }

    #[test]
    fn display_spectrum_has_line_rate_peak() {
        let (sr, fps, h) = (6_000_000.0, 50.0, 720u32);
        let iq = synth(sr, fps, h, 2.0);
        let line_rate = fps * h as f64; // 36 kHz
        let sv = display_spectrum(&iq, sr, &DetectOpts::default()).unwrap();
        let n = sv.mags_db.len();
        let bucket = |f: f64| ((f / sv.max_hz) * (n - 1) as f64).round() as usize;
        // The line rate must be a strong local peak (a comb tooth) well above its
        // off-tooth neighbours - that is what the diagnostics marker sits on.
        let at = sv.mags_db[bucket(line_rate)];
        let off_lo = sv.mags_db[bucket(line_rate * 0.85)];
        let off_hi = sv.mags_db[bucket(line_rate * 1.15)];
        assert!(at > 20.0, "line-rate level only {at} dB");
        assert!(
            at > off_lo + 6.0 && at > off_hi + 6.0,
            "not a peak: at={at} lo={off_lo} hi={off_hi}"
        );
    }
}
