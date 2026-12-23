//! Spectral scan: find line-rate "combs" (video leaks) and rank candidate center frequencies
//! to try capturing video from. Two complementary entry points:
//!
//! * [`scan_center`] evaluates one **full** capture at a known tune center — the way the image
//!   is actually viewed — and reports that center with its [`content_coherence`], the best
//!   predictor of whether a picture resolves. A live range scan retunes the SDR across the
//!   range and calls this per step, so every candidate is a real, directly-tunable center.
//!   Rank these by coherence, not comb SNR: the pixel-clock comb radiates broadband, so a
//!   strong comb far from the display's emission still carries no viewable image.
//!
//! * [`scan_iq`] splits a *single* capture's band into sub-bands (mix + boxcar-decimate) and
//!   runs the [`crate::detect`] comb finder on each, to localize *where within one capture* a
//!   leak sits. Ranked by comb SNR; coherence is unreliable on narrow, often-empty sub-bands.

use num_complex::Complex;

use crate::{content_coherence, detect, DetectOpts, RasterParams};

/// One candidate found by a scan.
#[derive(Clone, Debug)]
pub struct ScanHit {
    /// Absolute RF center of the sub-band in Hz, if the capture's center was known.
    pub freq_hz: Option<f64>,
    /// Sub-band center offset from the capture center, Hz (signed).
    pub offset_hz: f64,
    pub line_rate: f64,
    pub height: u32,
    pub frame_rate: f64,
    pub comb_snr: f32,
    pub frame_snr: f32,
    /// Content coherence in ~`[-1, 1]`: how well a real image locks at this geometry. The
    /// best viewability predictor — a strong comb with low coherence is RFI, not a picture.
    pub coherence: f32,
}

/// Options for a scan.
#[derive(Clone, Debug)]
pub struct ScanOpts {
    /// Number of sub-bands to split the captured bandwidth into.
    pub channels: usize,
    /// Minimum comb SNR for a sub-band to count as a hit.
    pub min_comb_snr: f32,
    /// Detector options used per sub-band.
    pub detect: DetectOpts,
}

impl Default for ScanOpts {
    fn default() -> Self {
        ScanOpts {
            channels: 8,
            min_comb_snr: 12.0,
            detect: DetectOpts::default(),
        }
    }
}

/// Mix `iq` down by `offset_hz` and decimate by `decim` with a boxcar low-pass (a crude
/// channel filter), returning the sub-band at rate `sample_rate / decim`.
fn channelize(
    iq: &[Complex<f32>],
    sample_rate: f64,
    offset_hz: f64,
    decim: usize,
) -> Vec<Complex<f32>> {
    let decim = decim.max(1);
    let mut out = Vec::with_capacity(iq.len() / decim + 1);
    // Incremental rotator for the mixer, renormalized periodically to bound drift.
    let w = -std::f64::consts::TAU * offset_hz / sample_rate;
    let step = Complex::new(w.cos() as f32, w.sin() as f32);
    let mut rot = Complex::new(1.0f32, 0.0);
    let mut acc = Complex::new(0.0f32, 0.0);
    let mut cnt = 0usize;
    for (n, &x) in iq.iter().enumerate() {
        acc += x * rot;
        rot *= step;
        if n & 1023 == 1023 {
            // Renormalize the rotator back onto the unit circle.
            let m = (rot.re * rot.re + rot.im * rot.im).sqrt();
            if m > 0.0 {
                rot /= m;
            }
        }
        cnt += 1;
        if cnt == decim {
            out.push(acc / decim as f32);
            acc = Complex::new(0.0, 0.0);
            cnt = 0;
        }
    }
    out
}

/// Scan one capture's band for line-rate combs. Returns hits (one per sub-band that shows a
/// comb) sorted by comb SNR, strongest first.
pub fn scan_iq(
    iq: &[Complex<f32>],
    sample_rate: f64,
    center_freq: Option<f64>,
    opts: &ScanOpts,
) -> Vec<ScanHit> {
    let channels = opts.channels.max(1);
    let sub_rate = sample_rate / channels as f64;
    let mut hits = Vec::new();
    for k in 0..channels {
        // Sub-band centers tile the band from -fs/2 to +fs/2.
        let offset = (k as f64 + 0.5 - channels as f64 / 2.0) * sub_rate;
        let sub = channelize(iq, sample_rate, offset, channels);
        let det = match detect(&sub, sub_rate, &opts.detect) {
            Ok(d) => d,
            Err(_) => continue, // no comb in this sub-band
        };
        if det.comb_snr < opts.min_comb_snr {
            continue;
        }
        let p = RasterParams {
            sample_rate: sub_rate,
            line_rate: det.line_rate,
            height: det.height,
            width: 256,
        };
        hits.push(ScanHit {
            freq_hz: center_freq.map(|c| c + offset),
            offset_hz: offset,
            line_rate: det.line_rate,
            height: det.height,
            frame_rate: det.frame_rate,
            comb_snr: det.comb_snr,
            frame_snr: det.frame_snr,
            coherence: content_coherence(&sub, &p, 24),
        });
    }
    // File mode ranks by comb energy: it localizes which part of a single capture carries the
    // leak. (Coherence is the viewability score for the live range scan, where each candidate
    // is a full capture; on empty narrow sub-bands it is unreliable.)
    hits.sort_by(|a, b| {
        b.comb_snr
            .partial_cmp(&a.comb_snr)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits
}

/// Evaluate one full-bandwidth capture taken at a known tune center: run the comb detector
/// on the whole window — exactly how the image is actually viewed — and return a candidate at
/// that center, or `None` if no comb clears `min_comb_snr`.
///
/// This is the right evaluator for a live frequency-range scan, where each tune step receives a
/// genuinely different RF band: unlike [`scan_iq`] it does **not** sub-divide the band, so its
/// SNR tracks how well an image resolves when the SDR is tuned to `center_freq`. (Envelope
/// recovery is invariant to a frequency shift *within* one capture, so sub-dividing a single
/// capture, as `scan_iq` does, measures band-limited filtering rather than viewability.)
pub fn scan_center(
    iq: &[Complex<f32>],
    sample_rate: f64,
    center_freq: f64,
    opts: &DetectOpts,
    min_comb_snr: f32,
) -> Option<ScanHit> {
    let det = detect(iq, sample_rate, opts).ok()?;
    if det.comb_snr < min_comb_snr {
        return None;
    }
    let p = RasterParams {
        sample_rate,
        line_rate: det.line_rate,
        height: det.height,
        width: 256,
    };
    Some(ScanHit {
        freq_hz: Some(center_freq),
        offset_hz: 0.0,
        line_rate: det.line_rate,
        height: det.height,
        frame_rate: det.frame_rate,
        comb_snr: det.comb_snr,
        frame_snr: det.frame_snr,
        coherence: content_coherence(iq, &p, 32),
    })
}

/// Non-maximum suppression over a hit list: keep the strongest hit, then drop any weaker hit
/// within `freq_tol` Hz of an already-kept one (same physical leak seen in adjacent
/// sub-bands / tune steps). Input need not be sorted; output is strongest-first.
pub fn dedup_hits(mut hits: Vec<ScanHit>, freq_tol: f64) -> Vec<ScanHit> {
    hits.sort_by(|a, b| {
        b.comb_snr
            .partial_cmp(&a.comb_snr)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<ScanHit> = Vec::new();
    for h in hits {
        let key = h.freq_hz.unwrap_or(h.offset_hz);
        let dup = kept.iter().any(|k| {
            let kkey = k.freq_hz.unwrap_or(k.offset_hz);
            (kkey - key).abs() < freq_tol
        });
        if !dup {
            kept.push(h);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a capture whose envelope has a line+frame comb, placed at an RF offset within
    /// the band (so a scan must localize it to the right sub-band).
    fn synth_offset(
        sample_rate: f64,
        offset_hz: f64,
        fps: f64,
        height: u32,
        secs: f64,
    ) -> Vec<Complex<f32>> {
        let line_rate = fps * height as f64;
        let spl = sample_rate / line_rate;
        let frame_len = spl * height as f64;
        let n = (sample_rate * secs) as usize;
        let carrier = std::f64::consts::TAU * offset_hz / sample_rate;
        (0..n)
            .map(|i| {
                let line_phase = (i as f64 % spl) / spl;
                let frame_pos = (i as f64 % frame_len) / frame_len;
                // Bright line tick + frame blanking -> amplitude envelope with both combs.
                let mut amp = 0.3 + 0.7 * (line_phase * std::f64::consts::TAU).sin().abs();
                if frame_pos > 0.92 {
                    amp *= 0.2; // vertical blanking
                }
                let ph = carrier * i as f64;
                Complex::new((amp * ph.cos()) as f32, (amp * ph.sin()) as f32)
            })
            .collect()
    }

    #[test]
    fn scan_localizes_leak_to_a_subband() {
        let sr = 4_000_000.0;
        let offset = 1_000_000.0; // leak a quarter-band high
        let iq = synth_offset(sr, offset, 30.0, 400, 1.0);
        let opts = ScanOpts {
            channels: 8,
            min_comb_snr: 5.0,
            detect: DetectOpts::default(),
        };
        let hits = scan_iq(&iq, sr, Some(100e6), &opts);
        assert!(!hits.is_empty(), "scan found no comb");
        // Strongest hit's sub-band should sit near the injected offset (within one sub-band).
        let best = &hits[0];
        let sub_rate = sr / opts.channels as f64;
        assert!(
            (best.offset_hz - offset).abs() <= sub_rate,
            "leak localized to {} Hz, want ~{offset} Hz",
            best.offset_hz
        );
        assert!(best.freq_hz.unwrap() > 100e6, "absolute freq not tagged");
    }

    #[test]
    fn scan_center_scores_full_band_and_rejects_noise() {
        let sr = 4_000_000.0;
        let iq = synth_offset(sr, 0.0, 30.0, 400, 1.0);
        let hit =
            scan_center(&iq, sr, 100e6, &DetectOpts::default(), 5.0).expect("no comb on signal");
        assert_eq!(hit.freq_hz, Some(100e6));
        assert!(
            (hit.frame_rate - 30.0).abs() < 2.0,
            "fps {}",
            hit.frame_rate
        );
        // The min-SNR gate rejects a capture whose comb does not clear the floor.
        assert!(
            scan_center(&iq, sr, 100e6, &DetectOpts::default(), f32::INFINITY).is_none(),
            "an impossible SNR floor should reject every candidate"
        );
    }

    #[test]
    fn dedup_collapses_adjacent_hits() {
        let mk = |off: f64, snr: f32| ScanHit {
            freq_hz: Some(100e6 + off),
            offset_hz: off,
            line_rate: 12000.0,
            height: 400,
            frame_rate: 30.0,
            comb_snr: snr,
            frame_snr: snr,
            coherence: 0.5,
        };
        let hits = vec![mk(0.0, 10.0), mk(100_000.0, 50.0), mk(5_000_000.0, 20.0)];
        let kept = dedup_hits(hits, 1_000_000.0);
        assert_eq!(kept.len(), 2); // the two near 100 MHz collapse; the far one stays
        assert_eq!(kept[0].comb_snr, 50.0); // strongest first
    }
}
