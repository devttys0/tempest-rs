//! Small, dependency-light DSP helpers shared across tempest-rs.
//!
//! Intentionally free of any I/O or domain logic so it stays trivially testable.

use std::f32::consts::PI;

use num_complex::Complex;
use rustfft::FftPlanner;

/// Hann-windowed power spectrum of a real signal.
///
/// Returns the one-sided magnitude-squared spectrum (length `n/2 + 1`), where
/// bin `k` corresponds to frequency `k * fs / n`.
pub fn power_spectrum(signal: &[f32]) -> Vec<f32> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    let denom = (n as f32 - 1.0).max(1.0);
    let mut buf: Vec<Complex<f32>> = signal
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / denom).cos();
            Complex::new(x * w, 0.0)
        })
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buf);

    buf[..n / 2 + 1].iter().map(|c| c.norm_sqr()).collect()
}

/// Sub-bin peak location via 3-point parabolic interpolation around index `k`.
pub fn parabolic_peak(y: &[f32], k: usize) -> f32 {
    if k == 0 || k + 1 >= y.len() {
        return k as f32;
    }
    let (a, b, c) = (y[k - 1], y[k], y[k + 1]);
    let d = a - 2.0 * b + c;
    if d == 0.0 {
        k as f32
    } else {
        k as f32 + 0.5 * (a - c) / d
    }
}

/// Index of the maximum value within `[lo, hi)` of `v`, or `None` if empty.
pub fn argmax_range(v: &[f32], lo: usize, hi: usize) -> Option<usize> {
    let hi = hi.min(v.len());
    if lo >= hi {
        return None;
    }
    let mut best = lo;
    for k in lo..hi {
        if v[k] > v[best] {
            best = k;
        }
    }
    Some(best)
}

/// Median of a slice (clones and sorts; fine for the small bands we use).
pub fn median(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

/// Largest power of two `<= n` (used to pick an efficient FFT length).
pub fn prev_pow2(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

/// Circular shift `s` (in samples) that best aligns `a` onto `b`, via FFT
/// cross-correlation. Positive `s` means `a` should be rotated so that `a[i]` moves to
/// `a[i - s]` to match `b`. Both slices must be the same, non-zero length.
pub fn best_circular_shift(a: &[f32], b: &[f32]) -> isize {
    let n = a.len();
    assert_eq!(n, b.len());
    if n == 0 {
        return 0;
    }
    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);

    let mut fa: Vec<Complex<f32>> = a.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut fb: Vec<Complex<f32>> = b.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fwd.process(&mut fa);
    fwd.process(&mut fb);

    // Cross power spectrum A * conj(B); its inverse FFT peaks at the best lag.
    let mut r: Vec<Complex<f32>> = fa.iter().zip(&fb).map(|(x, y)| x * y.conj()).collect();
    inv.process(&mut r);

    let mut best = 0usize;
    let mut best_val = f32::MIN;
    for (k, c) in r.iter().enumerate() {
        if c.re > best_val {
            best_val = c.re;
            best = k;
        }
    }
    // Fold to the signed range (-n/2, n/2].
    if best > n / 2 {
        best as isize - n as isize
    } else {
        best as isize
    }
}

/// Sub-sample version of [`best_circular_shift`]: parabolic interpolation on the
/// cross-correlation peak gives a fractional shift. Same sign convention.
pub fn best_circular_shift_f(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    assert_eq!(n, b.len());
    if n == 0 {
        return 0.0;
    }
    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    let mut fa: Vec<Complex<f32>> = a.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut fb: Vec<Complex<f32>> = b.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fwd.process(&mut fa);
    fwd.process(&mut fb);
    let mut r: Vec<Complex<f32>> = fa.iter().zip(&fb).map(|(x, y)| x * y.conj()).collect();
    inv.process(&mut r);

    let mut k = 0usize;
    let mut best = f32::MIN;
    for (i, c) in r.iter().enumerate() {
        if c.re > best {
            best = c.re;
            k = i;
        }
    }
    // Parabolic refinement using circular neighbours.
    let ym = r[(k + n - 1) % n].re;
    let y0 = r[k].re;
    let yp = r[(k + 1) % n].re;
    let d = ym - 2.0 * y0 + yp;
    let delta = if d != 0.0 { 0.5 * (ym - yp) / d } else { 0.0 } as f64;
    let folded = if k > n / 2 {
        k as f64 - n as f64
    } else {
        k as f64
    };
    folded + delta
}

/// Box-average decimation by integer factor `d` (acts as a cheap anti-alias + downsample).
pub fn decimate_mean(x: &[f32], d: usize) -> Vec<f32> {
    if d <= 1 {
        return x.to_vec();
    }
    let m = x.len() / d;
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let s: f32 = x[i * d..(i + 1) * d].iter().sum();
        out.push(s / d as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prev_pow2_works() {
        assert_eq!(prev_pow2(1000), 512);
        assert_eq!(prev_pow2(1024), 1024);
        assert_eq!(prev_pow2(1), 1);
    }

    #[test]
    fn circular_shift_recovers_offset() {
        let n = 256;
        let base: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 3.0 * i as f32 / n as f32).sin() + 0.3 * (i as f32 * 0.1).cos())
            .collect();
        let shift = 7usize;
        let shifted: Vec<f32> = (0..n).map(|i| base[(i + n - shift) % n]).collect();
        let s = best_circular_shift(&shifted, &base);
        assert_eq!(s, shift as isize);
    }

    #[test]
    fn spectrum_finds_tone() {
        let n = 4096;
        let fs = 1000.0f32;
        let f0 = 100.0f32;
        let sig: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * f0 * i as f32 / fs).sin())
            .collect();
        let spec = power_spectrum(&sig);
        let k = argmax_range(&spec, 1, spec.len()).unwrap();
        let freq = k as f32 * fs / n as f32;
        assert!((freq - f0).abs() < 2.0, "found {freq}");
    }
}
