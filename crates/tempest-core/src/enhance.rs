//! Classical (non-DL) image enhancement for recovered grayscale frames.
//!
//! Tuned for the *live* case, where each displayed frame is a single, noisy folded frame
//! (little or no temporal averaging). The priority there is noise suppression, so the
//! pipeline is denoise-forward: an edge-preserving guided filter (applied twice) followed
//! by a global percentile contrast stretch. Local-contrast (CLAHE) and unsharp stages were
//! dropped on purpose — they look good on a heavily averaged frame but amplify per-frame
//! noise into a grainy mess on a live single frame. Every stage is deterministic, so unlike
//! a learned model this cannot invent ("hallucinate") detail — it only denoises and
//! redistributes contrast over structure that is already present.

use rayon::prelude::*;

/// Strength of the enhancement, in `0..=1`. The pipeline is computed, then blended with the
/// original by this amount (0 = original, 1 = full enhancement).
#[derive(Clone, Copy, Debug)]
pub struct EnhanceParams {
    pub strength: f32,
}

impl Default for EnhanceParams {
    fn default() -> Self {
        EnhanceParams { strength: 1.0 }
    }
}

// Guided-filter denoise settings (radius in output pixels, eps in [0,1]^2 value space).
const DENOISE_RADIUS: usize = 5;
const DENOISE_EPS: f32 = 0.015;
const DENOISE_PASSES: usize = 2;

/// Enhance a row-major grayscale frame (`w*h` bytes). Returns new pixels of the same size.
pub fn enhance_gray(pixels: &[u8], w: usize, h: usize, p: &EnhanceParams) -> Vec<u8> {
    let s = p.strength.clamp(0.0, 1.0);
    if w == 0 || h == 0 || pixels.len() != w * h || s <= 0.0 {
        return pixels.to_vec();
    }
    let orig: Vec<f32> = pixels.par_iter().map(|&v| v as f32 / 255.0).collect();

    let mut img = orig.clone();
    for _ in 0..DENOISE_PASSES {
        img = guided_filter(&img, w, h, DENOISE_RADIUS, DENOISE_EPS); // edge-preserving denoise
    }
    percentile_stretch(&mut img, 2.0, 98.0); // global contrast (no local noise amplification)

    orig.par_iter()
        .zip(&img)
        .map(|(&o, &e)| ((o * (1.0 - s) + e * s).clamp(0.0, 1.0) * 255.0) as u8)
        .collect()
}

/// Separable box mean with radius `r` and edge clamping (window shrinks at the border).
///
/// Each pass uses running (prefix) sums accumulated in index order. The horizontal pass
/// runs rows in parallel; the vertical pass keeps one prefix row per image row, so it walks
/// memory row by row (cache-friendly) while summing each column top to bottom exactly as a
/// per-column loop would.
fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    // Horizontal pass.
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(out, row)| {
            let mut prefix = vec![0.0f32; w + 1];
            for x in 0..w {
                prefix[x + 1] = prefix[x] + row[x];
            }
            for (x, o) in out.iter_mut().enumerate() {
                let lo = x.saturating_sub(r);
                let hi = (x + r + 1).min(w);
                *o = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
            }
        });
    // Vertical pass, in parallel strips of columns. Within a strip, `prefix[y]` holds the
    // column sums of rows 0..y (accumulated top to bottom, row by row: cache-friendly).
    const STRIP: usize = 64;
    let strips: Vec<(usize, Vec<f32>)> = (0..w)
        .step_by(STRIP)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|c0| {
            let cw = STRIP.min(w - c0);
            let mut prefix = vec![0.0f32; (h + 1) * cw];
            for y in 0..h {
                let (done, rest) = prefix.split_at_mut((y + 1) * cw);
                let src_row = &tmp[y * w + c0..y * w + c0 + cw];
                for ((n, &p), &t) in rest[..cw].iter_mut().zip(&done[y * cw..]).zip(src_row) {
                    *n = p + t;
                }
            }
            let mut res = vec![0.0f32; h * cw];
            for y in 0..h {
                let lo = y.saturating_sub(r);
                let hi = (y + r + 1).min(h);
                let n = (hi - lo) as f32;
                let (plo, phi) = (
                    &prefix[lo * cw..lo * cw + cw],
                    &prefix[hi * cw..hi * cw + cw],
                );
                for ((o, &a), &b) in res[y * cw..y * cw + cw].iter_mut().zip(phi).zip(plo) {
                    *o = (a - b) / n;
                }
            }
            (c0, res)
        })
        .collect();
    let mut out = vec![0.0f32; w * h];
    for (c0, res) in strips {
        let cw = res.len() / h;
        for y in 0..h {
            out[y * w + c0..y * w + c0 + cw].copy_from_slice(&res[y * cw..y * cw + cw]);
        }
    }
    out
}

/// Self-guided filter (He et al.): edge-preserving smoothing.
fn guided_filter(img: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mean_i = box_mean(img, w, h, r);
    let ii: Vec<f32> = img.par_iter().map(|&v| v * v).collect();
    let mean_ii = box_mean(&ii, w, h, r);
    let (a, b): (Vec<f32>, Vec<f32>) = mean_i
        .par_iter()
        .zip(&mean_ii)
        .map(|(&mi, &mii)| {
            let var = (mii - mi * mi).max(0.0);
            let a = var / (var + eps);
            (a, mi * (1.0 - a))
        })
        .unzip();
    let mean_a = box_mean(&a, w, h, r);
    let mean_b = box_mean(&b, w, h, r);
    (0..w * h)
        .into_par_iter()
        .map(|k| mean_a[k] * img[k] + mean_b[k])
        .collect()
}

/// Clip to `[lo, hi]` percentiles and rescale to `[0, 1]`, in place.
fn percentile_stretch(img: &mut [f32], lo_pct: f32, hi_pct: f32) {
    const BINS: usize = 1024;
    let mut hist = [0u32; BINS];
    for &v in img.iter() {
        let b = ((v.clamp(0.0, 1.0)) * (BINS - 1) as f32) as usize;
        hist[b] += 1;
    }
    let total = img.len() as f32;
    let (lo_t, hi_t) = (lo_pct / 100.0 * total, hi_pct / 100.0 * total);
    let (mut acc, mut lo_b, mut hi_b) = (0.0f32, 0usize, BINS - 1);
    for (b, &c) in hist.iter().enumerate() {
        let prev = acc;
        acc += c as f32;
        if prev < lo_t && acc >= lo_t {
            lo_b = b;
        }
        if prev < hi_t && acc >= hi_t {
            hi_b = b;
            break;
        }
    }
    let lo = lo_b as f32 / (BINS - 1) as f32;
    let hi = hi_b as f32 / (BINS - 1) as f32;
    let span = (hi - lo).max(1e-6);
    for v in img.iter_mut() {
        *v = ((*v - lo) / span).clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn std_dev(px: &[u8]) -> f32 {
        let n = px.len() as f32;
        let mean = px.iter().map(|&v| v as f32).sum::<f32>() / n;
        (px.iter().map(|&v| (v as f32 - mean).powi(2)).sum::<f32>() / n).sqrt()
    }

    #[test]
    fn enhance_preserves_shape_and_bounds() {
        let (w, h) = (40usize, 30usize);
        let px: Vec<u8> = (0..w * h).map(|i| (i % 7 * 20) as u8).collect();
        let out = enhance_gray(&px, w, h, &EnhanceParams::default());
        assert_eq!(out.len(), px.len());
        assert!(out.iter().any(|&v| v > 0) && out.iter().any(|&v| v < 255));
    }

    #[test]
    fn enhance_raises_contrast_of_low_contrast_image() {
        // Three low-contrast horizontal bands (118/122/126) wide enough to survive the
        // denoise; the global stretch should expand the narrow range and raise contrast.
        let (w, h) = (64usize, 60usize);
        let mut px = vec![0u8; w * h];
        for y in 0..h {
            let v = match y * 3 / h {
                0 => 118u8,
                1 => 122,
                _ => 126,
            };
            for x in 0..w {
                px[y * w + x] = v;
            }
        }
        let before = std_dev(&px);
        let out = enhance_gray(&px, w, h, &EnhanceParams::default());
        let after = std_dev(&out);
        assert!(
            after > before * 1.5,
            "contrast not raised: {before} -> {after}"
        );
    }

    #[test]
    fn enhance_reduces_noise() {
        // Two smooth regions plus strong salt-and-pepper noise: the denoise should lower
        // the high-frequency (Laplacian) energy relative to the noisy input.
        let (w, h) = (96usize, 96usize);
        let mut px = vec![0u8; w * h];
        let mut seed = 12345u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) & 0xff
        };
        for y in 0..h {
            for x in 0..w {
                let base = if x < w / 2 { 100 } else { 150 };
                let noise = (rng() as i32 - 128) / 2; // +/-64ish
                px[y * w + x] = (base + noise).clamp(0, 255) as u8;
            }
        }
        let lap_energy = |p: &[u8]| -> f64 {
            let mut e = 0.0;
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let c = p[y * w + x] as f64;
                    let l = p[y * w + x - 1] as f64
                        + p[y * w + x + 1] as f64
                        + p[(y - 1) * w + x] as f64
                        + p[(y + 1) * w + x] as f64
                        - 4.0 * c;
                    e += l * l;
                }
            }
            e
        };
        let out = enhance_gray(&px, w, h, &EnhanceParams::default());
        assert!(
            lap_energy(&out) < lap_energy(&px) * 0.5,
            "noise not reduced: {} -> {}",
            lap_energy(&px),
            lap_energy(&out)
        );
    }

    #[test]
    fn strength_zero_is_identity() {
        let (w, h) = (16usize, 16usize);
        let px: Vec<u8> = (0..w * h).map(|i| (i * 3 % 256) as u8).collect();
        let out = enhance_gray(&px, w, h, &EnhanceParams { strength: 0.0 });
        assert_eq!(out, px);
    }

    /// The original serial box mean (per-column vertical pass), as the exactness reference.
    fn box_mean_reference(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
        let mut tmp = vec![0.0f32; w * h];
        for y in 0..h {
            let row = &src[y * w..y * w + w];
            let mut prefix = vec![0.0f32; w + 1];
            for x in 0..w {
                prefix[x + 1] = prefix[x] + row[x];
            }
            for x in 0..w {
                let (lo, hi) = (x.saturating_sub(r), (x + r + 1).min(w));
                tmp[y * w + x] = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
            }
        }
        let mut out = vec![0.0f32; w * h];
        for x in 0..w {
            let mut prefix = vec![0.0f32; h + 1];
            for y in 0..h {
                prefix[y + 1] = prefix[y] + tmp[y * w + x];
            }
            for y in 0..h {
                let (lo, hi) = (y.saturating_sub(r), (y + r + 1).min(h));
                out[y * w + x] = (prefix[hi] - prefix[lo]) / (hi - lo) as f32;
            }
        }
        out
    }

    #[test]
    fn box_mean_matches_reference_bit_for_bit() {
        // Width not a multiple of the 64-column strip, to cover the ragged last strip.
        let (w, h) = (150usize, 41usize);
        let img: Vec<f32> = (0..w * h)
            .map(|i| ((i * 2_654_435_761usize) % 1000) as f32 / 1000.0)
            .collect();
        for r in [1usize, 5, 30] {
            let fast = box_mean(&img, w, h, r);
            let want = box_mean_reference(&img, w, h, r);
            assert!(
                fast.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "box_mean differs at r={r}"
            );
        }
    }
}
