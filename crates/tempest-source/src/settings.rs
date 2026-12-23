//! Determine capture settings (sample rate, format, center freq) from a file.
//!
//! Supports:
//!  * GQRX raw recordings: `gqrx_YYYYMMDD_HHMMSS_<fc>_<rate>_fc.raw` (complex float32).
//!  * WAV/RF64 I/Q recordings (e.g. SDRconnect): sample rate + bit depth from the header.
//!
//! Anything else (bare `.cs16`, `.iq`, ...) has no self-describing rate, so the caller
//! must supply `--rate`/`--format`; [`detect_file_settings`] returns `Ok(None)` for those.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use regex::Regex;
use tempest_core::{CaptureSettings, SampleFormat};

/// Try to infer capture settings from the file name and/or header.
/// Returns `Ok(None)` when the file is a headerless raw dump with no rate hints.
pub fn detect_file_settings(path: &Path) -> Result<Option<CaptureSettings>> {
    if let Some(s) = gqrx_from_name(path) {
        return Ok(Some(s));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "wav" {
        return Ok(Some(wav_settings(path)?));
    }
    Ok(None)
}

/// Parse a GQRX filename of the form `gqrx_YYYYMMDD_HHMMSS_<fc>_<rate>_fc.raw`.
pub fn gqrx_from_name(path: &Path) -> Option<CaptureSettings> {
    let name = path.file_name()?.to_str()?;
    let re = Regex::new(r"gqrx_\d{8}_\d{6}_(\d+)_(\d+)_fc").ok()?;
    let caps = re.captures(name)?;
    let fc: f64 = caps.get(1)?.as_str().parse().ok()?;
    let rate: f64 = caps.get(2)?.as_str().parse().ok()?;
    Some(CaptureSettings {
        sample_rate: rate,
        center_freq: Some(fc),
        format: SampleFormat::F32,
    })
}

/// Build a GQRX-convention file name (`gqrx_YYYYMMDD_HHMMSS_<fc>_<rate>_fc.raw`) for a
/// capture at `center_freq_hz` / `sample_rate_hz`, timestamped from a Unix time (UTC).
/// The resulting name round-trips through [`gqrx_from_name`], so a recording written with
/// it is auto-detected by the file pipeline.
pub fn gqrx_name(center_freq_hz: f64, sample_rate_hz: f64, unix_secs: u64) -> String {
    format!(
        "gqrx_{}_{}_{}_fc.raw",
        utc_stamp(unix_secs),
        center_freq_hz.round() as i64,
        sample_rate_hz.round() as i64
    )
}

/// UTC `YYYYMMDD_HHMMSS` from a Unix timestamp (days→y/m/d via Howard Hinnant's
/// civil_from_days). Used only to build GQRX-convention file names.
fn utc_stamp(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let (h, mi, s) = (
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60,
    );

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}")
}

/// Minimal RIFF/WAVE (and RF64) header walker: extracts sample rate, channel count,
/// bit depth and PCM-vs-float, then maps to a [`SampleFormat`].
fn wav_settings(path: &Path) -> Result<CaptureSettings> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut head = vec![0u8; 4096];
    let n = f.read(&mut head)?;
    let head = &head[..n];
    anyhow::ensure!(n >= 12, "file too small to be a WAV");

    let magic = &head[0..4];
    anyhow::ensure!(
        magic == b"RIFF" || magic == b"RF64",
        "not a RIFF/RF64 WAV (magic {:?})",
        String::from_utf8_lossy(magic)
    );
    anyhow::ensure!(&head[8..12] == b"WAVE", "missing WAVE form type");

    // Walk chunks starting at offset 12 to find "fmt ".
    let mut pos = 12usize;
    let (mut fmt_tag, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    while pos + 8 <= head.len() {
        let id = &head[pos..pos + 4];
        let sz = u32::from_le_bytes(head[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        if id == b"fmt " && body + 16 <= head.len() {
            fmt_tag = u16::from_le_bytes(head[body..body + 2].try_into().unwrap());
            channels = u16::from_le_bytes(head[body + 2..body + 4].try_into().unwrap());
            rate = u32::from_le_bytes(head[body + 4..body + 8].try_into().unwrap());
            bits = u16::from_le_bytes(head[body + 14..body + 16].try_into().unwrap());
            break;
        }
        // Chunks are word-aligned.
        pos = body + sz + (sz & 1);
    }
    anyhow::ensure!(rate > 0, "could not find a fmt chunk with a sample rate");
    if channels != 2 {
        // Not fatal: still report, caller may know it's I/Q interleaved differently.
        eprintln!("warning: WAV has {channels} channels (expected 2 for I/Q)");
    }

    // fmt_tag: 1 = PCM (int), 3 = IEEE float, 0xFFFE = WAVE_FORMAT_EXTENSIBLE.
    let format = match (fmt_tag, bits) {
        (3, _) => SampleFormat::F32,
        (_, 32) => SampleFormat::F32,
        (_, 16) => SampleFormat::I16,
        (_, 8) => SampleFormat::U8,
        _ => anyhow::bail!("unsupported WAV sample depth: tag={fmt_tag} bits={bits}"),
    };

    Ok(CaptureSettings {
        sample_rate: rate as f64,
        center_freq: None, // TODO: parse SDRconnect 'auxi' chunk for center freq (M1+)
        format,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gqrx_name() {
        let p = Path::new("/x/gqrx_20261213_022415_891000000_10000000_fc.raw");
        let s = gqrx_from_name(p).unwrap();
        assert_eq!(s.sample_rate, 10_000_000.0);
        assert_eq!(s.center_freq, Some(891_000_000.0));
        assert_eq!(s.format, SampleFormat::F32);
    }

    #[test]
    fn ignores_non_gqrx_name() {
        assert!(gqrx_from_name(Path::new("/x/capture.cs16")).is_none());
    }

    #[test]
    fn utc_stamp_matches_known_times() {
        assert_eq!(utc_stamp(0), "19700101_000000");
        assert_eq!(utc_stamp(1_000_000_000), "20010909_014640");
        assert_eq!(utc_stamp(1_765_593_855), "20251213_024415");
    }

    #[test]
    fn gqrx_name_roundtrips() {
        let name = gqrx_name(891_000_000.0, 10_000_000.0, 1_765_593_855);
        assert_eq!(name, "gqrx_20251213_024415_891000000_10000000_fc.raw");
        let s = gqrx_from_name(Path::new(&name)).unwrap();
        assert_eq!(s.center_freq, Some(891_000_000.0));
        assert_eq!(s.sample_rate, 10_000_000.0);
    }
}
