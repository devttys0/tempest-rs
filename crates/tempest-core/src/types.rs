//! Shared value types used across the whole workspace.

use serde::{Deserialize, Serialize};

/// Interleaved I/Q sample encoding of a raw capture or SDR stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SampleFormat {
    /// 32-bit IEEE float (GQRX `.raw`, SoapySDR `CF32`).
    F32,
    /// Signed 16-bit (`.cs16`, most raw SDR dumps, 16-bit WAV).
    I16,
    /// Unsigned 16-bit.
    U16,
    /// Signed 8-bit.
    I8,
    /// Unsigned 8-bit (RTL-SDR `.cu8`).
    U8,
}

impl SampleFormat {
    /// Bytes per scalar (one I or one Q value).
    pub fn scalar_bytes(self) -> usize {
        match self {
            SampleFormat::F32 => 4,
            SampleFormat::I16 | SampleFormat::U16 => 2,
            SampleFormat::I8 | SampleFormat::U8 => 1,
        }
    }

    /// Bytes per complex (I+Q) sample.
    pub fn complex_bytes(self) -> usize {
        2 * self.scalar_bytes()
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "f32" | "float" | "float32" | "cf32" => SampleFormat::F32,
            "i16" | "int16" | "s16" | "cs16" | "sc16" => SampleFormat::I16,
            "u16" | "uint16" => SampleFormat::U16,
            "i8" | "int8" | "s8" | "cs8" => SampleFormat::I8,
            "u8" | "uint8" | "cu8" => SampleFormat::U8,
            _ => return None,
        })
    }

    /// Label expected by TempestSDR's RawFile source parameter string.
    pub fn tempestsdr_label(self) -> &'static str {
        match self {
            SampleFormat::F32 => "float",
            SampleFormat::I16 => "int16",
            SampleFormat::U16 => "uint16",
            SampleFormat::I8 => "int8",
            SampleFormat::U8 => "uint8",
        }
    }
}

/// Everything needed to interpret a stream of I/Q samples.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaptureSettings {
    pub sample_rate: f64,
    /// RF center frequency in Hz, if known (from filename / WAV aux chunk / SDR).
    pub center_freq: Option<f64>,
    pub format: SampleFormat,
}

/// One plausible (height, fps) interpretation of the detected timing.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub height: u32,
    pub fps: f64,
    pub line_rate: f64,
    pub score: f32,
}

/// Output of the auto-detector.
#[derive(Clone, Debug)]
pub struct DetectedParams {
    pub frame_rate: f64,
    pub line_rate: f64,
    pub height: u32,
    /// Native samples per line = sample_rate / line_rate.
    pub samples_per_line: f64,
    /// Suggested display width (cosmetic; `height * aspect`).
    pub disp_width: u32,
    pub comb_snr: f32,
    pub frame_snr: f32,
    /// Alternate interpretations (octaves etc.), best first, excluding the primary.
    pub alternates: Vec<Candidate>,
}
