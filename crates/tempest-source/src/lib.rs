//! tempest-source: I/Q sources for tempest-rs.
//!
//! A [`IqSource`] yields interleaved baseband samples plus the [`CaptureSettings`]
//! needed to interpret them. The same trait backs file playback and live SDRs, so the
//! DSP pipeline downstream never needs to know which it is talking to.

use anyhow::Result;
use num_complex::Complex;
use tempest_core::CaptureSettings;

pub mod file;
pub mod settings;

#[cfg(feature = "soapy")]
pub mod sdr;

pub use file::FileSource;
pub use settings::detect_file_settings;

#[cfg(feature = "soapy")]
pub use sdr::{enumerate as enumerate_devices, DeviceInfo, SoapyConfig, SoapySource};

/// A source of baseband I/Q samples.
pub trait IqSource: Send {
    /// Settings describing how to interpret the samples this source yields.
    fn settings(&self) -> CaptureSettings;

    /// Fill `buf` with up to `buf.len()` complex samples; returns how many were written.
    /// Returns `Ok(0)` at end-of-stream (file EOF).
    fn read(&mut self, buf: &mut [Complex<f32>]) -> Result<usize>;
}
