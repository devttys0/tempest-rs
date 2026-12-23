//! Live SoapySDR source (feature = "soapy").
//!
//! Compiled only when the `soapy` feature is enabled, since it links the SoapySDR C
//! library. One code path backs every SoapySDR driver (RTL-SDR, SDRplay/RSPdx, Airspy,
//! HackRF, ...); the DSP pipeline downstream sees the same [`IqSource`] it gets from a
//! capture file.

use anyhow::{anyhow, Context, Result};
use num_complex::Complex;
use soapysdr::{Device, Direction, ErrorCode};
use tempest_core::{CaptureSettings, SampleFormat};

use crate::IqSource;

const RX: Direction = Direction::Rx;

/// Human-facing summary of one enumerated SoapySDR device.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Driver key, e.g. `sdrplay`, `rtlsdr`, `airspy`.
    pub driver: String,
    /// Friendly label the driver reports, e.g. `SDRplay Dev0 RSPdx 223801CB48`.
    pub label: String,
    /// Device serial, when the driver exposes one.
    pub serial: String,
    /// The full `key=value,...` argument string to hand back to [`SoapyConfig::args`].
    pub args: String,
}

/// Enumerate connected SoapySDR devices. Returns an empty list if none are present
/// (or if enumeration fails, e.g. no modules installed).
pub fn enumerate() -> Vec<DeviceInfo> {
    soapysdr::enumerate("")
        .unwrap_or_default()
        .into_iter()
        .map(|a| DeviceInfo {
            driver: a.get("driver").unwrap_or_default().to_string(),
            label: a.get("label").unwrap_or_default().to_string(),
            serial: a.get("serial").unwrap_or_default().to_string(),
            args: a.to_string(),
        })
        .collect()
}

/// How to open and tune a live device. `gain = None` selects hardware AGC when the
/// device supports it; `Some(db)` fixes a manual gain and disables AGC.
#[derive(Clone, Debug)]
pub struct SoapyConfig {
    /// SoapySDR argument string (e.g. `"driver=sdrplay"`), or empty for the first device.
    pub args: String,
    pub sample_rate: f64,
    pub center_freq: f64,
    pub channel: usize,
    pub gain: Option<f64>,
    pub antenna: Option<String>,
    pub bandwidth: Option<f64>,
    /// Enable the antenna bias-tee (driver setting `biasT_ctrl`), when supported.
    pub bias_tee: bool,
}

impl SoapyConfig {
    pub fn new(args: impl Into<String>, sample_rate: f64, center_freq: f64) -> Self {
        SoapyConfig {
            args: args.into(),
            sample_rate,
            center_freq,
            channel: 0,
            gain: None,
            antenna: None,
            bandwidth: None,
            bias_tee: false,
        }
    }
}

pub struct SoapySource {
    dev: Device,
    rx: soapysdr::RxStream<Complex<f32>>,
    channel: usize,
    settings: CaptureSettings,
    /// Count of overflow events ("O" dropouts) seen since opening; data was lost.
    overflows: u64,
}

impl SoapySource {
    /// Open and tune a device per `cfg`, then activate its RX stream.
    pub fn open(cfg: &SoapyConfig) -> Result<Self> {
        let ch = cfg.channel;
        let dev = Device::new(&*cfg.args)
            .with_context(|| format!("opening SoapySDR device \"{}\"", cfg.args))?;

        dev.set_sample_rate(RX, ch, cfg.sample_rate)
            .context("set sample rate")?;
        dev.set_frequency(RX, ch, cfg.center_freq, ())
            .context("set center frequency")?;

        if let Some(bw) = cfg.bandwidth {
            // Not fatal if the driver rejects an exact value.
            let _ = dev.set_bandwidth(RX, ch, bw);
        }
        if let Some(ant) = &cfg.antenna {
            dev.set_antenna(RX, ch, ant.as_bytes())
                .with_context(|| format!("select antenna \"{ant}\""))?;
        }

        match cfg.gain {
            Some(g) => {
                if dev.has_gain_mode(RX, ch).unwrap_or(false) {
                    let _ = dev.set_gain_mode(RX, ch, false); // manual
                }
                dev.set_gain(RX, ch, g).context("set gain")?;
            }
            None => {
                if dev.has_gain_mode(RX, ch).unwrap_or(false) {
                    dev.set_gain_mode(RX, ch, true).context("enable AGC")?;
                }
            }
        }

        if cfg.bias_tee {
            // Driver-specific; log-and-continue rather than fail the capture.
            let _ = dev.write_setting("biasT_ctrl", "true");
        }

        let mut rx = dev
            .rx_stream::<Complex<f32>>(&[ch])
            .context("create RX stream")?;
        rx.activate(None).context("activate RX stream")?;

        Ok(SoapySource {
            dev,
            rx,
            channel: ch,
            settings: CaptureSettings {
                sample_rate: cfg.sample_rate,
                center_freq: Some(cfg.center_freq),
                format: SampleFormat::F32,
            },
            overflows: 0,
        })
    }

    /// Valid gain range (dB) for the open channel.
    pub fn gain_range(&self) -> Result<(f64, f64)> {
        let r = self.dev.gain_range(RX, self.channel)?;
        Ok((r.minimum, r.maximum))
    }

    /// The antenna and analog bandwidth (Hz) actually in effect on the open channel, as the
    /// driver reports them (its defaults when none were requested). `None` where the
    /// driver cannot say.
    pub fn active_antenna_bandwidth(&self) -> (Option<String>, Option<f64>) {
        (
            self.dev
                .antenna(RX, self.channel)
                .ok()
                .filter(|a| !a.is_empty()),
            self.dev
                .bandwidth(RX, self.channel)
                .ok()
                .filter(|&b| b > 0.0),
        )
    }

    /// Available antenna names for the open channel.
    pub fn antennas(&self) -> Vec<String> {
        self.dev.antennas(RX, self.channel).unwrap_or_default()
    }

    /// Re-tune the center frequency on the fly.
    pub fn set_frequency(&self, hz: f64) -> Result<()> {
        self.dev.set_frequency(RX, self.channel, hz, ())?;
        Ok(())
    }

    /// Set a manual gain (dB), disabling AGC first if the device supports modes.
    pub fn set_gain(&self, gain: f64) -> Result<()> {
        if self.dev.has_gain_mode(RX, self.channel).unwrap_or(false) {
            let _ = self.dev.set_gain_mode(RX, self.channel, false);
        }
        self.dev.set_gain(RX, self.channel, gain)?;
        Ok(())
    }

    /// Generic passthrough for driver settings (e.g. `biasT_ctrl`, `rfnotch_ctrl`).
    pub fn write_setting(&self, key: &str, value: &str) -> Result<()> {
        self.dev.write_setting(key, value)?;
        Ok(())
    }

    /// Number of overflow dropouts observed so far (samples lost to USB/host stalls).
    pub fn overflows(&self) -> u64 {
        self.overflows
    }
}

impl Drop for SoapySource {
    fn drop(&mut self) {
        let _ = self.rx.deactivate(None);
    }
}

impl IqSource for SoapySource {
    fn settings(&self) -> CaptureSettings {
        self.settings.clone()
    }

    /// Read one chunk. Overflows are counted and retried (the stream stays live after a
    /// dropout); a timeout yields `Ok(0)` meaning "no samples this call" — for a live
    /// source that is a transient, never end-of-stream, so callers should keep reading.
    fn read(&mut self, buf: &mut [Complex<f32>]) -> Result<usize> {
        loop {
            match self.rx.read(&mut [buf], 1_000_000) {
                Ok(n) => return Ok(n),
                Err(e) if e.code == ErrorCode::Overflow => {
                    self.overflows += 1;
                    continue;
                }
                Err(e) if e.code == ErrorCode::Timeout => return Ok(0),
                Err(e) => return Err(anyhow!("SoapySDR read failed: {e}")),
            }
        }
    }
}
