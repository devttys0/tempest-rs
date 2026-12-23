//! Memory-mapped capture-file source and format conversion.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use memmap2::Mmap;
use num_complex::Complex;
use tempest_core::{CaptureSettings, SampleFormat};

use crate::IqSource;

/// A capture file opened read-only via mmap. Streams/paces nothing by itself; the
/// live-playback pacing belongs to the source thread (see docs/PLAN.md, M3).
pub struct FileSource {
    mmap: Mmap,
    settings: CaptureSettings,
    /// Byte offset of the first sample (0 for headerless raw; past the header for WAV).
    data_offset: usize,
    /// Read cursor, in complex samples from `data_offset`.
    cursor: usize,
}

impl FileSource {
    pub fn open(path: &Path, settings: CaptureSettings, data_offset: usize) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.with_context(|| "mmap capture file")?;
        Ok(FileSource {
            mmap,
            settings,
            data_offset,
            cursor: 0,
        })
    }

    /// Total number of complex samples available.
    pub fn len_samples(&self) -> usize {
        (self.mmap.len().saturating_sub(self.data_offset)) / self.settings.format.complex_bytes()
    }

    /// Read `count` complex samples starting at a given sample index, without moving
    /// the playback cursor. Handy for the detector (analyze a window mid-file).
    pub fn read_window(&self, start_sample: usize, count: usize) -> Vec<Complex<f32>> {
        let cb = self.settings.format.complex_bytes();
        let start_byte = self.data_offset + start_sample * cb;
        let avail = self.mmap.len().saturating_sub(start_byte) / cb;
        let n = count.min(avail);
        let bytes = &self.mmap[start_byte..start_byte + n * cb];
        convert(bytes, self.settings.format)
    }
}

impl IqSource for FileSource {
    fn settings(&self) -> CaptureSettings {
        self.settings.clone()
    }

    fn read(&mut self, buf: &mut [Complex<f32>]) -> Result<usize> {
        let got = self.read_window(self.cursor, buf.len());
        buf[..got.len()].copy_from_slice(&got);
        self.cursor += got.len();
        Ok(got.len())
    }
}

/// Convert interleaved I/Q bytes of a given format to `Complex<f32>` in [-1, 1].
pub fn convert(bytes: &[u8], format: SampleFormat) -> Vec<Complex<f32>> {
    let sb = format.scalar_bytes();
    let n = bytes.len() / (2 * sb);
    let mut out = Vec::with_capacity(n);
    let scalar = |b: &[u8]| -> f32 {
        match format {
            SampleFormat::F32 => f32::from_le_bytes(b.try_into().unwrap()),
            SampleFormat::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f32 / 32768.0,
            SampleFormat::U16 => {
                (u16::from_le_bytes(b.try_into().unwrap()) as f32 - 32768.0) / 32768.0
            }
            SampleFormat::I8 => b[0] as i8 as f32 / 128.0,
            SampleFormat::U8 => (b[0] as f32 - 128.0) / 128.0,
        }
    };
    for k in 0..n {
        let base = k * 2 * sb;
        let i = scalar(&bytes[base..base + sb]);
        let q = scalar(&bytes[base + sb..base + 2 * sb]);
        out.push(Complex::new(i, q));
    }
    out
}
