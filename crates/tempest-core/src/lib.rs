//! tempest-core: I/O-free DSP for tempest-rs.
//!
//! - [`types`]: shared value types (sample formats, capture settings, detection output).
//! - [`detect`]: automatic frame/line-rate and line-count detection.
//! - [`raster`]: envelope -> grayscale frame reconstruction.
//! - [`enhance`]: classical (non-DL) image enhancement of recovered frames.

pub mod detect;
pub mod enhance;
pub mod profile;
pub mod raster;
pub mod scan;
pub mod sync;
pub mod types;

pub use detect::{detect, display_spectrum, snr_db, snr_ratio, DetectOpts, SpectrumView};
pub use enhance::{enhance_gray, EnhanceParams};
pub use profile::{Profile, ProfileStore};
pub use raster::{
    center_on_content, content_coherence, default_width, deshear_line_rate, merge_row_pairs,
    reconstruct, refine_line_rate, Frame, FramePlayer, RasterParams, SyncError,
};
pub use scan::{dedup_hits, scan_center, scan_iq, ScanHit, ScanOpts};
pub use sync::{wrap_signed, TrackingLoop};
pub use types::{Candidate, CaptureSettings, DetectedParams, SampleFormat};
