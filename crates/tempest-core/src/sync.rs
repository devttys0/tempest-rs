//! Sync tracking primitives for keeping a recovered image stable over time.
//!
//! The core piece is [`TrackingLoop`], a second-order (alpha-beta) control loop. A
//! free-running display's refresh and line rates are never *exactly* the nominal values,
//! so a static raster slowly rolls (vertically) and shears/scrolls (horizontally). Each
//! frame we measure the residual offset (by cross-correlation against the running
//! average) and feed it to a loop that estimates both the current offset (`phase`) and
//! its per-frame drift (`freq`), predicting where the next frame will land.
//!
//! The same loop drives vertical roll (units: lines/frame) and horizontal scroll (units:
//! samples/line). In batch reconstruction we register each frame directly; in live mode
//! the loop's prediction is what keeps latency low and the picture locked.

/// A second-order alpha-beta tracking loop.
#[derive(Clone, Copy, Debug)]
pub struct TrackingLoop {
    /// Current offset estimate (the quantity being tracked).
    phase: f64,
    /// Current per-step drift estimate (how fast `phase` moves each update).
    freq: f64,
    /// Proportional gain (corrects offset error).
    alpha: f64,
    /// Integral gain (corrects drift error).
    beta: f64,
}

impl TrackingLoop {
    /// Create a loop from a normalized loop bandwidth in `(0, 1]` (fraction of the update
    /// rate). Smaller = smoother/slower lock; larger = snappier but noisier. `init_freq`
    /// seeds the drift estimate (0.0 if unknown). Damping is fixed near critical (~0.7).
    pub fn new(loop_bw: f64, init_freq: f64) -> Self {
        let w = loop_bw.clamp(1e-4, 0.8);
        // Standard alpha-beta gains: alpha is the proportional (offset) gain, beta the
        // integral (drift) gain. beta = alpha^2/2 gives near-critical damping and keeps
        // the loop stable across the usable bandwidth range.
        let alpha = w;
        let beta = w * w / 2.0;
        TrackingLoop {
            phase: 0.0,
            freq: init_freq,
            alpha,
            beta,
        }
    }

    /// Predict the offset for the next sample without a measurement (free-run).
    pub fn predict(&self) -> f64 {
        self.phase + self.freq
    }

    /// Update with a freshly measured absolute offset; returns the new filtered estimate.
    pub fn update(&mut self, measured: f64) -> f64 {
        // Error between the measurement and our prediction.
        let predicted = self.phase + self.freq;
        let err = measured - predicted;
        self.phase = predicted + self.alpha * err;
        self.freq += self.beta * err;
        self.phase
    }

    /// Update with a measurement that is only known modulo `period` (a circular offset, e.g.
    /// a raster roll folded into `(-period/2, period/2]`). The error is taken the short way
    /// round and the phase is kept wrapped, so a steady drift that crosses the fold point
    /// does not appear as a jump of a whole period.
    pub fn update_wrapped(&mut self, measured: f64, period: f64) -> f64 {
        let err = wrap_signed(measured - self.predict(), period);
        let predicted = self.phase + self.freq;
        self.phase = wrap_signed(predicted + self.alpha * err, period);
        self.freq += self.beta * err;
        self.phase
    }

    pub fn phase(&self) -> f64 {
        self.phase
    }
    pub fn freq(&self) -> f64 {
        self.freq
    }

    /// Seed the current offset estimate (e.g. from the first measurement).
    pub fn set_phase(&mut self, phase: f64) {
        self.phase = phase;
    }

    /// Current prediction error magnitude is reported by the caller; this lets the loop
    /// bandwidth ("lock strength") be retuned live without losing the tracked state.
    pub fn set_bandwidth(&mut self, loop_bw: f64) {
        let w = loop_bw.clamp(1e-4, 0.8);
        self.alpha = w;
        self.beta = w * w / 2.0;
    }
}

/// Wrap `x` into `(-period/2, period/2]`: the signed short-way distance on a ring.
pub fn wrap_signed(x: f64, period: f64) -> f64 {
    if period <= 0.0 {
        return x;
    }
    let mut y = x.rem_euclid(period);
    if y > period / 2.0 {
        y -= period;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locks_constant_offset() {
        let mut loop_ = TrackingLoop::new(0.2, 0.0);
        for _ in 0..200 {
            loop_.update(5.0);
        }
        assert!(
            (loop_.phase() - 5.0).abs() < 0.05,
            "phase {}",
            loop_.phase()
        );
        assert!(loop_.freq().abs() < 0.05, "freq {}", loop_.freq());
    }

    #[test]
    fn tracks_linear_drift() {
        // Offset ramps by 0.3 per step: the loop should learn that drift and follow.
        let mut loop_ = TrackingLoop::new(0.25, 0.0);
        let mut truth = 0.0;
        for _ in 0..400 {
            truth += 0.3;
            loop_.update(truth);
        }
        assert!((loop_.freq() - 0.3).abs() < 0.02, "freq {}", loop_.freq());
        assert!((loop_.phase() - truth).abs() < 0.2, "phase err");
    }

    #[test]
    fn wrapped_drift_crosses_fold_without_jumping() {
        // A steady drift of 7 per step on a ring of 100, measured folded into (-50, 50]:
        // the loop must keep following through every fold instead of seeing a 100 jump.
        let period = 100.0;
        let mut loop_ = TrackingLoop::new(0.3, 0.0);
        let mut truth = 0.0f64;
        for _ in 0..300 {
            truth += 7.0;
            loop_.update_wrapped(wrap_signed(truth, period), period);
        }
        assert!((loop_.freq() - 7.0).abs() < 0.05, "freq {}", loop_.freq());
        let err = wrap_signed(loop_.phase() - truth, period);
        assert!(err.abs() < 0.5, "phase err {err}");
    }
}
