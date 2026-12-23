# Why video leaks produce a comb

Tempest's whole pipeline depends on one fact: a raster display repeats the same timing
pattern every line and every frame. Any signal that repeats with a fixed period has a
spectrum made only of evenly spaced spikes, and that spike train is the **comb**.

## 1. A video signal is a 1-D waveform with a fixed rhythm

A display doesn't send a picture. It sends a time series of pixel values, one pixel per
tick of the pixel clock, row by row:

```
| active pixels (W) | front porch | hsync | back porch |  ← one line, period T_L
  … repeated V_total times (incl. vertical blanking) …  ← one frame, period T_F
```

The timing is set by the video mode. For example, 1920×1080@60 uses a 148.5 MHz pixel
clock, 2200 total pixels per line and 1125 total lines. That gives:

- **line rate** f_L = 148.5 MHz / 2200 = **67.5 kHz**
- **frame rate** f_F = 67.5 kHz / 1125 = **60 Hz**

So f_L = N_total · f_F exactly, where N_total is the total line count including blanking.
That integer relation matters later.

## 2. Why a signal leaks at all

The video waveform (analog VGA voltages, or HDMI/DVI's fast TMDS bit edges) runs through
cables, connectors and PCB traces, and those act as accidental antennas. The radiated
energy is broadband, mostly at harmonics of the pixel and bit clocks. Its strength at any
moment depends on what's being drawn: bright versus dark pixels on VGA, or how many bit
transitions occur on TMDS.

So the radiated RF acts as a carrier whose amplitude follows the picture. In effect, the
display is an unintentional AM transmitter.

This carrier is incoherent: its exact frequency and phase are unknown and drifting. That's
why tempest throws phase away and works with the envelope |z| of the I/Q samples (step 1 in
[`detect.rs`](../crates/tempest-core/src/detect.rs)). Taking the envelope is AM
demodulation, and what's left is roughly the original video intensity waveform, e(t).

## 3. Why the envelope's spectrum is a comb

Write the envelope as a sum of per-line waveforms:

    e(t) = Σₙ pₙ(t − n·T_L)

Assume first that every line is identical, so pₙ = p. Then e(t) is p convolved with a
train of impulses spaced T_L apart. The Fourier transform of an impulse train with period
T_L is another impulse train, with spacing 1/T_L. So:

    E(f) = P(f) · (1/T_L) · Σₖ δ(f − k·f_L)

That means:

- **Energy exists only at multiples of f_L.** These are the comb's teeth.
- **P(f), the spectrum of one line, sets the height of each tooth.** Blanking and sync
  intervals have sharp edges and appear identically on every line, so P(f) is broad and
  the comb carries many harmonics.

Real lines are not all identical, because the picture content changes from line to line.
Two things still keep the energy concentrated:

1. **Blanking is the same on every line.** Every line has its dark porch-and-sync interval
   at the same horizontal position, whatever the content. Vertical structure in the image
   adds to this: window edges, text columns and UI borders tend to line up from one line
   to the next. All of these features repeat at T_L.
2. **The whole raster repeats every frame.** A mostly static screen repeats exactly every
   T_F, so all line-to-line variation lands on multiples of f_F. Around each line-rate
   tooth you get a cluster of sidebands spaced f_F apart. Because f_L = N_total · f_F, the
   line comb is a subset of the finer frame comb. (This is the same "energy clustered at
   line harmonics" structure that made NTSC color subcarrier interleaving possible.)

Vertical blanking adds one more feature. Dozens of dark lines once per frame produce a
strong low-frequency spike at f_F and its harmonics.

The teeth are not infinitely thin. Their width depends on capture length (resolution is
1/T_capture), clock jitter and drift. That's why tempest box-decimates the envelope
(step 2): it allows a long FFT, and therefore narrow bins, at low cost.

## 4. How tempest uses the comb

The comb directly measures the timing parameters needed to rebuild the image (see the
method summary at the top of [`detect.rs`](../crates/tempest-core/src/detect.rs)):

| Spectrum feature | Gives you |
|---|---|
| Strongest low-frequency peak | Frame rate f_F (from vertical blanking) |
| Tooth spacing | Line rate f_L |
| f_L / f_F | Total line count. Tempest scores every integer line count by comb energy at `height·fps` and its harmonics, which uses the integer relation from section 1. |

With f_L known, reconstruction is the inverse of raster scanning. Cut the 1-D envelope into
segments of `sample_rate / f_L` samples, stack them as rows, and every N_total rows is one
frame.

The comb also explains two of the detector's subtler steps:

- **Octave promotion (step 5).** With an odd line count or interlaced timing, the waveform
  can repeat only every two lines. The true fundamental is then f_L/2, and a half-rate comb
  appears. Picking the strongest comb naively would lock onto half the real line rate. When
  a strong half-rate comb is present, tempest promotes to the higher octave.
- **Time-domain refinement (steps 6–7).** An FFT bin can't resolve f_L precisely enough. An
  error of a fraction of a sample per line adds up over about 1000 lines, so the image
  shears or rolls. Tempest measures that drift in the folded raster and corrects the rate
  (`raster::refine_height`, `raster::refine_line_rate_drift` in
  [`raster.rs`](../crates/tempest-core/src/raster.rs)).

## 5. Why the comb also drives leak scanning

A comb in the envelope is a fingerprint of raster video: almost nothing else produces
evenly spaced spikes at a few tens of kHz with a ~60 Hz sub-structure.
[`scan.rs`](../crates/tempest-core/src/scan.rs) uses comb SNR to find leaks.

A comb can still appear where no image can be recovered. The pixel-clock leak is broadband,
so the comb's timing shows up across much of the spectrum, even at frequencies where the
picture content has washed out. That's why the live range scan ranks candidates by content
coherence (how well a real image locks) rather than raw comb strength. Comb SNR shows that
a display is there; coherence shows whether you can read it.

## In short

The display scans its image at a fixed line and frame period. Its emissions are
amplitude-modulated by that scan, and a periodic modulation has a line spectrum. Tempest
reads the tooth spacing to recover the scan timing, then uses that timing to fold the 1-D
signal back into a 2-D picture.
