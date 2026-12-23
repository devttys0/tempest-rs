# Offline enhancement test harness

A throwaway, out-of-tree rig for answering one question before any image-enhancement
work lands in tempest-rs: **does generic image enhancement meaningfully improve this
rig's recovered frames, or is the limit the channel physics?**

It operates on a PNG produced by `tempest render`, so it is fully decoupled from the
Rust code and needs no changes to the tool.

## Pipeline

1. Capture + reconstruct with the existing CLI (nothing here touches the SDR):

   ```sh
   tempest capture --profile "Wyze Cam Pan v2 @ 893 MHz" --seconds 12 -o /tmp/cap
   tempest render /tmp/cap/gqrx_*.raw --out baseline.png \
       --line-rate 33752.1 --height 1687 --start 2 --seconds 8 --frames 240
   ```

2. **Experiment A — classical** (numpy/scipy/pillow; cannot hallucinate). Vertical
   auto-center, guided-filter denoise, percentile stretch + CLAHE, anisotropic unsharp.
   Writes variant PNGs, a 2x2 montage, and a no-reference metrics table.

   ```sh
   python3 -I enhance_classical.py baseline.png out_classical/
   ```

3. **Experiment B — off-the-shelf DL** (Real-ESRGAN general-x4v3, BSD-3, via ONNX
   Runtime CPU). Runs on the centered frame, crops to content, upscales 4x, and compares
   against plain bicubic 4x so any *invented* detail is attributable to the model.

   ```sh
   python3 -m venv dlvenv && dlvenv/bin/pip install onnxruntime pillow numpy
   # model: HF julienkay/Real-ESRGAN-onnx -> onnx/realesr-general-x4v3.onnx
   dlvenv/bin/python -I enhance_dl.py out_classical/A0_centered.png realesr-general-x4v3.onnx out_dl/
   ```

## Metrics

Each variant reports: `rms_contrast`, `lap_var_sharpness`, `vgrad_energy`,
`hgrad_energy`, `entropy_bits`. The vertical/horizontal gradient-energy ratio is the key
number: for this rig it sits at ~250-370x in every variant, quantifying the horizontal
bandwidth limit that no enhancement can undo.

## What the first run showed (2026-12-13, live Wyze capture)

- Classical denoise+contrast+sharpen genuinely improves legibility, safely, in ~3.5 s CPU.
- Real-ESRGAN looks crisper but paints invented horizontal micro-texture where no
  information was captured, worsening the v/h anisotropy (370x) and recovering no new
  content. A generic natural-image prior hallucinates — unsafe for eavesdropping evidence.
- Conclusion: a cheap classical post-filter captures most of the real, safe gain; a
  generic DL model does not help and can mislead. Only a channel-matched model (the
  deep-tempest approach retrained for this analog camera leak) could do better, and it
  would still be bounded by horizontal bandwidth.

Dependencies (numpy, scipy, pillow for A; onnxruntime for B) are intentionally kept out
of the Rust build. The venv and the .onnx weights live outside the repo.
