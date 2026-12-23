#!/usr/bin/env python3
"""
Offline enhancement test harness, experiment B: a real off-the-shelf DL restorer
(Real-ESRGAN general-x4v3, BSD-3) via ONNX Runtime. Runs on the already-centered
grayscale frame, crops to the content region, upscales 4x, and compares against a
plain bicubic 4x resize so that any *invented* detail is attributable to the model.

Usage:
    python3 -I enhance_dl.py <centered_gray.png> <model.onnx> <out_dir>
numpy + pillow + onnxruntime only.
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.0


def content_bbox(img, pad=16):
    col = img.std(axis=0)
    row = np.abs(np.diff(img, axis=1)).mean(axis=1)
    cx = np.where(col > np.percentile(col, 55))[0]
    ry = np.where(row > np.percentile(row, 50))[0]
    x0, x1 = (cx[0], cx[-1]) if len(cx) else (0, img.shape[1])
    y0, y1 = (ry[0], ry[-1]) if len(ry) else (0, img.shape[0])
    return (max(0, x0 - pad), max(0, y0 - pad),
            min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad))


def run_model(sess, gray):
    """gray HxW [0,1] -> 4x gray [0,1] via RGB-replicated Real-ESRGAN."""
    rgb = np.repeat(gray[None], 3, axis=0)[None].astype(np.float32)  # 1,3,H,W
    out = sess.run(None, {sess.get_inputs()[0].name: rgb})[0]
    out = np.clip(out[0], 0, 1)          # 3,H*4,W*4
    return out.mean(axis=0)              # back to gray


def metrics(img):
    lap = (-4 * img + np.roll(img, 1, 0) + np.roll(img, -1, 0)
           + np.roll(img, 1, 1) + np.roll(img, -1, 1))
    gy = np.diff(img, axis=0); gx = np.diff(img, axis=1)
    h, _ = np.histogram(img, 256, (0, 1)); p = h / h.sum(); p = p[p > 0]
    return {"rms_contrast": float(img.std()),
            "lap_var_sharpness": float(lap.var()),
            "vgrad_energy": float((gy ** 2).mean()),
            "hgrad_energy": float((gx ** 2).mean()),
            "entropy_bits": float(-(p * np.log2(p)).sum())}


def to_rgb(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")


def label(im, text):
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except Exception:
        f = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 38], fill=(0, 0, 0))
    d.text((8, 5), text, fill=(255, 255, 0), font=f)
    return im


def main():
    centered_path, model_path, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    g = load_gray(centered_path)
    x0, y0, x1, y1 = content_bbox(g)
    crop = g[y0:y1, x0:x1]
    # cap crop width so CPU 4x stays quick
    if crop.shape[1] > 900:
        crop = crop[:, :900]
    print(f"content crop: {crop.shape[1]}x{crop.shape[0]} (from bbox {x0},{y0},{x1},{y1})")

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    import time
    t = time.time()
    sr = run_model(sess, crop)
    print(f"Real-ESRGAN 4x inference: {time.time()-t:.1f}s -> {sr.shape[1]}x{sr.shape[0]}")

    # reference: plain bicubic 4x of the same crop (no learned prior)
    bic = np.asarray(to_rgb(crop).resize((crop.shape[1]*4, crop.shape[0]*4),
                                         Image.BICUBIC).convert("L"), np.float32)/255.0

    # also: Real-ESRGAN output put through the same CLAHE-ish contrast as classical A1
    def stretch(a, lo=1, hi=99):
        p0, p1 = np.percentile(a, [lo, hi]); return np.clip((a-p0)/max(p1-p0,1e-6),0,1)
    sr_c = stretch(sr)

    variants = {"B0_bicubic4x": bic, "B1_RealESRGAN4x": sr, "B2_RealESRGAN4x+contrast": sr_c}
    report = {}
    for n, a in variants.items():
        Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8),"L").save(os.path.join(outdir,n+".png"))
        report[n] = metrics(a)

    panels = [label(to_rgb(v), n) for n, v in variants.items()]
    pw = max(p.width for p in panels); ph = max(p.height for p in panels)
    gap = 12
    M = Image.new("RGB", (len(panels)*pw+(len(panels)+1)*gap, ph+2*gap), (40,40,40))
    for i,p in enumerate(panels):
        M.paste(p, (gap+i*(pw+gap), gap))
    M.save(os.path.join(outdir, "montage_dl.png"))
    json.dump(report, open(os.path.join(outdir,"metrics_dl.json"),"w"), indent=2)

    keys=["rms_contrast","lap_var_sharpness","vgrad_energy","hgrad_energy","entropy_bits"]
    print(f"\n{'variant':30s} "+" ".join(f"{k:>16s}" for k in keys))
    for n,m in report.items():
        print(f"{n:30s} "+" ".join(f"{m[k]:16.5g}" for k in keys))
    print("\nsaved:", os.path.join(outdir,"montage_dl.png"))


if __name__ == "__main__":
    main()
