#!/usr/bin/env python3
"""
Offline enhancement test harness for tempest-rs reconstructed frames (experiment A:
classical, non-hallucinating enhancement). Reads a grayscale PNG rendered by
`tempest render`, produces several enhanced variants + a labeled montage + a metrics
table. numpy/scipy/pillow only -- no DL, no network.

Usage:
    python3 -I enhance_classical.py <input.png> <out_dir>
"""
import sys, json
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter, median_filter
from PIL import Image, ImageDraw, ImageFont


# ---------- helpers ----------
def load_gray(path):
    im = Image.open(path).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def save_gray(arr, path):
    a = np.clip(arr, 0, 1) * 255.0
    Image.fromarray(a.astype(np.uint8), "L").save(path)


def row_activity(img):
    """Per-row local detail: std of horizontal gradient."""
    g = np.abs(np.diff(img, axis=1))
    return g.mean(axis=1)


def center_vertically(img):
    """The reconstructed frame wraps vertically (a flat sync/blank band splits the
    content). Roll so the flattest contiguous band sits at the bottom, joining the
    content. Display-only; identical to what the GUI's auto-center does vertically."""
    act = row_activity(img)
    H = len(act)
    # smooth activity, find the longest low-activity run (the blank band)
    k = max(3, H // 50)
    sm = uniform_filter(act, size=k, mode="wrap")
    thresh = np.percentile(sm, 25)
    low = sm < thresh
    # find longest run of `low` on the circular array
    best_start, best_len = 0, 0
    dbl = np.concatenate([low, low])
    n = len(low)
    run_start = 0
    cur = 0
    for idx in range(2 * n):
        if dbl[idx]:
            if cur == 0:
                run_start = idx
            cur += 1
            if cur > best_len:
                best_len = min(cur, n)
                best_start = run_start % n
        else:
            cur = 0
    # center of the blank band -> move it to the bottom edge
    band_center = (best_start + best_len // 2) % n
    shift = (n - 1 - band_center) % n
    return np.roll(img, shift, axis=0)


# ---------- enhancement stages ----------
def guided_filter(img, radius=4, eps=1e-3):
    """Fast edge-preserving smoother (He et al. guided filter, self-guided)."""
    I = img
    mean = lambda x: uniform_filter(x, size=2 * radius + 1, mode="nearest")
    mean_I = mean(I)
    mean_II = mean(I * I)
    var_I = mean_II - mean_I * mean_I
    a = var_I / (var_I + eps)
    b = mean_I - a * mean_I
    return mean(a) * I + mean(b)


def percentile_stretch(img, lo=1.0, hi=99.0):
    a, b = np.percentile(img, [lo, hi])
    if b - a < 1e-6:
        return img
    return np.clip((img - a) / (b - a), 0, 1)


def clahe(img, tiles=(8, 8), clip=2.5, nbins=256):
    """Contrast-limited adaptive histogram equalization, pure numpy."""
    H, W = img.shape
    ty, tx = tiles
    ys = np.linspace(0, H, ty + 1).astype(int)
    xs = np.linspace(0, W, tx + 1).astype(int)
    # build a mapping (CDF) per tile center
    maps = np.zeros((ty, tx, nbins), dtype=np.float32)
    centers_y = ((ys[:-1] + ys[1:]) / 2).astype(int)
    centers_x = ((xs[:-1] + xs[1:]) / 2).astype(int)
    for iy in range(ty):
        for ix in range(tx):
            tile = img[ys[iy]:ys[iy + 1], xs[ix]:xs[ix + 1]]
            hist, _ = np.histogram(tile, bins=nbins, range=(0, 1))
            # clip
            limit = max(1.0, clip * tile.size / nbins)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / nbins
            cdf = np.cumsum(hist)
            cdf = (cdf - cdf.min()) / max(cdf.max() - cdf.min(), 1e-6)
            maps[iy, ix] = cdf
    # bilinearly interpolate the tile maps across the image
    out = np.empty_like(img)
    idx = np.clip((img * (nbins - 1)).astype(int), 0, nbins - 1)
    for y in range(H):
        # find vertical neighbors
        fy = np.searchsorted(centers_y, y)
        iy1 = np.clip(fy, 0, ty - 1)
        iy0 = np.clip(fy - 1, 0, ty - 1)
        y0, y1 = centers_y[iy0], centers_y[iy1]
        wy = 0.0 if y1 == y0 else np.clip((y - y0) / (y1 - y0), 0, 1)
        row_idx = idx[y]
        for ix_block in range(1):
            pass
        fx = np.searchsorted(centers_x, np.arange(W))
        ix1 = np.clip(fx, 0, tx - 1)
        ix0 = np.clip(fx - 1, 0, tx - 1)
        x0 = centers_x[ix0]; x1 = centers_x[ix1]
        wx = np.where(x1 == x0, 0.0, np.clip((np.arange(W) - x0) / np.maximum(x1 - x0, 1), 0, 1))
        m00 = maps[iy0, ix0, row_idx]
        m01 = maps[iy0, ix1, row_idx]
        m10 = maps[iy1, ix0, row_idx]
        m11 = maps[iy1, ix1, row_idx]
        top = m00 * (1 - wx) + m01 * wx
        bot = m10 * (1 - wx) + m11 * wx
        out[y] = top * (1 - wy) + bot * wy
    return out


def unsharp(img, sigma=(1.2, 2.5), amount=1.1):
    """Anisotropic unsharp mask. sigma=(sigma_y, sigma_x). Horizontal is bandwidth-
    limited, so we sharpen vertically more than horizontally."""
    blur = gaussian_filter(img, sigma=sigma)
    return np.clip(img + amount * (img - blur), 0, 1)


# ---------- metrics (no-reference) ----------
def metrics(img):
    # sharpness: variance of Laplacian
    lap = (-4 * img
           + np.roll(img, 1, 0) + np.roll(img, -1, 0)
           + np.roll(img, 1, 1) + np.roll(img, -1, 1))
    # anisotropic gradient energy
    gy = np.diff(img, axis=0)
    gx = np.diff(img, axis=1)
    hist, _ = np.histogram(img, bins=256, range=(0, 1))
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    return {
        "rms_contrast": float(img.std()),
        "lap_var_sharpness": float(lap.var()),
        "vgrad_energy": float((gy ** 2).mean()),
        "hgrad_energy": float((gx ** 2).mean()),
        "entropy_bits": entropy,
    }


# ---------- montage ----------
def content_crop(img, pad=10):
    act = row_activity(img)
    k = max(3, len(act) // 50)
    sm = uniform_filter(act, size=k, mode="nearest")
    keep = np.where(sm > np.percentile(sm, 55))[0]
    if len(keep) < 10:
        return 0, img.shape[0]
    return max(0, keep[0] - pad), min(img.shape[0], keep[-1] + pad)


def to_img(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")


def label(im, text):
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
    d.text((8, 4), text, fill=(255, 255, 0), font=font)
    return im


def main():
    inp, outdir = sys.argv[1], sys.argv[2]
    import os
    os.makedirs(outdir, exist_ok=True)
    raw = load_gray(inp)
    centered = center_vertically(raw)

    variants = {}
    variants["A0_centered"] = centered
    variants["A1_contrast(stretch+CLAHE)"] = clahe(percentile_stretch(centered), clip=2.0)
    den = guided_filter(centered, radius=4, eps=2e-3)
    variants["A2_denoise+sharpen"] = unsharp(den, sigma=(1.2, 3.0), amount=1.2)
    full = unsharp(clahe(percentile_stretch(guided_filter(centered, radius=3, eps=1.5e-3)), clip=2.2),
                   sigma=(1.1, 2.6), amount=1.0)
    variants["A3_full(denoise+CLAHE+sharpen)"] = full

    # save + metrics
    report = {}
    for name, arr in variants.items():
        fn = name.replace("(", "_").replace(")", "").replace("+", "-").replace(" ", "")
        save_gray(arr, os.path.join(outdir, fn + ".png"))
        report[name] = metrics(arr)

    # content-cropped montage (2 cols)
    y0, y1 = content_crop(centered)
    panels = [label(to_img(v[y0:y1]), n) for n, v in variants.items()]
    pw = max(p.width for p in panels)
    ph = max(p.height for p in panels)
    cols, rows = 2, 2
    gap = 12
    montage = Image.new("RGB", (cols * pw + (cols + 1) * gap, rows * ph + (rows + 1) * gap),
                         (40, 40, 40))
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        montage.paste(p, (gap + c * (pw + gap), gap + r * (ph + gap)))
    montage.save(os.path.join(outdir, "montage_classical.png"))

    with open(os.path.join(outdir, "metrics_classical.json"), "w") as f:
        json.dump(report, f, indent=2)
    # pretty print
    keys = ["rms_contrast", "lap_var_sharpness", "vgrad_energy", "hgrad_energy", "entropy_bits"]
    print(f"{'variant':34s} " + " ".join(f"{k:>16s}" for k in keys))
    for n, m in report.items():
        print(f"{n:34s} " + " ".join(f"{m[k]:16.5g}" for k in keys))
    print("\nsaved montage:", os.path.join(outdir, "montage_classical.png"))


if __name__ == "__main__":
    main()
