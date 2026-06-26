#!/usr/bin/env python3
"""
Run a trained Restormer on a (possibly large) FITS image via overlapping tiles.

Usage:
    python infer_restormer.py <input.fit> [output.fit] [--weights restormer_output/best_model.pt]

The model was trained on PNG-derived crops in roughly [0, 255], normalized to
[-1, 1] via /127.5 - 1.0. A real telescope FITS has a different dynamic range,
so we linearly map [lo, hi] = [p0.1, p99.9] of the input to [0, 255] before the
model, then invert that mapping on the output so the result keeps the input's
physical value range (and displays identically in s1.py).
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from astropy.io import fits

from train_restormer import Restormer, estimate_sigma


def make_weight(tile, edge):
    """1D smooth ramp -> 2D feather window for seamless tile blending."""
    w = np.ones(tile, np.float32)
    if edge > 0:
        ramp = np.linspace(0, 1, edge, endpoint=False, dtype=np.float32)
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
    return np.outer(w, w)


@torch.no_grad()
def deblur(model, img01, device, tile=512, overlap=64, sigma=None):
    """img01: HxW float32 in [0,1]. Returns deblurred HxW in [0,1].

    The model is noise-conditioned (2-channel input): channel 1 is a constant
    noise-level map. If `sigma` is None it is estimated per-tile from the input
    (in [-1,1] units); pass a value to override it as a manual denoise/sharpen
    dial (higher sigma -> the model denoises more / sharpens less)."""
    H, W = img01.shape
    step = tile - overlap
    win = make_weight(tile, overlap)

    acc = np.zeros((H, W), np.float32)
    wacc = np.zeros((H, W), np.float32)

    ys = list(range(0, max(1, H - overlap), step))
    xs = list(range(0, max(1, W - overlap), step))
    use_amp = device.type == 'cuda'
    cond = model.patch_embed.proj.in_channels >= 2  # noise-conditioned model?
    n = 0
    for y in ys:
        for x in xs:
            y0, x0 = min(y, H - tile) if H >= tile else 0, min(x, W - tile) if W >= tile else 0
            y0, x0 = max(0, y0), max(0, x0)
            th, tw = min(tile, H), min(tile, W)
            patch = img01[y0:y0 + th, x0:x0 + tw]

            t = torch.from_numpy(patch).to(device)[None, None] * 2.0 - 1.0
            if cond:
                s = sigma if sigma is not None else estimate_sigma((patch * 2.0 - 1.0))
                smap = torch.full_like(t, float(s))
                t = torch.cat([t, smap], dim=1)
            with torch.amp.autocast('cuda', enabled=use_amp):
                out = model(t).float()
            out = ((out[0, 0].cpu().numpy() + 1.0) / 2.0)

            wsub = win[:th, :tw]
            acc[y0:y0 + th, x0:x0 + tw] += out * wsub
            wacc[y0:y0 + th, x0:x0 + tw] += wsub
            n += 1
            print(f"\r  tile {n}/{len(ys)*len(xs)}", end="", flush=True)
    print()
    wacc[wacc == 0] = 1.0
    return np.clip(acc / wacc, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output", nargs="?", default=None)
    ap.add_argument("--weights", default="restormer_output/best_model_noisecond.pt")
    # tile MUST match the training patch size (256). Restormer uses global
    # attention, so running on larger tiles skews its normalization and
    # under-drives the tile periphery -> uneven, centre-heavy processing.
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=48)
    ap.add_argument("--sigma", type=float, default=None,
                    help="Override noise-conditioning sigma ([-1,1] units, e.g. "
                         "0.02). Higher = more denoising / gentler sharpening. "
                         "Omit to auto-estimate per tile.")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="Restoration strength alpha in [0,1]: output is "
                         "alpha*restored + (1-alpha)*input. 1.0 = full restore, "
                         "0.5 = half sharpening (and half the amplified grain), "
                         "0.0 = untouched input. A direct sharpness/noise dial.")
    args = ap.parse_args()

    out_path = args.output or str(Path(args.input).with_suffix("")) + "_restormer.fit"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- load model ---
    model = Restormer().to(device).eval()
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state['model'] if isinstance(state, dict) and 'model' in state else state)
    print(f"Loaded weights: {args.weights}")

    # --- load image & normalize to [0,1] over robust range ---
    with fits.open(args.input) as hdul:
        hdu = hdul[0]
        data = hdu.data.astype(np.float32)
        header = hdu.header
    lo = float(np.percentile(data, 0.1))
    hi = float(np.percentile(data, 99.9))
    if hi <= lo:
        hi = float(data.max()) or 1.0
        lo = float(data.min())
    print(f"Input {data.shape}  range[min={data.min():.1f},max={data.max():.1f}]  map[{lo:.1f},{hi:.1f}]->[0,255]")
    img01 = np.clip((data - lo) / (hi - lo), 0.0, 1.0)

    # --- tiled deblur ---
    if args.sigma is not None:
        print(f"Noise conditioning: FIXED sigma={args.sigma}")
    else:
        print(f"Noise conditioning: auto-estimated per tile "
              f"(whole-image sigma~{estimate_sigma(img01 * 2.0 - 1.0):.4f})")
    out01 = deblur(model, img01, device, tile=args.tile, overlap=args.overlap,
                   sigma=args.sigma)

    # --- restoration-strength dial: out = input + a*(restored - input) ---
    #   a<1 = gentler (blend toward input); a=1 = model as-is;
    #   a>1 = EXTRAPOLATE (amplify the model's correction, unsharp-mask style).
    a = float(np.clip(args.strength, 0.0, 12.0))
    if a != 1.0:
        mode = "blend" if a <= 1.0 else "extrapolate (aggressive)"
        print(f"Restoration strength: alpha={a} ({mode})")
        out01 = np.clip(img01 + a * (out01 - img01), 0.0, 1.0)

    # --- invert normalization back to physical range, save FITS ---
    out_phys = out01 * (hi - lo) + lo
    fits.PrimaryHDU(out_phys.astype(np.float32), header=header).writeto(out_path, overwrite=True)
    print(f"Saved deblurred FITS -> {out_path}")
    print(f"Output range[min={out_phys.min():.1f},max={out_phys.max():.1f}]")
    return out_path


if __name__ == "__main__":
    main()
