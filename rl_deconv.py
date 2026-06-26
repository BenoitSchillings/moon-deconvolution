#!/usr/bin/env python3
"""
Richardson-Lucy deconvolution of a FITS image with a given PSF.
Uses cv2.filter2D (fast for a small kernel on a large image).

Usage: python rl_deconv.py <in.fit> <psf.fits> <out.fit> [iterations]
"""
import sys
import numpy as np
import cv2
from astropy.io import fits


def richardson_lucy(img, psf, n_iter=25, eps=1e-6):
    psf = psf.astype(np.float32)
    psf /= psf.sum()
    psf_m = psf[::-1, ::-1].copy()
    img = np.clip(img.astype(np.float32), 0, None)
    est = img.copy()
    bt = cv2.BORDER_REFLECT
    for i in range(n_iter):
        conv = cv2.filter2D(est, -1, psf, borderType=bt)
        rel = img / (conv + eps)
        est = est * cv2.filter2D(rel, -1, psf_m, borderType=bt)
        print(f"\r  RL iter {i+1}/{n_iter}", end="", flush=True)
    print()
    return est


def main():
    inp, psfp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    with fits.open(inp) as h:
        img = h[0].data.astype(np.float32); hdr = h[0].header
    psf = fits.getdata(psfp).astype(np.float32)
    print(f"image {img.shape} range[{img.min():.0f},{img.max():.0f}] | "
          f"psf {psf.shape} sum={psf.sum():.3f} | RL {n} iters")
    out = richardson_lucy(img, psf, n)
    fits.PrimaryHDU(out.astype(np.float32), header=hdr).writeto(outp, overwrite=True)
    print(f"saved -> {outp}  range[{out.min():.0f},{out.max():.0f}]")


if __name__ == "__main__":
    main()
