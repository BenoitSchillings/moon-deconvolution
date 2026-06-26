#!/usr/bin/env python3
"""
Generate additional (sharp, blur, psf) FITS training triplets with a WIDE
diversity of noise levels.

Reuses g1.py's physically-scaled Zernike PSF blur, but replaces the fixed
NOISE_LEVEL with a per-image noise fraction drawn LOG-UNIFORMLY across a broad
range, so the training set spans from nearly clean to heavily noisy images
(and everything in between, evenly across orders of magnitude).

Differences vs g1.py:
  * Noise level is log-uniform in [NOISE_MIN, NOISE_MAX] per image.
  * Output filenames get an 'n<idx>_' prefix so they never collide with the
    existing 'x'-prefixed triplets (and so the same source crop can be reused
    with a different random degradation).
  * sources are randomly cropped to CROP_SIZE (512) before degrading. FITS has
    no float16 type, so we keep exact float32 but the smaller crop keeps disk
    use low (~2 MB/pair). 512 is ample for the 256-px random training crops, and
    the random crop adds extra spatial diversity. The training loader random-
    crops 256 from whatever size it is given, so mixing 512 and 1024 is fine.

Usage:
    python g1_diverse.py <sharp_fits_dir> <output_dir> <num_pairs>
e.g. python g1_diverse.py fits data 25000
"""

import os
import sys
import random
import argparse

import numpy as np
import cv2
from astropy.io import fits
from scipy.signal import fftconvolve
from tqdm import tqdm

import g1  # reuse PSF helpers + physical/optical constants

random.seed()
np.random.seed()

# --- Realistic sensor-noise model: Poisson (shot) + Gaussian (read) ---
# Instead of pure Gaussian, we model the actual capture physics so the network
# learns the signal-DEPENDENT structure of real noise (and stops treating grain
# as recoverable detail):
#
#   electrons = signal * GAIN           # GAIN = electrons per intensity unit
#   measured  = Poisson(electrons)/GAIN # shot noise (variance grows with signal)
#             + Normal(0, READ)         # read noise (signal-independent floor)
#
# GAIN is drawn log-uniformly: a HIGH gain == many photons == a deep stack /
# long exposure == low *relative* shot noise (clean); a LOW gain == few photons
# == heavy shot noise. READ is the per-pixel read-noise floor in intensity units.
# Both span a wide range per image for diversity across the clean..noisy spectrum.
GAIN_MIN, GAIN_MAX = 0.8, 800.0     # electrons per intensity unit
READ_MIN, READ_MAX = 0.1, 3.0       # read-noise sigma (intensity units, 0..255)

# Random crop size taken from each source before degrading (keeps files small,
# adds spatial diversity). Must be >= the training patch size (256).
CROP_SIZE = 512


def _odd(n):
    n = int(np.ceil(n))
    return n + 1 if n % 2 == 0 else n


def gaussian_psf(sigma):
    """Normalized 2D Gaussian seeing kernel (sigma in pixels)."""
    size = _odd(2 * np.ceil(3.5 * sigma) + 1)
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def moffat_psf(fwhm, beta):
    """Normalized 2D Moffat seeing kernel (heavier wings than Gaussian)."""
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    size = _odd(2 * np.ceil(5.0 * alpha) + 1)
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = (1.0 + (xx ** 2 + yy ** 2) / alpha ** 2) ** (-beta)
    return k / k.sum()


def zernike_psf():
    """Physical optical PSF (diffraction + random aberrations + obstruction)."""
    wavelength = random.uniform(g1.WAVELENGTH_MIN, g1.WAVELENGTH_MAX)
    obstruction = random.uniform(g1.OBSTRUCTION_MIN, g1.OBSTRUCTION_MAX)
    diffraction_limit_rad = 1.22 * wavelength / g1.APERTURE_DIAMETER
    diffraction_limit_px = diffraction_limit_rad / g1.PLATE_SCALE_RAD
    psf_size = max(int(np.ceil(diffraction_limit_px * 20 / 2.) * 2 + 1), 15)
    indices = [2, 4, 5, 6, 7, 8, 9, 10]
    strength = random.uniform(g1.MIN_ABERRATION_STRENGTH, g1.ABERRATION_INTENSITY_MAX)
    coeffs = {idx: random.uniform(-1, 1) * strength for idx in indices}
    return g1.create_zernikepy_psf(psf_size, coeffs, obstruction), strength


def _seeing_psf():
    """A random atmospheric-seeing kernel: Gaussian or Moffat."""
    if random.random() < 0.5:
        return gaussian_psf(sigma=random.uniform(0.8, 5.0))
    fwhm = random.uniform(2.0, 12.0)
    return moffat_psf(fwhm, beta=random.uniform(2.5, 4.5))


def build_psf():
    """Random PSF from a diverse family. Returns (psf, kind, aberration)."""
    roll = random.random()
    if roll < 0.35:                              # optics only
        psf, strength = zernike_psf()
        return psf, "zernike", strength
    if roll < 0.55:                              # Gaussian seeing
        return gaussian_psf(random.uniform(0.8, 5.0)), "gauss", 0.0
    if roll < 0.75:                              # Moffat seeing
        return moffat_psf(random.uniform(2.0, 12.0), random.uniform(2.5, 4.5)), "moffat", 0.0
    # optics convolved with atmosphere -- most realistic for ground captures
    zern, strength = zernike_psf()
    psf = fftconvolve(zern, _seeing_psf(), mode="full")
    psf = np.clip(psf, 0, None)
    psf = psf / psf.sum()
    return psf, "zern+seeing", strength


def apply_blur_diverse(sharp_image):
    """One random PSF blur (diverse family) + log-uniform Gaussian noise."""
    img = sharp_image.astype(np.float32)

    psf, kind, strength = build_psf()
    blurred = cv2.filter2D(img, -1, psf.astype(np.float32))

    # --- Realistic Poisson (shot) + Gaussian (read) sensor noise ---
    gain = float(np.exp(np.random.uniform(np.log(GAIN_MIN), np.log(GAIN_MAX))))
    read = float(np.exp(np.random.uniform(np.log(READ_MIN), np.log(READ_MAX))))
    lam = np.clip(blurred, 0.0, None) * gain                       # expected electrons
    shot = np.random.poisson(lam).astype(np.float32) / gain        # signal-dependent shot noise
    noisy = shot + np.random.normal(0, read, blurred.shape).astype(np.float32)

    # effective noise fraction at the median signal (for logging / binning only)
    pos = blurred[blurred > 0]
    med = float(np.median(pos)) if pos.size else 0.0
    dyn = float(np.max(blurred) - np.min(blurred)) or 1.0
    eff_std = float(np.sqrt(med / gain + read ** 2))               # shot+read at median
    noise_frac = eff_std / dyn

    return noisy.astype(np.float32), psf.astype(np.float32), (noise_frac, gain, read), strength, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("output_dir")
    ap.add_argument("num_pairs", type=int)
    args = ap.parse_args()

    sharp_dir = os.path.join(args.output_dir, "sharp")
    blur_dir = os.path.join(args.output_dir, "blur")
    psf_dir = os.path.join(args.output_dir, "psf")
    for d in (sharp_dir, blur_dir, psf_dir):
        os.makedirs(d, exist_ok=True)

    sources = [f for f in os.listdir(args.input_dir)
               if f.lower().endswith((".fits", ".fit"))]
    if not sources:
        print(f"No FITS in {args.input_dir}")
        sys.exit(1)
    random.shuffle(sources)
    print(f"{len(sources)} source crops; generating {args.num_pairs} pairs "
          f"(crop {CROP_SIZE}px, Poisson+read noise "
          f"gain[{GAIN_MIN}..{GAIN_MAX}] read[{READ_MIN}..{READ_MAX}], float32)")

    nbins = [0, 0, 0]               # low / mid / high noise tally
    kinds = {}                      # PSF-type tally
    for i in tqdm(range(args.num_pairs), desc="diverse pairs"):
        src = sources[i % len(sources)]
        try:
            data = fits.getdata(os.path.join(args.input_dir, src))
            if data is None:
                continue
            data = np.asarray(data, dtype=np.float32)
            h, w = data.shape
            if h < CROP_SIZE or w < CROP_SIZE:
                continue
            top = random.randint(0, h - CROP_SIZE)
            left = random.randint(0, w - CROP_SIZE)
            sharp = np.ascontiguousarray(data[top:top + CROP_SIZE, left:left + CROP_SIZE])

            blurred, psf, noise_info, strength, kind = apply_blur_diverse(sharp)
            noise_frac, gain, read = noise_info

            base = os.path.splitext(src)[0]
            name = f"n{i:05d}_{base}.fits"

            hdr = fits.Header()
            hdr["NOISEFR"] = (noise_frac, "Eff. shot+read noise frac at median signal")
            hdr["GAIN"] = (gain, "Electrons per intensity unit (Poisson shot)")
            hdr["READ"] = (read, "Read-noise sigma (intensity units)")
            hdr["PSFKIND"] = (kind, "PSF family: zernike/gauss/moffat/zern+seeing")
            hdr["ABERR"] = (strength, "Zernike aberration strength (waves)")

            fits.PrimaryHDU(sharp).writeto(
                os.path.join(sharp_dir, name), overwrite=True)
            fits.PrimaryHDU(blurred, header=hdr).writeto(
                os.path.join(blur_dir, name), overwrite=True)
            fits.PrimaryHDU(psf).writeto(
                os.path.join(psf_dir, name), overwrite=True)

            nbins[0 if noise_frac < 0.003 else (1 if noise_frac < 0.01 else 2)] += 1
            kinds[kind] = kinds.get(kind, 0) + 1
        except Exception as e:
            print(f"skip {src}: {e}")

    print(f"Done. noise -> low(<0.3%): {nbins[0]}  mid(0.3-1%): {nbins[1]}  "
          f"high(>1%): {nbins[2]}")
    print(f"PSF kinds -> {kinds}")


if __name__ == "__main__":
    main()
