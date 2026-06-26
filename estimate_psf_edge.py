#!/usr/bin/env python3
"""
Estimate the effective PSF of a (stacked/sharpened) lunar image from its sharp
internal step edges (crater rims / cast-shadow boundaries), since the lunar limb
is not in-frame.

Method (oversampled slanted-edge / ESF):
  1. Find strong-gradient pixels (candidate step edges).
  2. For each, sample the intensity profile along the local gradient normal.
  3. Orient dark->bright, find the sub-pixel edge center, normalize to [0,1].
  4. Accumulate all profiles vs (distance - center) into fine bins -> a super-
     sampled Edge-Spread Function (ESF).
  5. Differentiate -> Line-Spread Function (LSF) = the PSF projected onto the
     edge-normal axis. Report FWHM; fit Gaussian and Moffat.

Caveat: internal edges are an UPPER bound on PSF width (the measured LSF is the
PSF convolved with the true edge profile). Cast-shadow boundaries are nearly
ideal steps, so this is a good proxy.  A negative overshoot in the ESF/LSF wings
indicates the stack was already sharpened (deconvolving it again over-sharpens).
"""

import sys
import numpy as np
from astropy.io import fits
from scipy.ndimage import sobel, gaussian_filter, map_coordinates
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(path, out_png="/tmp/psf_estimate.png", n_edges=6000, half=12.0, dt=0.25):
    img = fits.getdata(path).astype(np.float32)
    H, W = img.shape

    # light denoise just for gradient/direction estimation (sample the RAW img)
    s = gaussian_filter(img, 1.0)
    gy = sobel(s, axis=0); gx = sobel(s, axis=1)
    gmag = np.hypot(gx, gy)

    thr = np.percentile(gmag, 98.5)
    ys, xs = np.where(gmag > thr)
    m = (ys > 20) & (ys < H - 20) & (xs > 20) & (xs < W - 20)
    ys, xs = ys[m], xs[m]
    if len(ys) > n_edges:
        idx = np.random.choice(len(ys), n_edges, replace=False)
        ys, xs = ys[idx], xs[idx]
    print(f"image {img.shape} | gradient thr(p98.5)={thr:.1f} | edges used: {len(ys)}")

    # unit normals (point in +gradient/bright direction), in (row,col)
    ny = gy[ys, xs] / gmag[ys, xs]
    nx = gx[ys, xs] / gmag[ys, xs]

    ts = np.arange(-half, half + 1e-6, dt)                 # sample offsets
    # coords: (N, M)
    rr = ys[:, None] + ts[None, :] * ny[:, None]
    cc = xs[:, None] + ts[None, :] * nx[:, None]
    prof = map_coordinates(img, [rr.ravel(), cc.ravel()], order=1,
                           mode="nearest").reshape(len(ys), len(ts))

    # orient dark(left)->bright(right)
    flip = prof[:, -1] < prof[:, 0]
    prof[flip] = prof[flip, ::-1]

    # robust plateau levels; normalize; sub-pixel center = peak of |d/dt|
    lo = np.median(prof[:, ts < -6], axis=1)
    hi = np.median(prof[:, ts > 6], axis=1)
    # plateau flatness (reject ridges/crests that aren't true steps)
    lo_std = np.std(prof[:, ts < -6], axis=1)
    hi_std = np.std(prof[:, ts > 6], axis=1)
    contrast = hi - lo
    good = contrast > 0.15 * np.median(contrast + 1e-6)
    prof, lo, hi = prof[good], lo[good], hi[good]
    lo_std, hi_std, contrast = lo_std[good], hi_std[good], contrast[good]
    vn = (prof - lo[:, None]) / contrast[:, None]

    # KEEP ONLY CLEAN STEP EDGES:
    #  - both plateaus flat (std small vs contrast)  -> rejects ridges/texture
    #  - no overshoot beyond the bright plateau       -> rejects rim crests
    flat = (lo_std < 0.12 * contrast) & (hi_std < 0.12 * contrast)
    no_overshoot = vn.max(axis=1) < 1.08
    keep = flat & no_overshoot
    print(f"step-edge QC: kept {keep.sum()} / {len(vn)} "
          f"(flat both sides, no overshoot)")
    vn = vn[keep]

    d = np.gradient(vn, dt, axis=1)
    k = np.argmax(d, axis=1)
    k = np.clip(k, 1, len(ts) - 2)
    # parabolic sub-pixel refine of the gradient peak
    a = d[np.arange(len(d)), k - 1]; b = d[np.arange(len(d)), k]; c = d[np.arange(len(d)), k + 1]
    denom = (a - 2 * b + c)
    shift = np.where(denom != 0, 0.5 * (a - c) / denom, 0.0)
    tcen = ts[k] + shift * dt
    print(f"valid profiles after QC: {len(vn)}")

    # accumulate ESF vs (t - center) into fine bins
    bins = np.arange(-half, half + 1e-6, dt)
    centred = ts[None, :] - tcen[:, None]
    bi = np.clip(np.round((centred + half) / dt).astype(int), 0, len(bins) - 1)
    esf = np.zeros(len(bins)); cnt = np.zeros(len(bins))
    np.add.at(esf, bi.ravel(), vn.ravel())
    np.add.at(cnt, bi.ravel(), 1.0)
    esf = np.where(cnt > 0, esf / np.maximum(cnt, 1), np.nan)

    valid = cnt > (0.05 * cnt.max())
    xb = bins[valid]; esf = esf[valid]
    lsf = np.gradient(esf, dt)
    lsf = lsf / lsf.max()

    # FWHM of LSF
    above = lsf >= 0.5
    xs_h = xb[above]
    fwhm = xs_h.max() - xs_h.min() if above.any() else float("nan")

    def gauss(x, a, x0, sig): return a * np.exp(-(x - x0) ** 2 / (2 * sig ** 2))
    def moffat(x, a, x0, al, be): return a * (1 + ((x - x0) / al) ** 2) ** (-be)
    pg = pm = None
    try:
        pg, _ = curve_fit(gauss, xb, lsf, p0=[1, 0, fwhm / 2.355 if fwhm == fwhm else 1.5])
    except Exception as e:
        print("gauss fit failed:", e)
    try:
        pm, _ = curve_fit(moffat, xb, lsf, p0=[1, 0, max(fwhm, 1) / 2, 3.0], maxfev=8000)
    except Exception as e:
        print("moffat fit failed:", e)

    overshoot = float(np.nanmin(esf))                      # <0 => sharpening ring
    print(f"\n=== EFFECTIVE PSF (edge-based) ===")
    print(f"LSF FWHM        : {fwhm:.2f} px")
    if pg is not None:
        print(f"Gaussian sigma  : {abs(pg[2]):.2f} px  (FWHM {2.355*abs(pg[2]):.2f} px)")
    if pm is not None:
        print(f"Moffat alpha    : {abs(pm[2]):.2f} px, beta {pm[3]:.2f}")
    print(f"ESF min (overshoot/undershoot): {overshoot:.3f}  "
          f"({'sharpening ring present' if overshoot < -0.02 else 'monotonic edge'})")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(xb, esf, 'k.-', ms=3); ax[0].axhline(0, color='gray', lw=.5)
    ax[0].axhline(1, color='gray', lw=.5); ax[0].set_title("Edge-Spread Function")
    ax[0].set_xlabel("distance along edge normal (px)")
    ax[1].plot(xb, lsf, 'k.-', ms=3, label="measured LSF")
    if pg is not None: ax[1].plot(xb, gauss(xb, *pg), 'b-', label=f"Gauss σ={abs(pg[2]):.2f}")
    if pm is not None: ax[1].plot(xb, moffat(xb, *pm), 'r-', label=f"Moffat β={pm[3]:.2f}")
    ax[1].axhline(0, color='gray', lw=.5)
    ax[1].set_title(f"Line-Spread Function (PSF proj.)  FWHM={fwhm:.2f}px")
    ax[1].set_xlabel("distance (px)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=130); plt.close()
    print(f"\nsaved plot -> {out_png}")

    # ---- reconstruct the 2-D PSF from the LSF (filtered back-projection) ----
    # symmetrize the LSF about its centre, then FBP assuming radial symmetry.
    g = np.interp(xb, xb, lsf)
    gsym = 0.5 * (g + np.interp(-xb, xb, lsf, left=0, right=0))
    gsym = np.clip(gsym, 0, None)
    G = np.fft.fft(gsym)
    f = np.fft.fftfreq(len(gsym), d=dt)
    gfilt = np.fft.ifft(G * np.abs(f)).real          # ramp-filtered projection

    R = 12
    gx2, gy2 = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1))
    psf2d = np.zeros_like(gx2, dtype=float)
    for th in np.linspace(0, np.pi, 180, endpoint=False):
        proj = gx2 * np.cos(th) + gy2 * np.sin(th)
        psf2d += np.interp(proj, xb, gfilt, left=0, right=0)
    psf2d = np.clip(psf2d, 0, None)
    psf2d /= psf2d.sum()
    np.save("/tmp/psf2d.npy", psf2d)
    fits.PrimaryHDU(psf2d.astype(np.float32)).writeto("/tmp/psf2d.fits", overwrite=True)

    # gaussian reference (same sigma as the LSF fit)
    sig = abs(pg[2]) if pg is not None else fwhm / 2.355
    gref = np.exp(-(gx2 ** 2 + gy2 ** 2) / (2 * sig ** 2)); gref /= gref.sum()
    rr2 = np.hypot(gx2, gy2)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    im0 = ax[0].imshow(psf2d, cmap="inferno", extent=[-R, R, -R, R])
    ax[0].set_title(f"measured 2-D PSF (FWHM≈{fwhm:.1f}px)"); plt.colorbar(im0, ax=ax[0], shrink=.8)
    im1 = ax[1].imshow(np.log10(psf2d / psf2d.max() + 1e-4), cmap="inferno",
                       extent=[-R, R, -R, R], vmin=-4, vmax=0)
    ax[1].set_title("measured PSF (log10)"); plt.colorbar(im1, ax=ax[1], shrink=.8)
    # radial profile: measured vs gaussian
    order = np.argsort(rr2.ravel())
    ax[2].plot(rr2.ravel()[order], (psf2d / psf2d.max()).ravel()[order], 'k.', ms=2, label="measured")
    ax[2].plot(rr2.ravel()[order], (gref / gref.max()).ravel()[order], 'b-', lw=1.5,
               label=f"Gaussian σ={sig:.2f}px")
    ax[2].set_yscale("log"); ax[2].set_ylim(1e-3, 1.3); ax[2].set_xlabel("radius (px)")
    ax[2].set_title("radial profile"); ax[2].legend()
    plt.tight_layout(); plt.savefig("/tmp/psf_2d.png", dpi=130); plt.close()
    print("saved 2-D PSF -> /tmp/psf_2d.png  (+ /tmp/psf2d.fits, /tmp/psf2d.npy)")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/benoit/Desktop/AS_P7/moon1781923939288843744_lapl5_ap2844.fit"
    main(p)
