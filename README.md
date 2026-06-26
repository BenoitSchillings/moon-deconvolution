# moon-deconvolution

Deep-learning **deconvolution / deblurring of lunar images**, built around a
[Restormer](https://arxiv.org/abs/2111.09881) transformer trained on physically
simulated telescope blur. Takes a soft (seeing-limited) stack and recovers crisp
crater detail — with an adjustable **boost** factor and a GUI for interactive use.

![full before/after](docs/samples/full_before_after.png)

---

## Sample results

Auto-selected high-detail crops, original (left) vs. deconvolved (right):

![sample 1](docs/samples/sample1_before_after.png)
![sample 2](docs/samples/sample2_before_after.png)
![sample 3](docs/samples/sample3_before_after.png)

---

## What it does

A Restormer network is trained to invert the blur of ground-based lunar imaging.
The training data is **synthetic but physically grounded**: sharp lunar crops are
degraded with

* **diffraction + Zernike aberration PSFs** (telescope optics), plus
* **Gaussian / Moffat seeing PSFs** and **optics ⊗ seeing** combinations
  (atmosphere), and
* **realistic sensor noise** — signal-dependent Poisson (shot) noise + Gaussian
  read noise, spanning clean→noisy.

The trained model is **blind** (it does not need the PSF at inference). Its
effective blur scale was validated against a real stack by measuring the PSF
directly from the image's own edges (edge-spread-function method) — a clean,
**non-negative, ≈Gaussian PSF with FWHM ≈ 7 px** (σ ≈ 3.4 px), confirming the
simulator was calibrated to the real blur.

A classical **Richardson–Lucy** path (using that measured PSF) is also included
for a uniform, physically-grounded alternative.

---

## Install

```bash
pip install -r requirements.txt
```

Needs a CUDA GPU for fast inference (falls back to CPU). The trained model is
`restormer_output/best_model_noisecond.pt` (≈100 MB, included).

---

## Usage

### GUI app

```bash
python deconv_app.py
```

* **Open** a FITS or TIFF (mono; colour → luminance).
* Brightness/contrast via the histogram (drag black/white points); mouse-wheel
  zoom, drag to pan — all **display-only**, never altering the data.
* **Crop border (px)** — trim N px off all sides before processing.
* **Boost** — restoration strength (1 = model as-is; >1 extrapolates
  `out = in + boost·(restored − in)` for stronger sharpening).
* **Run deconvolution**, then **Space** to flick Original ↔ Result at a fixed
  scale & zoom for a true A/B.
* **Save result as FITS** (float32, preserves the input scale).

### Command-line inference

```bash
python infer_restormer.py input.fits output.fits --strength 2.0
```

Key options: `--strength` (boost), `--tile` (default 256 — **must match the
training patch size**; larger tiles under-drive the frame edges), `--overlap`,
`--sigma` (override the auto noise-conditioning).

### Measure the PSF from an image's edges

```bash
python estimate_psf_edge.py input.fits      # -> /tmp/psf2d.fits + plots
```

### Classical Richardson–Lucy (uniform operator, no learned adaptivity)

```bash
python rl_deconv.py input.fits /tmp/psf2d.fits output.fits 25   # 25 iterations
```

---

## Training (optional, to reproduce / extend)

```bash
# 1. make sharp source crops from PNGs
python gen_fits.py
# 2. generate (sharp, blur, psf) training triplets with diverse PSFs + realistic noise
python g1_diverse.py fits data 25000
# 3. train / fine-tune the Restormer
python train_restormer.py
```

`train_progressive.py` is an experimental long-schedule / progressive-patch
variant (kept for reference; it did **not** beat the standard fine-tune on this
task).

---

## Repository layout

| Path | Purpose |
|---|---|
| `deconv_app.py` | PyQt5/pyqtgraph GUI: load, view, deconvolve, save |
| `infer_restormer.py` | Tiled inference + boost/strength dial |
| `train_restormer.py` | Restormer model definition + training loop |
| `g1.py`, `g1_diverse.py` | Synthetic degradation (Zernike/seeing PSFs, Poisson+read noise) |
| `gen_fits.py` | Build sharp source crops from PNGs |
| `estimate_psf_edge.py` | Measure the effective PSF from image edges (ESF→LSF→2-D) |
| `rl_deconv.py` | Classical Richardson–Lucy deconvolution |
| `restormer_output/best_model_noisecond.pt` | Trained model weights |
| `docs/samples/` | Before/after example images |

---

## Notes & tips

* **Tile size = 256** at inference (the training patch size). Restormer uses
  global attention, so larger tiles skew its normalization and visibly
  under-process the periphery.
* **Boost**: ~1.5–3 is a good range; push higher for very soft inputs, back off
  if you see ringing/halos or amplified noise.
* The model is a *learned, content-adaptive* sharpener — it enhances detail and
  largely leaves smooth regions alone. For a perfectly uniform operator, use the
  Richardson–Lucy path with the measured PSF.

## License

MIT — see [LICENSE](LICENSE).
