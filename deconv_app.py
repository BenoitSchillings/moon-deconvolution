#!/usr/bin/env python3
"""
Lunar deconvolution GUI.

  * Load a FITS or TIFF image (mono; colour -> luminance).
  * Brightness/contrast via the pyqtgraph histogram (drag the black/white
    points); mouse-wheel zoom and drag to pan. Display-only -- never alters
    the data that gets deconvolved or saved.
  * Crop N pixels off all sides before deconvolving (default 0 = full frame).
  * Run the Restormer deconvolution with an adjustable BOOST factor
    (boost>1 extrapolates: out = in + boost*(restored - in)).
  * Toggle Original / Result, and save the Result as a FITS file.

Run:  python deconv_app.py
"""
import os
import sys
import numpy as np

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# force matplotlib to a non-GUI backend BEFORE importing train_restormer (which
# imports pyplot) so it doesn't grab Qt and clash with our QApplication.
import matplotlib
matplotlib.use("Agg")

import torch
from astropy.io import fits

# import the Qt binding FIRST and pin pyqtgraph to it (avoids it auto-selecting
# a different binding -> "QWidget before QApplication" crash).
from PyQt5 import QtWidgets, QtCore, QtGui
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt5")
import pyqtgraph as pg

from train_restormer import Restormer, estimate_sigma          # noqa: F401 (used by deblur)
from infer_restormer import deblur

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "restormer_output", "best_model_noisecond.pt")
TILE, OVERLAP = 256, 48


# --------------------------------------------------------------------------- #
# Deconvolution worker (runs off the GUI thread)
# --------------------------------------------------------------------------- #
class DeconvWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(object)        # result float array (physical units)
    failed = QtCore.pyqtSignal(str)
    status = QtCore.pyqtSignal(str)

    def __init__(self, raw, border, boost, model, device):
        super().__init__()
        self.raw, self.border, self.boost = raw, border, boost
        self.model, self.device = model, device

    def run(self):
        try:
            img = self.raw
            b = int(self.border)
            if b > 0:
                if 2 * b >= min(img.shape):
                    raise ValueError("border crop too large for image")
                img = img[b:-b, b:-b]
            img = img.astype(np.float32)

            lo = float(np.percentile(img, 0.1))
            hi = float(np.percentile(img, 99.9))
            if hi <= lo:
                lo, hi = float(img.min()), float(img.max() or 1.0)
            in01 = np.clip((img - lo) / (hi - lo), 0.0, 1.0)

            self.status.emit("Running deconvolution…")
            out01 = deblur(self.model, in01, self.device, tile=TILE, overlap=OVERLAP)

            a = float(self.boost)
            if a != 1.0:
                out01 = np.clip(in01 + a * (out01 - in01), 0.0, 1.0)

            out = (out01 * (hi - lo) + lo).astype(np.float32)
            self.done.emit(out)
        except Exception as e:            # noqa: BLE001
            self.failed.emit(str(e))


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class App(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lunar Deconvolution")
        self.resize(1500, 950)

        self.raw = None          # loaded image (float32, full frame)
        self.result = None       # last deconvolution output
        self.header = None       # FITS header if loaded from FITS
        self.src_path = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.worker = None

        pg.setConfigOptions(imageAxisOrder="row-major")
        cw = QtWidgets.QWidget(); self.setCentralWidget(cw)
        lay = QtWidgets.QVBoxLayout(cw)
        lay.addLayout(self._build_controls())

        self.view = pg.ImageView()
        self.view.view.invertY(True)
        lay.addWidget(self.view, 1)
        self._result_border = 0

        sc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self)
        sc.activated.connect(self.flip)          # spacebar = flick before/after

        self.status = self.statusBar()
        self.status.showMessage(f"Device: {self.device}.  Open an image to begin. "
                                "(Space toggles Original/Result)")

    # ---- UI ---------------------------------------------------------------
    def _build_controls(self):
        bar = QtWidgets.QHBoxLayout()
        self.open_btn = QtWidgets.QPushButton("Open…"); self.open_btn.clicked.connect(self.open_image)
        bar.addWidget(self.open_btn)

        bar.addWidget(QtWidgets.QLabel("  Crop border (px):"))
        self.crop_spin = QtWidgets.QSpinBox(); self.crop_spin.setRange(0, 2000); self.crop_spin.setValue(0)
        bar.addWidget(self.crop_spin)

        bar.addWidget(QtWidgets.QLabel("  Boost:"))
        self.boost_spin = QtWidgets.QDoubleSpinBox()
        self.boost_spin.setRange(0.0, 12.0); self.boost_spin.setSingleStep(0.5)
        self.boost_spin.setValue(2.0); self.boost_spin.setDecimals(2)
        bar.addWidget(self.boost_spin)

        self.run_btn = QtWidgets.QPushButton("Run deconvolution")
        self.run_btn.clicked.connect(self.run_deconv); self.run_btn.setEnabled(False)
        bar.addWidget(self.run_btn)

        self.toggle = QtWidgets.QComboBox(); self.toggle.addItems(["Original", "Result"])
        self.toggle.currentIndexChanged.connect(self.on_toggle); self.toggle.setEnabled(False)
        bar.addWidget(self.toggle)

        self.save_btn = QtWidgets.QPushButton("Save result as FITS…")
        self.save_btn.clicked.connect(self.save_result); self.save_btn.setEnabled(False)
        bar.addWidget(self.save_btn)

        bar.addStretch(1)
        return bar

    # ---- IO ---------------------------------------------------------------
    def open_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open image", os.path.expanduser("~"),
            "Images (*.fits *.fit *.tif *.tiff);;All files (*)")
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            self.header = None
            if ext in (".fits", ".fit"):
                with fits.open(path) as h:
                    self.raw = np.asarray(h[0].data, dtype=np.float32)
                    self.header = h[0].header
            else:
                from PIL import Image
                arr = np.asarray(Image.open(path), dtype=np.float32)
                if arr.ndim == 3:                       # colour -> luminance
                    arr = arr[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
                self.raw = arr
            if self.raw.ndim != 2:
                raise ValueError(f"expected 2-D image, got shape {self.raw.shape}")
        except Exception as e:                          # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Load error", str(e)); return

        self.src_path = path
        self.result = None; self._result_border = 0
        self.toggle.blockSignals(True); self.toggle.setCurrentIndex(0); self.toggle.blockSignals(False)
        self.toggle.setEnabled(False)
        self.save_btn.setEnabled(False); self.run_btn.setEnabled(True)
        self.crop_spin.setMaximum(min(self.raw.shape) // 2 - 1)
        self._display("raw", autorange=True)
        self.status.showMessage(f"Loaded {os.path.basename(path)}  {self.raw.shape}  "
                                f"[{self.raw.min():.0f}, {self.raw.max():.0f}]")

    def on_toggle(self, *_):
        self._display("result" if self.toggle.currentIndex() == 1 else "raw")

    def flip(self):
        """Spacebar: flick Original <-> Result (no scale/zoom change)."""
        if self.toggle.isEnabled():
            self.toggle.setCurrentIndex(0 if self.toggle.currentIndex() == 1 else 1)

    def _display(self, which, autorange=False):
        """Swap ONLY the displayed pixels -> histogram levels and view box stay
        identical when switching. The result is offset by the crop border so the
        same feature stays at the same screen position."""
        img = self.result if (which == "result" and self.result is not None) else self.raw
        if img is None:
            return
        b = self._result_border if (img is self.result) else 0
        it = self.view.getImageItem()
        it.setImage(img, autoLevels=False)
        it.setRect(QtCore.QRectF(float(b), float(b),
                                 float(img.shape[1]), float(img.shape[0])))
        if autorange:
            lo, hi = float(np.percentile(img, 1)), float(np.percentile(img, 99))
            self.view.setLevels(lo, hi)
            self.view.autoRange()

    # ---- deconvolution ----------------------------------------------------
    def _ensure_model(self):
        if self.model is not None:
            return True
        if not os.path.exists(DEFAULT_WEIGHTS):
            QtWidgets.QMessageBox.critical(self, "Model", f"weights not found:\n{DEFAULT_WEIGHTS}")
            return False
        self.status.showMessage("Loading model…"); QtWidgets.QApplication.processEvents()
        m = Restormer().to(self.device).eval()
        st = torch.load(DEFAULT_WEIGHTS, map_location=self.device)
        m.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
        self.model = m
        return True

    def run_deconv(self):
        if self.raw is None or not self._ensure_model():
            return
        self.run_btn.setEnabled(False); self.open_btn.setEnabled(False)
        self.status.showMessage("Running deconvolution…")
        self.worker = DeconvWorker(self.raw, self.crop_spin.value(),
                                   self.boost_spin.value(), self.model, self.device)
        self.worker.done.connect(self._deconv_done)
        self.worker.failed.connect(self._deconv_failed)
        self.worker.status.connect(self.status.showMessage)
        self.worker.start()

    def _deconv_done(self, out):
        self.result = out
        self._result_border = int(self.crop_spin.value())
        self.save_btn.setEnabled(True)
        self.run_btn.setEnabled(True); self.open_btn.setEnabled(True)
        self.toggle.setEnabled(True)
        # show the result at the SAME scale & zoom as the original (no autorange)
        # so Original<->Result is a clean before/after comparison.
        self.toggle.blockSignals(True); self.toggle.setCurrentIndex(1); self.toggle.blockSignals(False)
        self._display("result")
        self.status.showMessage(f"Done. boost={self.boost_spin.value():.2f} "
                                f"crop={self.crop_spin.value()}px  result {out.shape}  "
                                "— press Space to compare")

    def _deconv_failed(self, msg):
        self.run_btn.setEnabled(True); self.open_btn.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Deconvolution failed", msg)
        self.status.showMessage("Failed.")

    # ---- save -------------------------------------------------------------
    def save_result(self):
        if self.result is None:
            return
        base = os.path.splitext(os.path.basename(self.src_path or "result"))[0]
        default = os.path.join(os.path.dirname(self.src_path or os.path.expanduser("~")),
                               base + "_deconv.fits")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save FITS", default, "FITS (*.fits)")
        if not path:
            return
        try:
            hdu = fits.PrimaryHDU(self.result.astype(np.float32),
                                  header=self.header if self.header is not None else None)
            hdu.header["DECONV"] = (True, "Restormer deconvolved")
            hdu.header["BOOST"] = (float(self.boost_spin.value()), "boost/strength factor")
            hdu.header["CROPB"] = (int(self.crop_spin.value()), "border crop px")
            hdu.writeto(path, overwrite=True)
            self.status.showMessage(f"Saved {path}")
        except Exception as e:                          # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Save error", str(e))


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = App(); w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
