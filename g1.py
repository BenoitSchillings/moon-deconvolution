import os
import cv2
import numpy as np
from astropy.io import fits
import argparse
from tqdm import tqdm
import random
from zernikepy import zernike_polynomials
import matplotlib.pyplot as plt

random.seed()


# --- Physical Telescope & Camera Configuration ---
# Wavelength range in meters (400-700nm visible spectrum)
WAVELENGTH_MIN = 400e-9
WAVELENGTH_MAX = 700e-9
# Telescope aperture diameter in meters (20 inches)
APERTURE_DIAMETER = 0.508
# Telescope focal ratio
FOCAL_RATIO = 12.0
# Camera pixel size in meters (3 microns)
PIXEL_SIZE = 1.8e-6
# Focal length is derived from aperture and f-ratio
FOCAL_LENGTH = APERTURE_DIAMETER * FOCAL_RATIO

# --- Central Obstruction (secondary mirror) ---
OBSTRUCTION_MIN = 0.0   # Some images without obstruction
OBSTRUCTION_MAX = 0.40  # Up to 40% obstruction

# --- Simulation Configuration ---
# Max aberration strength in units of waves (e.g., 2.5 waves is significant aberration)
ABERRATION_INTENSITY_MAX = 1.78
# Min aberration strength in units of waves.
MIN_ABERRATION_STRENGTH = 0.0
# The standard deviation of the noise as a fraction of the image's dynamic range.
NOISE_LEVEL = 0.004

# --- Derived Values & Calculations ---
# Calculate the plate scale in radians per pixel
PLATE_SCALE_RAD = PIXEL_SIZE / FOCAL_LENGTH
# Calculate the diffraction limit (Rayleigh criterion) in radians - use max wavelength
DIFFRACTION_LIMIT_RAD = 1.22 * WAVELENGTH_MAX / APERTURE_DIAMETER
# Calculate the size of the diffraction limited spot in pixels
DIFFRACTION_LIMIT_PX = DIFFRACTION_LIMIT_RAD / PLATE_SCALE_RAD
# Set PSF kernel size to be ~15-20x the diffraction limit to capture faint outer rings
# and ensure it's an odd number.
PSF_KERNEL_SIZE = int(np.ceil(DIFFRACTION_LIMIT_PX * 20 / 2.) * 2 + 1)

def create_zernikepy_psf(size, coeffs, obstruction_ratio=0.0):
    """
    Creates a Point Spread Function (PSF) from a set of Zernike coefficients
    using the ZernikePy library, with optional central obstruction.
    """
    if size % 2 == 0:
        size += 1

    modes_to_get = sorted(list(coeffs.keys()))
    if not modes_to_get:
        psf = np.zeros((size, size))
        psf[size//2, size//2] = 1.0
        return psf

    base_polynomials = zernike_polynomials(mode=max(modes_to_get), size=size, select=modes_to_get)

    phase = np.zeros((size, size), dtype=np.float64)
    if len(modes_to_get) == 1:
        phase = coeffs[modes_to_get[0]] * base_polynomials
    else:
        for i, mode in enumerate(modes_to_get):
            phase += coeffs[mode] * base_polynomials[:, :, i]

    phase *= 2 * np.pi # Convert from waves to radians of phase

    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)
    radius = np.sqrt(xx**2 + yy**2)

    # Pupil mask with central obstruction
    pupil_mask = np.ones_like(phase)
    pupil_mask[radius > 1] = 0  # Outer edge
    pupil_mask[radius < obstruction_ratio] = 0  # Central obstruction

    pupil = pupil_mask * np.exp(1j * phase)
    psf = np.abs(np.fft.fftshift(np.fft.fft2(pupil)))**2

    psf_sum = psf.sum()
    if psf_sum > 0:
        psf /= psf_sum
    else:
        psf[size//2, size//2] = 1.0

    return psf

def apply_uniform_blur(sharp_image, show_psf=False):
    """
    Applies a single uniform PSF blur and noise to a monochrome image.
    """
    if sharp_image.ndim != 2:
        raise ValueError("Input image must be monochrome (2D array).")

    height, width = sharp_image.shape
    sharp_image_float = sharp_image.astype(np.float32)

    # Random wavelength between 400-700nm
    wavelength = random.uniform(WAVELENGTH_MIN, WAVELENGTH_MAX)

    # Random central obstruction (0 to 40%)
    obstruction = random.uniform(OBSTRUCTION_MIN, OBSTRUCTION_MAX)

    # Scale PSF kernel size based on wavelength
    diffraction_limit_rad = 1.22 * wavelength / APERTURE_DIAMETER
    diffraction_limit_px = diffraction_limit_rad / PLATE_SCALE_RAD
    psf_size = int(np.ceil(diffraction_limit_px * 20 / 2.) * 2 + 1)
    psf_size = max(psf_size, 15)

    aberration_indices = [2, 4, 5, 6, 7, 8, 9, 10]

    # Pick a random strength for this image
    strength = random.uniform(MIN_ABERRATION_STRENGTH, ABERRATION_INTENSITY_MAX)

    coeffs = {idx: random.uniform(-1, 1) * strength for idx in aberration_indices}

    print(f"  PSF: strength={strength:.2f} waves, λ={wavelength*1e9:.0f}nm, obstruction={obstruction:.0%}")

    psf_kernel = create_zernikepy_psf(psf_size, coeffs, obstruction)

    if show_psf:
        print(f"      Displaying PSF. Close the plot window to continue...")
        plt.figure(figsize=(8, 6))
        plt.imshow(np.log1p(psf_kernel), cmap='hot')
        plt.title(f"PSF (Strength: {strength:.2f} waves, λ={wavelength*1e9:.0f}nm, obs={obstruction:.0%})")
        plt.colorbar(label="Log(1+Intensity)")
        plt.show()

    final_image = cv2.filter2D(sharp_image_float, -1, psf_kernel)

    # --- Add Gaussian Noise ---
    print(f"  Adding Gaussian noise (level: {NOISE_LEVEL * 100:.1f}%)...")
    dynamic_range = np.max(final_image) - np.min(final_image)
    noise_std = dynamic_range * NOISE_LEVEL * np.random.uniform(0.2, 1)
    noise = np.random.normal(0, noise_std, final_image.shape)
    final_image_with_noise = final_image + noise

    return final_image_with_noise.astype(sharp_image.dtype), psf_kernel


def create_training_data(input_dir, output_dir, show_psf_flag):
    """
    Processes a directory of sharp FITS images to create a training dataset of
    (sharp, blurred) FITS file pairs.
    """
    print("--- Telescope & Simulation Parameters ---")
    print(f"  Wavelength Range: {WAVELENGTH_MIN*1e9:.0f}-{WAVELENGTH_MAX*1e9:.0f} nm")
    print(f"  Plate Scale: {PLATE_SCALE_RAD * 206265:.3f} arcsec/pixel")
    print(f"  Diffraction Limit: {DIFFRACTION_LIMIT_PX:.2f} pixels")
    print(f"  Calculated PSF Kernel Size: {PSF_KERNEL_SIZE}x{PSF_KERNEL_SIZE} pixels")
    print("-----------------------------------------")

    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        return

    sharp_out_dir = os.path.join(output_dir, 'sharp')
    blur_out_dir = os.path.join(output_dir, 'blur')
    psf_out_dir = os.path.join(output_dir, 'psf')
    os.makedirs(sharp_out_dir, exist_ok=True)
    os.makedirs(blur_out_dir, exist_ok=True)
    os.makedirs(psf_out_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.fits', '.fit'))]
    random.shuffle(image_files)
    if not image_files:
        print(f"No FITS files found in '{input_dir}'.")
        return

    print(f"Found {len(image_files)} FITS files to process.")

    for filename in tqdm(image_files, desc="Processing FITS files"):
        sharp_image_path = os.path.join(input_dir, filename)
        print(f"\nProcessing {filename}...")

        try:
            with fits.open(sharp_image_path) as hdul:
                sharp_data = hdul[0].data
                sharp_header = hdul[0].header
                if sharp_data is None:
                    print(f"Warning: No data found in primary HDU for {filename}. Skipping.")
                    continue

            blurred_data, psf_kernel = apply_uniform_blur(
                sharp_data,
                show_psf=show_psf_flag
            )

            output_sharp_path = os.path.join(sharp_out_dir, "x" + filename)
            output_blur_path = os.path.join(blur_out_dir, "x" + filename)
            output_psf_path = os.path.join(psf_out_dir, "x" + filename)

            sharp_hdu = fits.PrimaryHDU(sharp_data, header=sharp_header)
            blur_hdu = fits.PrimaryHDU(blurred_data, header=sharp_header)
            psf_hdu = fits.PrimaryHDU(psf_kernel)

            sharp_hdu.writeto(output_sharp_path, overwrite=True)
            blur_hdu.writeto(output_blur_path, overwrite=True)
            psf_hdu.writeto(output_psf_path, overwrite=True)
            
            print(f"  Successfully saved FITS triplet for {filename}")

        except Exception as e:
            print(f"An error occurred while processing {filename}: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Create FITS training data with physically-scaled, Zernike-based uniform blur.")
    parser.add_argument("input_dir", type=str, help="Directory containing the original sharp FITS files.")
    parser.add_argument("output_dir", type=str, help="Directory where the training data will be saved.")
    parser.add_argument("--show-psf", action="store_true", help="Display the generated PSF for each image using matplotlib.")
    args = parser.parse_args()

    create_training_data(args.input_dir, args.output_dir, args.show_psf)
