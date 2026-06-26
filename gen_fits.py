import os
import random
import numpy as np
from PIL import Image, ImageOps
from astropy.io import fits

def create_random_fits_crops(input_dir, output_dir, num_files=8000, crop_size=1024):
    """
    Loads random PNGs, crops a square sub-image, applies a random flip,
    and saves it as a floating-point FITS file.

    Args:
        input_dir (str): The directory containing the input PNG files.
        output_dir (str): The directory where the output FITS files will be saved.
        num_files (int, optional): The number of FITS files to create. Defaults to 1000.
        crop_size (int, optional): The size of the square crop. Defaults to 1024.
    """
    # --- 1. Identify PNG files ---
    try:
        png_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.png')]
        if not png_files:
            print(f"Error: No PNG files found in '{input_dir}'")
            return
    except FileNotFoundError:
        print(f"Error: The input directory '{input_dir}' was not found.")
        return

    # --- 2. Create output directory ---
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output will be saved to '{output_dir}'")

    # --- 3. Process files ---
    for i in range(num_files):
        try:
            # --- a. Select a random PNG file ---
            random_file = random.choice(png_files)
            file_path = os.path.join(input_dir, random_file)

            # --- b. Load the image ---
            with Image.open(file_path) as img:
                width, height = img.size

                # --- c. Determine random crop coordinates ---
                if width < crop_size or height < crop_size:
                    print(f"Skipping {random_file}: image is smaller than crop size.")
                    continue

                left = random.randint(0, width - crop_size)
                top = random.randint(0, height - crop_size)
                cropped_img = img.crop((left, top, left + crop_size, top + crop_size))

                # --- d. Apply a random flip (horizontal or vertical) ---
                flip_type = "none"
                if random.random() > 0.5:
                    cropped_img = ImageOps.mirror(cropped_img) # Horizontal flip
                    flip_type = "hflip"
                else:
                    cropped_img = ImageOps.flip(cropped_img) # Vertical flip
                    flip_type = "vflip"

                # --- e. Convert to a floating-point NumPy array ---
                # Convert to grayscale ('L') for a 2D array, then to float
                cropped_array = np.array(cropped_img.convert('L'), dtype=np.float32)

            # --- f. Create a FITS file ---
            # Add information to the FITS header
            hdu = fits.PrimaryHDU(data=cropped_array)
            hdu.header['SOURCE'] = (random_file, 'Original source image')
            hdu.header['CROP_X'] = (left, 'X-coordinate of crop start')
            hdu.header['CROP_Y'] = (top, 'Y-coordinate of crop start')
            hdu.header['FLIP'] = (flip_type, 'Random flip applied (hflip/vflip)')
            hdul = fits.HDUList([hdu])

            # --- g. Save the FITS file ---
            # Include flip type in filename for easy identification
            base_name = os.path.splitext(random_file)[0]
            output_filename = f"ycrop_{i+1:04d}_{flip_type}_{base_name}.fits"
            output_path = os.path.join(output_dir, output_filename)
            hdul.writeto(output_path, overwrite=True)

            print(f"Successfully created {output_filename}")

        except Exception as e:
            print(f"An error occurred while processing a file: {e}")

    print(f"\nProcessing complete. {num_files} FITS files created.")


if __name__ == '__main__':
    # --- Configuration with your specified paths ---
    input_directory = './pngs'
    output_directory = './fits'
    x = random.random()

    # Create the input directory if it doesn't exist, so you can add files.
    if not os.path.exists(input_directory):
        os.makedirs(input_directory)
        print(f"Created input directory '{input_directory}'. Please add your PNG files there.")
    else:
        create_random_fits_crops(input_directory, output_directory)
