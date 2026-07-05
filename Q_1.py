import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the image in grayscale
cat_img = cv2.imread("cat_gray.jpg", cv2.IMREAD_GRAYSCALE)

# ------------------------------
# Step 1: 2D Fourier Transform
# ------------------------------
# Compute 2D DFT
dft = np.fft.fft2(cat_img)
# Shift low frequencies to center
dft_shifted = np.fft.fftshift(dft)

# Magnitude Spectrum
magnitude_spectrum = np.abs(dft_shifted)
magnitude_spectrum_db = 20 * np.log10(magnitude_spectrum + 1e-5)  # in dB scale

# ------------------------------
# Step 2: Rotate Image by 90°
# ------------------------------
cat_rotated = np.rot90(cat_img, k=1)  # rotate anti-clockwise

# 2D DFT of rotated image
dft_rotated = np.fft.fft2(cat_rotated)
dft_rotated_shifted = np.fft.fftshift(dft_rotated)

magnitude_rotated = np.abs(dft_rotated_shifted)
magnitude_rotated_db = 20 * np.log10(magnitude_rotated + 1e-5)

# ------------------------------
# Step 3: Plot All Results
# ------------------------------
fig, axs = plt.subplots(2, 3, figsize=(15, 10))

axs[0, 0].imshow(cat_img, cmap='gray')
axs[0, 0].set_title("Original Image (Cat)")
axs[0, 0].axis("off")

axs[0, 1].imshow(magnitude_spectrum, cmap='gray')
axs[0, 1].set_title("Magnitude Spectrum")
axs[0, 1].axis("off")

axs[0, 2].imshow(magnitude_spectrum_db, cmap='gray')
axs[0, 2].set_title("Magnitude Spectrum (dB)")
axs[0, 2].axis("off")

axs[1, 0].imshow(cat_rotated, cmap='gray')
axs[1, 0].set_title("Rotated Image (90° Anti-clockwise)")
axs[1, 0].axis("off")

axs[1, 1].imshow(magnitude_rotated, cmap='gray')
axs[1, 1].set_title("Rotated Magnitude Spectrum")
axs[1, 1].axis("off")

axs[1, 2].imshow(magnitude_rotated_db, cmap='gray')
axs[1, 2].set_title("Rotated Magnitude Spectrum (dB)")
axs[1, 2].axis("off")

plt.tight_layout()
plt.show()
# Load the second image (dog image) in grayscale
dog_img = cv2.imread("dog_gray.jpg", cv2.IMREAD_GRAYSCALE)

# Resize both images to the same shape if necessary
cat_resized = cv2.resize(cat_img, (256, 256))
dog_resized = cv2.resize(dog_img, (256, 256))

# Compute the 2D FFT of both images
cat_fft = np.fft.fft2(cat_resized)
dog_fft = np.fft.fft2(dog_resized)

# Shift zero-frequency component to the center
cat_fft_shift = np.fft.fftshift(cat_fft)
dog_fft_shift = np.fft.fftshift(dog_fft)

# Create frequency mask for fusion
rows, cols = cat_resized.shape
crow, ccol = rows // 2, cols // 2

# Low-pass mask for dog (structure), high-pass for cat (details)
radius = 30
mask = np.zeros_like(cat_resized)
cv2.circle(mask, (ccol, crow), radius, 1, thickness=-1)
low_pass_mask = mask
high_pass_mask = 1 - mask

# Apply masks to respective frequency components
fused_fft = (dog_fft_shift * low_pass_mask) + (cat_fft_shift * high_pass_mask)

# Inverse shift and inverse FFT to reconstruct fused image
fused_ifft = np.fft.ifft2(np.fft.ifftshift(fused_fft))
fused_image = np.abs(fused_ifft)

# Normalize for display
fused_image_normalized = cv2.normalize(fused_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Plot results
fig, axs = plt.subplots(1, 4, figsize=(20, 5))
axs[0].imshow(cat_resized, cmap='gray')
axs[0].set_title("Cat Image (Details)")
axs[0].axis("off")

axs[1].imshow(dog_resized, cmap='gray')
axs[1].set_title("Dog Image (Structure)")
axs[1].axis("off")

axs[2].imshow(mask, cmap='gray')
axs[2].set_title("Low-Pass Mask")
axs[2].axis("off")

axs[3].imshow(fused_image_normalized, cmap='gray')
axs[3].set_title("Fused Image")
axs[3].axis("off")

plt.tight_layout()
plt.show()