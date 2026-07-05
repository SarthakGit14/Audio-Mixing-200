# Signal Processing: Frequency Mixer & Audio Demixer

A Digital Signal Processing project implementing frequency-domain techniques for image fusion and audio denoising using Fourier analysis and digital filter design.

---

## Overview

This project consists of two independent DSP applications:

- **Frequency Mixer:** Fuses two grayscale images by combining their low- and high-frequency components using the 2D Fourier Transform.
- **Frequency Demixer:** Removes high-frequency piccolo interference from an audio recording using Butterworth filtering and spectral analysis.

The project demonstrates practical applications of Fourier transforms, frequency-domain filtering, and digital signal processing in both image and audio analysis.

---

## Project Structure

```
Signal-Processing/
│── Q_1.py                    # Image frequency mixer
│── Q_2.py                    # Audio frequency demixer
│── cat_gray.jpg
│── dog_gray.jpg
│── song_with_2piccolo.wav
│── Project_Report.pdf
└── README.md
```

---

# Part I — Image Frequency Mixer

## Objective

Fuse two grayscale images by combining:

- Low-frequency components (overall structure)
- High-frequency components (fine details)

using the 2D Fast Fourier Transform.

### Methodology

- Load grayscale images
- Compute 2D FFT
- Shift frequency spectrum to the center
- Design circular low-pass and high-pass masks
- Fuse frequency components
- Reconstruct image using inverse FFT

### Concepts Used

- 2D FFT
- Frequency-domain filtering
- Circular masks
- Image reconstruction
- Fourier Transform properties
- Rotation invariance

---

# Part II — Audio Frequency Demixer

## Objective

Suppress unwanted high-frequency piccolo tones from an audio recording while preserving the original musical content.

### Methodology

- Load audio signal
- Visualize spectrogram
- Analyze frequency spectrum
- Design Butterworth filter
- Apply zero-phase filtering
- Generate filtered audio
- Compare frequency responses before and after filtering

### Signal Analysis

- Spectrogram
- Power Spectral Density (Welch)
- FFT Magnitude Spectrum
- Bode Plot
- Pole-Zero Plot

---

## Technologies Used

- Python
- NumPy
- OpenCV
- Matplotlib
- SciPy
- Librosa
- SoundFile

---

## Results

### Image Processing

- Successfully fused structural information from one image with high-frequency details from another.
- Demonstrated rotation properties of the Fourier Transform.
- Implemented customizable frequency-domain masks for image fusion.

### Audio Processing

- Removed high-frequency piccolo components using digital filtering.
- Preserved low-frequency musical content.
- Validated results through spectrograms, FFT analysis, and PSD plots.

---

## Key Concepts

- Fast Fourier Transform (FFT)
- Digital Signal Processing
- Frequency-Domain Filtering
- Image Fusion
- Butterworth Filters
- Spectral Analysis
- Power Spectral Density
- Pole-Zero Analysis

---

## Future Improvements

- Adaptive frequency mask generation
- Wavelet-based image fusion
- Automatic noise frequency estimation
- FIR filter implementation
- Interactive GUI for parameter tuning
- Real-time audio filtering

---

## Author

**Sarthak Sehgal**

Department of Electrical Engineering  
Indian Institute of Technology Kanpur
