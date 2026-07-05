import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf
from scipy.signal import butter, filtfilt, freqz, tf2zpk, welch

# === 1. Load Audio ===
filename = 'song_with_2piccolo.wav'  # ensure this file is in the same directory
y, sr = librosa.load(filename, sr=None)

# === 2. Analyze Spectrogram ===
plt.figure(figsize=(12, 4))
D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
plt.title("Spectrogram (Before Filtering)")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig("spectrogram_before.png")
plt.close()

# === 3. Power Spectral Density (to spot peaks) ===
f, Pxx = welch(y, sr, nperseg=2048)
plt.figure()
plt.semilogy(f, Pxx)
plt.title("Power Spectral Density")
plt.xlabel("Frequency [Hz]")
plt.ylabel("Power")
plt.grid()
plt.savefig("psd.png")
plt.close()

# === 4. Band-stop Filter ===
def bandstop_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='bandstop')
    return filtfilt(b, a, data), b, a

# Tune these cutoff frequencies based on your PSD or spectrogram
lowcut = 1000  # Hz
highcut = 3000  # Hz

filtered_y, b, a = bandstop_filter(y, lowcut, highcut, sr)

# === 5. Save Cleaned Audio ===
sf.write('restored_song.wav', filtered_y, sr)

# === 6. Spectrogram After Filtering ===
plt.figure(figsize=(12, 4))
D_filtered = librosa.amplitude_to_db(np.abs(librosa.stft(filtered_y)), ref=np.max)
librosa.display.specshow(D_filtered, sr=sr, x_axis='time', y_axis='log')
plt.title("Spectrogram (After Filtering)")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig("spectrogram_after.png")
plt.close()

# === 7. Bode Plot ===
w, h = freqz(b, a, worN=8000)
plt.figure()
plt.semilogx(w * sr / (2 * np.pi), 20 * np.log10(np.abs(h)))
plt.title('Bode Plot')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Gain [dB]')
plt.grid(which='both', linestyle='--')
plt.savefig("bode_plot.png")
plt.close()

# === 8. Pole-Zero Plot ===
z, p, _ = tf2zpk(b, a)
plt.figure()
plt.scatter(np.real(z), np.imag(z), label='Zeros', marker='o')
plt.scatter(np.real(p), np.imag(p), label='Poles', marker='x')
plt.title("Pole-Zero Plot")
plt.axhline(0, color='black')
plt.axvline(0, color='black')
plt.xlabel("Real")
plt.ylabel("Imaginary")
plt.grid()
plt.legend()
plt.axis("equal")
plt.savefig("pole_zero_plot.png")
plt.close()

print(" Filtering complete. Output saved as 'restored_song.wav'")
