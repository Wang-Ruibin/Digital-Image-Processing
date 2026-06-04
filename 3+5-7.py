import cv2
import numpy as np
import matplotlib.pyplot as plt

img1 = cv2.imread('background_night.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('20231208_093046.jpg', cv2.IMREAD_GRAYSCALE)
img1 = cv2.resize(img1, (256, 256))
img2 = cv2.resize(img2, (256, 256))

f1 = np.fft.fft2(img1)
f2 = np.fft.fft2(img2)
f1_shift = np.fft.fftshift(f1)
f2_shift = np.fft.fftshift(f2)


mag1 = np.abs(f1_shift)
mag2 = np.abs(f2_shift)
phase1 = np.angle(f1_shift)
phase2 = np.angle(f2_shift)


new_f1 = np.fft.ifft2(np.fft.ifftshift(mag1 * np.exp(1j * phase2)))
new_f2 = np.fft.ifft2(np.fft.ifftshift(mag2 * np.exp(1j * phase1)))
new_img1 = np.abs(new_f1).astype(np.uint8)
new_img2 = np.abs(new_f2).astype(np.uint8)


new_img3 = cv2.addWeighted(new_img1, 0.5, new_img2, 0.5, 0)
def show_img(title, img, pos):
    plt.subplot(3, 3, pos)
    plt.title(title)
    plt.imshow(img, cmap='gray')
    plt.axis('off')

plt.figure(figsize=(12, 10))

show_img("Freq1 (origin)", np.log(1 + np.abs(f1)), 1)
show_img("Freq2 (origin)", np.log(1 + np.abs(f2)), 2)
show_img("Centered Spectrum", np.log(1 + np.abs(f1_shift)), 3)

show_img("Mag1", np.log(1 + mag1), 4)
show_img("Mag2", np.log(1 + mag2), 5)
show_img("Phase Diff", np.abs(phase1 - phase2), 6)

show_img("Rebuild1 (Mag1 + Phase2)", new_img1, 7)
show_img("Rebuild2 (Mag2 + Phase1)", new_img2, 8)
show_img("Sum Image (Re1 + Re2)", new_img3, 9)
plt.tight_layout()
plt.show()