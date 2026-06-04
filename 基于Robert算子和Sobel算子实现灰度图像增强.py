import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('background_night.jpg', cv2.IMREAD_GRAYSCALE)

robert_x = np.array([[-1, 0], [0, 1]], dtype=np.float32)
robert_y = np.array([[0, -1], [1, 0]], dtype=np.float32)
gx_robert = cv2.filter2D(img, cv2.CV_32F, robert_x)
gy_robert = cv2.filter2D(img, cv2.CV_32F, robert_y)
robert_edge = cv2.convertScaleAbs(np.sqrt(gx_robert**2 + gy_robert**2))

gx_sobel = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
gy_sobel = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
sobel_edge = cv2.convertScaleAbs(np.sqrt(gx_sobel**2 + gy_sobel**2))

robert_enhanced = cv2.addWeighted(img, 0.7, robert_edge, 0.3, 0)
sobel_enhanced = cv2.addWeighted(img, 0.7, sobel_edge, 0.3, 0)

plt.figure(figsize=(10, 6))
plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.title("Robert Edge")
plt.imshow(robert_edge, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.title("Sobel Edge")
plt.imshow(sobel_edge, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.title("Robert Enhanced")
plt.imshow(robert_enhanced, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.title("Sobel Enhanced")
plt.imshow(sobel_enhanced, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
