import cv2
import numpy as np
import matplotlib.pyplot as plt

color_img = cv2.imread('background_night.jpg')


gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)


cv2.imwrite('background_night_gray.jpg', gray_img)

bit_planes = []
for i in range(8):
    plane = ((gray_img >> i) & 1) * 255
    bit_planes.append(plane)

plt.figure(figsize=(12, 6))
for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(bit_planes[i], cmap='gray')
    plt.title(f'Bit Plane {i}')
    plt.axis('off')

plt.tight_layout()
plt.show()
