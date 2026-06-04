import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
image = cv2.imread('background_night.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
flipped_image = cv2.flip(image_rgb, 0)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("原图像")
plt.imshow(image_rgb)
plt.axis('off')
plt.subplot(1, 2, 2)
plt.title("垂直镜像图像")
plt.imshow(flipped_image)
plt.axis('off')
plt.tight_layout()
plt.show()