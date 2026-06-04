import cv2
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
def add_salt_pepper_noise(image, prob):
    noisy = image.copy()
    h, w = image.shape[:2]
    num_noise = int(prob * h * w)
    for _ in range(num_noise // 2):
        i = np.random.randint(0, h)
        j = np.random.randint(0, w)
        noisy[i, j] = 255
    for _ in range(num_noise // 2):
        i = np.random.randint(0, h)
        j = np.random.randint(0, w)
        noisy[i, j] = 0

    return noisy
image = cv2.imread('background_night.jpg', cv2.IMREAD_GRAYSCALE)
noisy_image = add_salt_pepper_noise(image, 0.03)
mean_filtered = cv2.blur(noisy_image, (3, 3))
median_filtered = cv2.medianBlur(noisy_image, 3)
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.title("原图像")
plt.imshow(image, cmap='gray')
plt.axis('off')
plt.subplot(2, 2, 2)
plt.title("添加椒盐噪声后")
plt.imshow(noisy_image, cmap='gray')
plt.axis('off')
plt.subplot(2, 2, 3)
plt.title("3×3 均值滤波结果")
plt.imshow(mean_filtered, cmap='gray')
plt.axis('off')
plt.subplot(2, 2, 4)
plt.title("3×3 中值滤波结果")
plt.imshow(median_filtered, cmap='gray')
plt.axis('off')
plt.tight_layout()
plt.show()