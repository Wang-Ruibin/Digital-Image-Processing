import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif']=['SimHei']
image = cv2.imread('background_night.jpg') 
if image is None:
    print("图像加载失败，请确认路径是否正确")
    exit()
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
transposed_image = cv2.transpose(image_rgb)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("原图像")
plt.imshow(image_rgb)
plt.axis('off')
plt.subplot(1, 2, 2)
plt.title("转置图像")
plt.imshow(transposed_image)
plt.axis('off')
plt.tight_layout()
plt.show()