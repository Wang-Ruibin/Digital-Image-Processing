import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68,109,103, 77],
    [24, 35, 55, 64, 81,104,113, 92],
    [49, 64, 78, 87,103,121,120,101],
    [72, 92, 95, 98,112,100,103, 99]
])
def dct2(block):
    return cv2.dct(np.float32(block))
def idct2(block):
    return cv2.idct(np.float32(block))

def rle_encode(arr):
    flat = arr.flatten()
    encoded = []
    prev = flat[0]
    count = 1
    for curr in flat[1:]:
        if curr == prev:
            count += 1
        else:
            encoded.append((prev, count))
            prev = curr
            count = 1
    encoded.append((prev, count))
    return encoded

def rle_decode(encoded, shape):
    flat = []
    for val, count in encoded:
        flat.extend([val]*count)
    return np.array(flat).reshape(shape)

def compress(img, quant_matrix=Q, threshold=5):
    h, w = img.shape
    padded_h = h + (8 - h % 8) % 8
    padded_w = w + (8 - w % 8) % 8
    img_padded = np.pad(img, ((0, padded_h - h), (0, padded_w - w)), mode='constant')
    blocks = []

    for i in range(0, padded_h, 8):
        for j in range(0, padded_w, 8):
            block = img_padded[i:i+8, j:j+8]
            dct_block = dct2(block)
            quant_block = np.round(dct_block / quant_matrix)
            quant_block[np.abs(quant_block) < threshold] = 0
            blocks.append(quant_block)

    compressed_data = rle_encode(np.array(blocks))
    return compressed_data, img_padded.shape
def decompress(compressed_data, shape, quant_matrix=Q):
    blocks_flat = rle_decode(compressed_data, (-1, 8, 8))
    h, w = shape
    reconstructed = np.zeros((h, w), dtype=np.float32)
    idx = 0
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            quant_block = blocks_flat[idx]
            dequant = quant_block * quant_matrix
            idct_block = idct2(dequant)
            reconstructed[i:i+8, j:j+8] = idct_block
            idx += 1
    return np.clip(reconstructed[:h, :w], 0, 255).astype(np.uint8)

def main():
    img = cv2.imread('background_night.jpg', cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("图像读取失败！请确认路径正确。")
        return
    original_size = img.size
    compressed_data, shape = compress(img, Q, threshold=5)
    restored_img = decompress(compressed_data, shape, Q)
    cv2.imwrite("restored_image.jpg", restored_img)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.title("原始图像")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("解压缩后图像")
    plt.imshow(restored_img, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    compressed_size = len(compressed_data) * 2 
    compression_ratio = original_size / compressed_size
    print(f"压缩率：{compression_ratio:.2f}（原始：{original_size}，压缩后：{compressed_size}）")

if __name__ == '__main__':
    main()
