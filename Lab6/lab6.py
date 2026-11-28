import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
import os


def save_fig(name):
    plt.savefig(os.path.join('../Data', name), dpi=300, bbox_inches='tight')


image = cv2.imread('photo.jpg', cv2.IMREAD_GRAYSCALE)


image_float = image.astype(np.float64)
height, width = image.shape
print('Размер изображения:', image.shape)

# 1. Три ступени преобразования Хаара


def haar_step(block):
    left = (block[:, 0::2] + block[:, 1::2]) / np.sqrt(2)
    right = (block[:, 0::2] - block[:, 1::2]) / np.sqrt(2)
    rows = np.concatenate((left, right), axis=1)

    top = (rows[0::2] + rows[1::2]) / np.sqrt(2)
    bottom = (rows[0::2] - rows[1::2]) / np.sqrt(2)
    return np.concatenate((top, bottom), axis=0)


def haar_transform(img, levels):
    result = img.astype(np.float64).copy()
    h, w = result.shape
    for level in range(levels):
        y, x = h // 2**level, w // 2**level
        result[:y, :x] = haar_step(result[:y, :x])
    return result


coeffs = [haar_transform(image_float, level) for level in (1, 2, 3)]

plt.figure(figsize=(15, 5))
for level, current in enumerate(coeffs, 1):
    plt.subplot(1, 3, level)
    plt.imshow(np.log1p(np.abs(current)), cmap='gray')
    plt.title(f'Коэффициенты: уровень {level}')
    plt.axis('off')
plt.tight_layout()
save_fig('L6_photo_haar_coeffs.png')
plt.show()


plt.figure(figsize=(15, 5))
for level, current in enumerate(coeffs, 1):
    h, w = height // 2**level, width // 2**level
    ll = current[:h, :w] / 2**level
    print(f'Уровень {level}: размер LL = {h} × {w}')
    plt.subplot(1, 3, level)
    plt.imshow(ll, cmap='gray', vmin=0, vmax=255)
    plt.title(f'{h} × {w}')
    plt.axis('off')
plt.tight_layout()
save_fig('L6_photo_haar_ll.png')
plt.show()


# 2. Обратное преобразование


def inverse_haar_step(block):
    h, w = block.shape
    rows = np.empty_like(block)
    rows[0::2] = (block[:h//2] + block[h//2:]) / np.sqrt(2)
    rows[1::2] = (block[:h//2] - block[h//2:]) / np.sqrt(2)

    result = np.empty_like(block)
    result[:, 0::2] = (rows[:, :w//2] + rows[:, w//2:]) / np.sqrt(2)
    result[:, 1::2] = (rows[:, :w//2] - rows[:, w//2:]) / np.sqrt(2)
    return result


def inverse_haar(coefficient_matrix, levels):
    result = coefficient_matrix.copy()
    h, w = result.shape
    for level in range(levels - 1, -1, -1):
        y, x = h // 2**level, w // 2**level
        result[:y, :x] = inverse_haar_step(result[:y, :x])
    return result


restored = inverse_haar(coeffs[2], 3)
print('Максимальная ошибка без сжатия:', np.max(np.abs(restored - image_float)))

#3. Сжатие: оставляем только область LL

restored_images = []
plt.figure(figsize=(11, 10))
plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray', vmin=0, vmax=255)
plt.title('Исходная фотография')
plt.axis('off')

for level, current in enumerate(coeffs, 1):
    h, w = height // 2**level, width // 2**level
    compressed = np.zeros_like(current)
    compressed[:h, :w] = current[:h, :w]
    reconstructed = inverse_haar(compressed, level)
    restored_images.append(reconstructed)

    mse = np.mean((image_float - reconstructed) ** 2)
    ssim = structural_similarity(image_float, reconstructed, data_range=255)
    print(f'Уровень {level}: коэффициентов {compressed.size // 4**level} / {compressed.size}, '
          f'MSE = {mse:.2f}, SSIM = {ssim:.4f}')

    plt.subplot(2, 2, level + 1)
    plt.imshow(reconstructed, cmap='gray', vmin=0, vmax=255)
    plt.title(f'LL, уровень {level}')
    plt.axis('off')

plt.tight_layout()
save_fig('L6_photo_haar_compression.png')
plt.show()
