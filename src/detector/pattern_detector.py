from typing import List, Tuple
import numpy as np


def detect_pattern_frequencies(
    image: np.ndarray,
    peak_threshold_factor: float = 10.0,
) -> List[Tuple[int, int]]:
    """
    FFT 频域分析，返回需要过滤的频域峰值坐标列表。
    排除直流分量（中心点）和低频区域（半径 < 5）。
    """
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray = gray.astype(np.float32)

    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    # 排除中心低频区域
    mask = np.ones((h, w), dtype=bool)
    radius_exclude = max(5, min(h, w) // 20)
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    mask[dist < radius_exclude] = False

    valid_magnitudes = magnitude[mask]
    threshold = valid_magnitudes.mean() * peak_threshold_factor

    peak_coords = []
    ys, xs = np.where((magnitude > threshold) & mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        # 只保留一侧（FFT 共轭对称，避免重复）
        if y < cy or (y == cy and x < cx):
            peak_coords.append((int(y), int(x)))

    return peak_coords
