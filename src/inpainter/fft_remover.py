from typing import List, Tuple
import numpy as np


def remove_pattern_fft(
    image: np.ndarray,
    peak_coords: List[Tuple[int, int]],
    notch_radius: int = 3,
) -> np.ndarray:
    """
    对 RGB 三通道分别做 FFT 陷波滤波，去除重复平铺水印。
    peak_coords: detect_pattern_frequencies 返回的频域峰值坐标（单侧）。
    """
    result = image.copy().astype(np.float32)
    channels = image.shape[2] if image.ndim == 3 else 1

    for c in range(channels):
        channel = image[:, :, c] if channels > 1 else image
        channel = channel.astype(np.float32)

        fft = np.fft.fft2(channel)
        fft_shift = np.fft.fftshift(fft)

        h, w = channel.shape
        cy, cx = h // 2, w // 2

        # 对每个峰值及其共轭对称点应用陷波（置零）
        y_idx, x_idx = np.ogrid[:h, :w]
        for py, px in peak_coords:
            # 主峰
            dist = np.sqrt((y_idx - py) ** 2 + (x_idx - px) ** 2)
            fft_shift[dist <= notch_radius] = 0
            # 共轭对称峰
            sym_y = 2 * cy - py
            sym_x = 2 * cx - px
            dist_sym = np.sqrt((y_idx - sym_y) ** 2 + (x_idx - sym_x) ** 2)
            fft_shift[dist_sym <= notch_radius] = 0

        fft_ishift = np.fft.ifftshift(fft_shift)
        channel_result = np.abs(np.fft.ifft2(fft_ishift))
        channel_result = np.clip(channel_result, 0, 255)

        if channels > 1:
            result[:, :, c] = channel_result
        else:
            result = channel_result

    return result.astype(np.uint8)
