from typing import List, Tuple
import numpy as np
import cv2


def generate_mask_from_detections(
    image_shape: Tuple[int, int],
    detections: list,
    dilation_px: int = 5,
) -> np.ndarray:
    """从检测结果生成二值掩码（uint8，255=需修复区域）。"""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for det in detections:
        mask[det.y1:det.y2, det.x1:det.x2] = 255

    if dilation_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (dilation_px * 2 + 1, dilation_px * 2 + 1)
        )
        mask = cv2.dilate(mask, kernel)

    return mask


def generate_mask_from_region(
    image_shape: Tuple[int, int],
    region: Tuple[int, int, int, int],
    dilation_px: int = 3,
) -> np.ndarray:
    """从矩形区域生成掩码。"""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = region
    mask[y1:y2, x1:x2] = 255

    if dilation_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (dilation_px * 2 + 1, dilation_px * 2 + 1)
        )
        mask = cv2.dilate(mask, kernel)

    return mask
