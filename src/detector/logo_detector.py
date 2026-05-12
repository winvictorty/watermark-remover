from typing import Optional, Tuple
import numpy as np
import cv2


def detect_logo(
    image: np.ndarray,
    region: Optional[Tuple[int, int, int, int]] = None,
    corner_scan: bool = True,
    corner_ratio: float = 0.2,
    edge_threshold: float = 2.0,
) -> Optional[Tuple[int, int, int, int]]:
    """
    检测 Logo 水印位置，返回 (x1, y1, x2, y2) 或 None。

    region: 用户手动指定区域，优先使用。
    corner_scan: 自动扫描四角边缘密度异常区域。
    corner_ratio: 扫描区域占图像宽/高的比例。
    edge_threshold: 角落边缘密度超过全图均值多少倍才认为有 Logo。
    """
    if region is not None:
        return region

    if not corner_scan:
        return None

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)

    cw = int(w * corner_ratio)
    ch = int(h * corner_ratio)
    global_density = edges.mean()

    corners = [
        (0, 0, cw, ch),
        (w - cw, 0, w, ch),
        (0, h - ch, cw, h),
        (w - cw, h - ch, w, h),
    ]

    best_region = None
    best_density = global_density * edge_threshold

    for x1, y1, x2, y2 in corners:
        region_edges = edges[y1:y2, x1:x2]
        density = region_edges.mean()
        if density > best_density:
            best_density = density
            best_region = (x1, y1, x2, y2)

    return best_region
