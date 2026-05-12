import numpy as np
import cv2


def inpaint_cv(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    radius: int = 3,
) -> np.ndarray:
    """
    OpenCV inpainting，适合文字水印小区域。
    method: "telea"（快速行进法）或 "ns"（Navier-Stokes）。
    """
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(image, mask, radius, flag)
