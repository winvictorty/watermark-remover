from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    text: str = ""


def detect_text(image: np.ndarray, confidence_threshold: float = 0.5) -> List[Detection]:
    """使用 EasyOCR 检测文字水印区域，返回 bounding box 列表。"""
    import easyocr

    reader = easyocr.Reader(["ch_sim", "en"], gpu=False, verbose=False)
    results = reader.readtext(image)

    detections = []
    for bbox, text, confidence in results:
        if confidence < confidence_threshold:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        detections.append(Detection(
            x1=int(min(xs)),
            y1=int(min(ys)),
            x2=int(max(xs)),
            y2=int(max(ys)),
            confidence=confidence,
            text=text,
        ))

    return detections
