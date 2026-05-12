from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
import cv2


@dataclass
class RemoveConfig:
    watermark_type: str = "auto"   # text | logo | pattern | auto
    method: str = "auto"           # cv | lama | fft | auto
    region: Optional[Tuple[int, int, int, int]] = None
    confidence_threshold: float = 0.5
    dilation_px: int = 5
    workers: int = 2


def _auto_detect_type(image: np.ndarray, config: RemoveConfig) -> str:
    """尝试自动判断水印类型，返回 text / logo / pattern / unknown。"""
    from src.detector.text_detector import detect_text
    from src.detector.logo_detector import detect_logo
    from src.detector.pattern_detector import detect_pattern_frequencies

    detections = detect_text(image, config.confidence_threshold)
    if detections:
        return "text"

    logo_region = detect_logo(image, region=config.region)
    if logo_region:
        return "logo"

    peaks = detect_pattern_frequencies(image)
    if peaks:
        return "pattern"

    return "unknown"


def _process_frame(image: np.ndarray, config: RemoveConfig) -> np.ndarray:
    """处理单帧图像，返回去水印后的图像。"""
    from src.detector.text_detector import detect_text
    from src.detector.logo_detector import detect_logo
    from src.detector.pattern_detector import detect_pattern_frequencies
    from src.mask.mask_generator import generate_mask_from_detections, generate_mask_from_region
    from src.inpainter.cv_inpainter import inpaint_cv
    from src.inpainter.lama_inpainter import inpaint_lama
    from src.inpainter.fft_remover import remove_pattern_fft

    wtype = config.watermark_type
    if wtype == "auto":
        wtype = _auto_detect_type(image, config)
        if wtype == "unknown":
            raise ValueError(
                "无法自动检测水印类型，请使用 --type 手动指定（text / logo / pattern）"
            )

    if wtype == "text":
        detections = detect_text(image, config.confidence_threshold)
        if not detections:
            return image
        mask = generate_mask_from_detections(image.shape, detections, config.dilation_px)
        method = config.method if config.method != "auto" else "cv"
        if method == "lama":
            return inpaint_lama(image, mask)
        return inpaint_cv(image, mask)

    if wtype == "logo":
        logo_region = detect_logo(image, region=config.region)
        if logo_region is None:
            raise ValueError("未检测到 Logo 区域，请使用 --region 手动指定")
        mask = generate_mask_from_region(image.shape, logo_region, config.dilation_px)
        method = config.method if config.method != "auto" else "lama"
        if method == "cv":
            return inpaint_cv(image, mask)
        return inpaint_lama(image, mask)

    if wtype == "pattern":
        peaks = detect_pattern_frequencies(image)
        if not peaks:
            return image
        return remove_pattern_fft(image, peaks)

    raise ValueError(f"未知水印类型: {wtype}")


def process_image(input_path: str, output_path: str, config: RemoveConfig) -> dict:
    """处理单张图片。"""
    image = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if image is None:
        return {"ok": False, "msg": f"无法读取图片: {input_path}"}

    try:
        result = _process_frame(image, config)
    except Exception as e:
        return {"ok": False, "msg": str(e)}

    cv2.imwrite(output_path, result)
    return {"ok": True, "msg": f"已保存到 {output_path}"}


def process_video(input_path: str, output_path: str, config: RemoveConfig) -> dict:
    """处理视频，静态水印只检测一次掩码，复用到所有帧。"""
    from src.video_processor import process_video_frames

    try:
        process_video_frames(input_path, output_path, config)
    except Exception as e:
        return {"ok": False, "msg": str(e)}

    return {"ok": True, "msg": f"已保存到 {output_path}"}
