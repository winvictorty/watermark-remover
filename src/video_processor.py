import os
import tempfile
from multiprocessing import Pool
from typing import Optional
import numpy as np
import cv2
import ffmpeg
from tqdm import tqdm

from src.pipeline import RemoveConfig, _process_frame


def _worker_init(config_dict: dict):
    """子进程初始化，重建 RemoveConfig。"""
    global _worker_config
    _worker_config = RemoveConfig(**config_dict)


def _worker_process(args):
    """子进程处理单帧：读取 → inpaint → 写回。"""
    frame_path, out_path, static_mask_path = args
    frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)

    if static_mask_path:
        # 使用预计算的静态掩码，跳过检测步骤
        mask = cv2.imread(static_mask_path, cv2.IMREAD_GRAYSCALE)
        from src.inpainter.cv_inpainter import inpaint_cv
        from src.inpainter.lama_inpainter import inpaint_lama

        method = _worker_config.method if _worker_config.method != "auto" else (
            "lama" if _worker_config.watermark_type == "logo" else "cv"
        )
        if method == "lama":
            result = inpaint_lama(frame, mask)
        else:
            result = inpaint_cv(frame, mask)
    else:
        result = _process_frame(frame, _worker_config)

    cv2.imwrite(out_path, result)


def _compute_static_mask(first_frame: np.ndarray, config: RemoveConfig) -> Optional[np.ndarray]:
    """从第一帧计算静态掩码（text / logo 类型）。"""
    from src.detector.text_detector import detect_text
    from src.detector.logo_detector import detect_logo
    from src.mask.mask_generator import generate_mask_from_detections, generate_mask_from_region

    wtype = config.watermark_type
    if wtype == "text":
        detections = detect_text(first_frame, config.confidence_threshold)
        if detections:
            return generate_mask_from_detections(first_frame.shape, detections, config.dilation_px)
    elif wtype == "logo":
        region = detect_logo(first_frame, region=config.region)
        if region:
            return generate_mask_from_region(first_frame.shape, region, config.dilation_px)
    return None


def process_video_frames(input_path: str, output_path: str, config: RemoveConfig) -> None:
    """
    提取视频帧，并行处理，重新封装并保留原始音轨。
    静态水印（text/logo）只检测第一帧的掩码，复用到所有帧。
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        frames_dir = os.path.join(tmpdir, "frames")
        out_frames_dir = os.path.join(tmpdir, "out_frames")
        os.makedirs(frames_dir)
        os.makedirs(out_frames_dir)

        # 提取帧
        (
            ffmpeg
            .input(input_path)
            .output(os.path.join(frames_dir, "%05d.png"), start_number=1)
            .run(quiet=True, overwrite_output=True)
        )

        frame_files = sorted(
            f for f in os.listdir(frames_dir) if f.endswith(".png")
        )
        if not frame_files:
            raise RuntimeError("视频帧提取失败，请确认 ffmpeg 已安装")

        # 计算静态掩码（仅 text/logo 类型）
        static_mask_path = None
        if config.watermark_type in ("text", "logo", "auto"):
            first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
            static_mask = _compute_static_mask(first_frame, config)
            if static_mask is not None:
                static_mask_path = os.path.join(tmpdir, "static_mask.png")
                cv2.imwrite(static_mask_path, static_mask)

        # 构建任务列表
        tasks = [
            (
                os.path.join(frames_dir, f),
                os.path.join(out_frames_dir, f),
                static_mask_path,
            )
            for f in frame_files
        ]

        config_dict = {
            "watermark_type": config.watermark_type,
            "method": config.method,
            "region": config.region,
            "confidence_threshold": config.confidence_threshold,
            "dilation_px": config.dilation_px,
            "workers": config.workers,
        }

        with Pool(
            processes=config.workers,
            initializer=_worker_init,
            initargs=(config_dict,),
        ) as pool:
            list(tqdm(
                pool.imap(_worker_process, tasks),
                total=len(tasks),
                desc="处理帧",
                unit="帧",
            ))

        # 重新封装，保留原始音轨
        video_stream = ffmpeg.input(os.path.join(out_frames_dir, "%05d.png"), start_number=1)
        audio_stream = ffmpeg.input(input_path).audio

        try:
            (
                ffmpeg
                .output(video_stream, audio_stream, output_path,
                        vcodec="libx264", acodec="copy", pix_fmt="yuv420p")
                .run(quiet=True, overwrite_output=True)
            )
        except ffmpeg.Error:
            # 无音轨时降级为纯视频输出
            (
                ffmpeg
                .output(video_stream, output_path,
                        vcodec="libx264", pix_fmt="yuv420p")
                .run(quiet=True, overwrite_output=True)
            )
