import os
import sys
from typing import Optional
import click
import cv2

sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import RemoveConfig, process_image, process_video
from src.mask.mask_generator import generate_mask_from_detections, generate_mask_from_region


def _parse_region(region_str: Optional[str]) -> Optional[tuple]:
    if region_str is None:
        return None
    parts = region_str.split(",")
    if len(parts) != 4:
        raise click.BadParameter("格式应为 x1,y1,x2,y2，例如 10,10,200,80")
    try:
        return tuple(int(p.strip()) for p in parts)
    except ValueError:
        raise click.BadParameter("坐标必须为整数")


def _is_video(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm")


@click.group()
def cli():
    """去水印工具 — 支持图片和视频，处理文字/Logo/全图半透明水印。"""


@cli.command()
@click.option("--input", "-i", "input_path", required=True, help="输入文件路径（图片或视频）")
@click.option("--output", "-o", "output_path", required=True, help="输出文件路径")
@click.option(
    "--type", "-t", "watermark_type",
    default="auto",
    type=click.Choice(["auto", "text", "logo", "pattern"]),
    show_default=True,
    help="水印类型",
)
@click.option(
    "--method", "-m",
    default="auto",
    type=click.Choice(["auto", "cv", "lama", "fft"]),
    show_default=True,
    help="修复方法（auto 按类型自动选择）",
)
@click.option("--region", "-r", default=None, help="手动指定 Logo 区域，格式: x1,y1,x2,y2")
@click.option("--confidence", default=0.5, show_default=True, help="文字检测置信度阈值")
@click.option("--dilation", default=5, show_default=True, help="掩码膨胀像素数")
@click.option("--workers", default=2, show_default=True, help="视频并行处理线程数")
def remove(input_path, output_path, watermark_type, method, region, confidence, dilation, workers):
    """去除单个文件的水印。"""
    region_tuple = _parse_region(region)
    config = RemoveConfig(
        watermark_type=watermark_type,
        method=method,
        region=region_tuple,
        confidence_threshold=confidence,
        dilation_px=dilation,
        workers=workers,
    )

    if _is_video(input_path):
        click.echo(f"处理视频: {input_path}")
        result = process_video(input_path, output_path, config)
    else:
        click.echo(f"处理图片: {input_path}")
        result = process_image(input_path, output_path, config)

    if result["ok"]:
        click.echo(click.style(f"完成: {result['msg']}", fg="green"))
    else:
        click.echo(click.style(f"失败: {result['msg']}", fg="red"), err=True)
        sys.exit(1)


@cli.command()
@click.option("--input-dir", "-i", required=True, help="输入目录")
@click.option("--output-dir", "-o", required=True, help="输出目录")
@click.option(
    "--type", "-t", "watermark_type",
    default="auto",
    type=click.Choice(["auto", "text", "logo", "pattern"]),
    show_default=True,
)
@click.option("--method", "-m", default="auto", type=click.Choice(["auto", "cv", "lama", "fft"]))
@click.option("--region", "-r", default=None, help="手动指定 Logo 区域，格式: x1,y1,x2,y2")
@click.option("--confidence", default=0.5, show_default=True)
@click.option("--dilation", default=5, show_default=True)
@click.option("--workers", default=2, show_default=True)
def batch(input_dir, output_dir, watermark_type, method, region, confidence, dilation, workers):
    """批量处理目录中的所有图片/视频。"""
    os.makedirs(output_dir, exist_ok=True)
    region_tuple = _parse_region(region)
    config = RemoveConfig(
        watermark_type=watermark_type,
        method=method,
        region=region_tuple,
        confidence_threshold=confidence,
        dilation_px=dilation,
        workers=workers,
    )

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp",
                      ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
    files = [
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in supported_exts
    ]

    if not files:
        click.echo("目录中没有找到支持的文件")
        return

    success, failed = 0, 0
    for filename in files:
        in_path = os.path.join(input_dir, filename)
        out_path = os.path.join(output_dir, filename)
        click.echo(f"处理: {filename}")

        if _is_video(in_path):
            result = process_video(in_path, out_path, config)
        else:
            result = process_image(in_path, out_path, config)

        if result["ok"]:
            success += 1
        else:
            failed += 1
            click.echo(click.style(f"  失败: {result['msg']}", fg="red"), err=True)

    click.echo(click.style(f"\n完成: {success} 成功, {failed} 失败", fg="green" if failed == 0 else "yellow"))


@cli.command()
@click.option("--input", "-i", "input_path", required=True, help="输入图片路径")
@click.option("--output", "-o", "output_path", required=True, help="输出掩码路径（PNG）")
@click.option(
    "--type", "-t", "watermark_type",
    default="text",
    type=click.Choice(["text", "logo", "pattern"]),
    show_default=True,
)
@click.option("--region", "-r", default=None, help="手动指定 Logo 区域，格式: x1,y1,x2,y2")
@click.option("--confidence", default=0.5, show_default=True)
@click.option("--dilation", default=5, show_default=True)
def mask(input_path, output_path, watermark_type, region, confidence, dilation):
    """仅生成水印掩码（调试用）。"""
    image = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if image is None:
        click.echo(click.style(f"无法读取图片: {input_path}", fg="red"), err=True)
        sys.exit(1)

    region_tuple = _parse_region(region)

    if watermark_type == "text":
        from src.detector.text_detector import detect_text
        detections = detect_text(image, confidence)
        if not detections:
            click.echo("未检测到文字水印")
            return
        mask_img = generate_mask_from_detections(image.shape, detections, dilation)
        click.echo(f"检测到 {len(detections)} 个文字区域")

    elif watermark_type == "logo":
        from src.detector.logo_detector import detect_logo
        logo_region = detect_logo(image, region=region_tuple)
        if logo_region is None:
            click.echo("未检测到 Logo 区域，请使用 --region 手动指定")
            return
        mask_img = generate_mask_from_region(image.shape, logo_region, dilation)
        click.echo(f"Logo 区域: {logo_region}")

    else:  # pattern
        from src.detector.pattern_detector import detect_pattern_frequencies
        peaks = detect_pattern_frequencies(image)
        if not peaks:
            click.echo("未检测到重复水印频率")
            return
        # pattern 类型在频域处理，这里生成一个可视化的频域峰值图
        import numpy as np
        h, w = image.shape[:2]
        mask_img = np.zeros((h, w), dtype=np.uint8)
        for py, px in peaks:
            if 0 <= py < h and 0 <= px < w:
                mask_img[py, px] = 255
        click.echo(f"检测到 {len(peaks)} 个频域峰值")

    cv2.imwrite(output_path, mask_img)
    click.echo(click.style(f"掩码已保存到: {output_path}", fg="green"))


if __name__ == "__main__":
    cli()
