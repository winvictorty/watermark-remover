# watermark-remover

基于 OpenCV + EasyOCR + LaMa 的去水印工具，支持图片和视频，可处理文字、Logo、全图半透明等多种水印类型。

## 安装

```bash
pip install -r requirements.txt
```

> 视频处理需要系统安装 [FFmpeg](https://ffmpeg.org/download.html)。

## 使用

### 去除单个文件水印

```bash
python cli.py remove -i input.jpg -o output.jpg
```

自动检测水印类型并处理。也可以手动指定：

```bash
# 指定水印类型为文字
python cli.py remove -i input.jpg -o output.jpg --type text

# 指定 Logo 区域（x1,y1,x2,y2）
python cli.py remove -i input.jpg -o output.jpg --type logo --region 10,10,200,80

# 处理视频
python cli.py remove -i input.mp4 -o output.mp4
```

### 批量处理目录

```bash
python cli.py batch -i ./input_dir -o ./output_dir
```

### 仅生成水印掩码（调试用）

```bash
python cli.py mask -i input.jpg -o mask.png --type text
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--type` | `auto` | 水印类型：`auto` / `text` / `logo` / `pattern` |
| `--method` | `auto` | 修复方法：`auto` / `cv` / `lama` / `fft` |
| `--region` | — | 手动指定 Logo 区域，格式 `x1,y1,x2,y2` |
| `--confidence` | `0.5` | 文字检测置信度阈值 |
| `--dilation` | `5` | 掩码膨胀像素数，越大覆盖范围越广 |
| `--workers` | `2` | 视频并行处理线程数 |

## 修复方法选择

- `cv`：OpenCV 传统修复，速度快，适合简单文字水印
- `lama`：深度学习修复（LaMa），效果好，适合复杂背景
- `fft`：频域滤波，专门针对全图重复半透明水印
- `auto`：根据水印类型自动选择（text → lama，logo → lama，pattern → fft）
