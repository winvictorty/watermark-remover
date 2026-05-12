import numpy as np
from PIL import Image


def inpaint_lama(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    使用 simple-lama-inpainting 进行大区域修复（Logo/图标水印）。
    首次调用会自动下载模型权重（~200MB）到 ~/.cache/。
    image: BGR uint8，mask: uint8（255=需修复）。
    """
    from simple_lama_inpainting import SimpleLama

    lama = SimpleLama()

    # simple-lama 接受 PIL Image（RGB）
    img_rgb = Image.fromarray(image[:, :, ::-1])
    mask_pil = Image.fromarray(mask)

    result_pil = lama(img_rgb, mask_pil)
    result = np.array(result_pil)[:, :, ::-1]  # RGB → BGR
    return result
