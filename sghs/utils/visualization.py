# visualization.py
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image


def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, np.ndarray):
        if img.ndim == 3 and img.shape[2] == 3:
            return Image.fromarray(img[:, :, ::-1])  # BGR->RGB
        return Image.fromarray(img)
    raise TypeError("Unsupported image type")


def save_triplet(
    left,
    right,
    result,
    save_path: str,
    titles: List[str] = None,
):
    """
    把 左图 / 右图 / 拼接结果 横向拼接保存，方便放在论文或 README 里展示。

    Args:
        left, right, result: 图像（PIL 或 numpy）
        save_path: 输出路径
        titles: 目前没在图像上画标题，只是保留参数接口
    """
    left = _to_pil(left)
    right = _to_pil(right)
    result = _to_pil(result)

    h = max(left.height, right.height, result.height)
    w = left.width + right.width + result.width

    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for img in [left, right, result]:
        canvas.paste(img.resize((img.width, h)), (x, 0))
        x += img.width

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)
