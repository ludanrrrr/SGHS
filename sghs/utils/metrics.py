# metrics.py
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    if img.ndim == 2:
        img = img[:, :, None]
    img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    return img.unsqueeze(0)  # (1, C, H, W)


def psnr(img1: np.ndarray, img2: np.ndarray, max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio in dB.
    输入为 uint8 图像时会自动归一化到 [0,1]。
    """
    x = _to_tensor(img1).clamp(0, 1)
    y = _to_tensor(img2).clamp(0, 1)

    mse = F.mse_loss(x, y).item()
    if mse == 0:
        return 99.0
    return 10 * np.log10(max_val ** 2 / mse)


def ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    window_size: int = 11,
    channel: int = 3,
) -> float:
    """
    A simplified SSIM implementation for demonstration.

    这里只实现了一个非常基础的版本，用于指标展示，
    并不追求与现有库的完全数值一致。
    """
    x = _to_tensor(img1).clamp(0, 1)
    y = _to_tensor(img2).clamp(0, 1)

    # Gaussian-like window
    kernel = torch.ones(1, 1, window_size, window_size) / (window_size**2)
    kernel = kernel.to(x.device)

    mu_x = F.conv2d(x, kernel, padding=window_size // 2, groups=channel)
    mu_y = F.conv2d(y, kernel, padding=window_size // 2, groups=channel)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, kernel, padding=window_size // 2, groups=channel) - mu_x2
    sigma_y2 = F.conv2d(y * y, kernel, padding=window_size // 2, groups=channel) - mu_y2
    sigma_xy = F.conv2d(x * y, kernel, padding=window_size // 2, groups=channel) - mu_xy

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    )
    return ssim_map.mean().item()
