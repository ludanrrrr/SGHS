# data_preparation.py


from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np
from PIL import Image
from PIL.ImageOps import exif_transpose

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as transforms_v2

from procossing import preprocessing_test  # 你现有的 test 预处理函数


# ---------------- 工具函数 ----------------

def _ensure_rgb(image: Image.Image) -> Image.Image:
    image = exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask


# ---------------- 训练数据集 ----------------

class StitchingDataset(Dataset):
    
    def __init__(
        self,
        train_root: str,
        tokenizer,
        prompt: str = "<A>",
        resolution: Tuple[int, int] = (512, 1024),
        use_color_jitter: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(train_root)
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.use_color_jitter = use_color_jitter

        self.input1_root = self.root / "input1"
        self.input2_root = self.root / "input2"
        self.mask1_root = self.root / "mask1"
        self.mask2_root = self.root / "mask2"

        self.filenames = sorted([f for f in os.listdir(self.input1_root) if not f.startswith(".")])
        self.num_train_images = len(self.filenames)

        self.transform = transforms_v2.Compose(
            [
                transforms_v2.Resize(list(resolution)),
                transforms_v2.ToImageTensor(),
                transforms_v2.ConvertImageDtype(),
                transforms_v2.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return self.num_train_images

    def __getitem__(self, index: int) -> Dict[str, Any]:
        # 多次尝试避免坏样本，这一点继承自你的原始实现
        max_tries = 10
        for _ in range(max_tries):
            try:
                name = self.filenames[index % self.num_train_images]
                input1 = cv2.imread(str(self.input1_root / name))
                input2 = cv2.imread(str(self.input2_root / name))

                if input1 is None or input2 is None:
                    index = (index + 1) % self.num_train_images
                    continue

                # 随机选择其中一张作为“基准”
                base_img = np.random.choice([input1, input2])

                # 掩码随机选一个样本，保证存在
                mask_name = np.random.choice(self.filenames)
                m1 = cv2.imread(str(self.mask1_root / mask_name), cv2.IMREAD_GRAYSCALE)
                m2 = cv2.imread(str(self.mask2_root / mask_name), cv2.IMREAD_GRAYSCALE)
                if m1 is None or m2 is None:
                    index = (index + 1) % self.num_train_images
                    continue

                # 调整到与图片同尺寸并二值化
                m1 = cv2.resize(m1, (base_img.shape[1], base_img.shape[0]))
                m2 = cv2.resize(m2, (base_img.shape[1], base_img.shape[0]))
                m1 = _binary_mask(m1)
                m2 = _binary_mask(m2)

                # 下面这部分逻辑基本对应你原来的 warp + blend 流程，只做了适度整理
                emask1 = np.repeat(m1[:, :, None], 3, axis=2)
                emask2 = np.repeat(m2[:, :, None], 3, axis=2)

                warp1 = cv2.bitwise_and(base_img, emask1)
                warp2 = cv2.bitwise_and(base_img, emask2)

                # 计算 stitching mask 与右侧 blending mask
                black_mask = np.zeros_like(m1)
                kernel1 = np.ones((3, 3), np.float32)
                stitchmask = cv2.bitwise_or(m1, m2)
                stitchmask = cv2.bitwise_not(stitchmask)
                stitchmask = cv2.dilate(stitchmask, kernel1, iterations=1)

                rightmask = cv2.bitwise_not(m1)
                kernel2 = np.ones((10, 10), np.float32)
                rightmask = cv2.dilate(rightmask, kernel2, iterations=1)
                rightmask = cv2.GaussianBlur(rightmask, (15, 15), 0)

                inputmask = cv2.hconcat([black_mask, rightmask])

                # 重叠区域
                overlap = cv2.bitwise_and(m1, m2)
                roi = cv2.addWeighted(warp1, 0.5, warp2, 0.5, 0)
                warp2_overlap = cv2.bitwise_and(warp2, warp2, mask=m2)
                warp1_overlap = cv2.bitwise_and(warp1, warp1, mask=m1)

                img1_masked = warp1_overlap & cv2.bitwise_not(overlap)[:, :, None]
                merged = cv2.add(warp2_overlap, img1_masked, roi)

                leftmask = cv2.bitwise_or(stitchmask, m2)
                leftimg = cv2.inpaint(merged, stitchmask, 3, cv2.INPAINT_TELEA)
                leftright = cv2.bitwise_and(leftimg, leftimg, mask=leftmask)

                # 拼接左右图像：左为拼接结果，右为原 input
                leftright = cv2.hconcat([leftright, base_img])
                image = Image.fromarray(cv2.cvtColor(leftright, cv2.COLOR_BGR2RGB))
                image = _ensure_rgb(image)

                # weighting: 左半全 0，右半根据 rightmask
                weighting = Image.fromarray(inputmask)

                image, weighting = self.transform(image, weighting)
                weighting = weighting[0:1] < 0  # 与原实现保持一致

                mask = inputmask.astype(np.float32) / 255.0
                mask = mask[None, :, :]

                example: Dict[str, Any] = {}
                example["images"] = image
                example["weightings"] = weighting
                example["masks"] = torch.from_numpy(mask).float()
                example["conditioning_images"] = example["images"] * (example["masks"] < 0.5)

                example["prompt_ids"] = self.tokenizer(
                    self.prompt,
                    truncation=True,
                    padding="max_length",
                    max_length=self.tokenizer.model_max_length,
                    return_tensors="pt",
                ).input_ids

                return example

            except Exception:
                index = (index + 1) % self.num_train_images
                continue

        # 如果多次失败，返回一个最简单的 dummy 样本，避免 dataloader 崩溃
        dummy_img = Image.new("RGB", (1024, 512), (0, 0, 0))
        dummy_mask = Image.new("L", (1024, 512), 0)
        dummy_img, dummy_mask = self.transform(dummy_img, dummy_mask)
        example = {
            "images": dummy_img,
            "weightings": dummy_mask[0:1] < 0,
            "masks": torch.zeros((1, 512, 1024), dtype=torch.float32),
            "conditioning_images": dummy_img,
            "prompt_ids": self.tokenizer(
                self.prompt,
                truncati
