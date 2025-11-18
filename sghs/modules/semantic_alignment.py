# semantic_alignment.py

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class HomographyResult:
    H: np.ndarray                        # 3x3 homography
    inliers: int                         # number of inlier matches
    matches_img: Optional[np.ndarray]    # 可视化匹配图，可为 None
    warped: Optional[np.ndarray]         # 根据 H warp 后的图像，可为 None


class SemanticAlignment:
    """
    Feature-based semantic alignment.

    当前实现采用 ORB + RANSAC 求单应矩阵：
      - detect_and_match() : 提取 & 匹配特征点
      - estimate_homography() : 用 RANSAC 求 H
      - warp_image() : 根据 H 将右图对齐到左图

    你可以在此基础上加入语义分割 / CCL 等更复杂的对齐逻辑。
    """

    def __init__(
        self,
        n_features: int = 2000,
        good_match_ratio: float = 0.7,
        ransac_thresh: float = 3.0,
    ) -> None:
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.good_match_ratio = good_match_ratio
        self.ransac_thresh = ransac_thresh

    # ---------- 特征匹配 ----------

    def detect_and_match(
        self,
        img_ref: np.ndarray,
        img_tgt: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        提取 ORB 特征并进行 KNN 匹配。

        Args:
            img_ref: 参考图像 (H, W, 3) BGR
            img_tgt: 待对齐图像 (H, W, 3) BGR

        Returns:
            pts_ref, pts_tgt: 匹配的点对 (N, 2)
            good_matches: OpenCV DMatch 列表
        """
        gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
        gray_tgt = cv2.cvtColor(img_tgt, cv2.COLOR_BGR2GRAY)

        kp1, des1 = self.orb.detectAndCompute(gray_ref, None)
        kp2, des2 = self.orb.detectAndCompute(gray_tgt, None)

        if des1 is None or des2 is None:
            raise RuntimeError("Feature extraction failed, descriptors are None.")

        matches = self.bf.knnMatch(des1, des2, k=2)

        good_matches = []
        pts_ref = []
        pts_tgt = []
        for m, n in matches:
            if m.distance < self.good_match_ratio * n.distance:
                good_matches.append(m)
                pts_ref.append(kp1[m.queryIdx].pt)
                pts_tgt.append(kp2[m.trainIdx].pt)

        if len(good_matches) < 4:
            raise RuntimeError(f"Not enough good matches: {len(good_matches)}")

        pts_ref = np.float32(pts_ref)
        pts_tgt = np.float32(pts_tgt)
        return pts_ref, pts_tgt, good_matches

    # ---------- H 估计与warp ----------

    def estimate_homography(
        self,
        img_ref: np.ndarray,
        img_tgt: np.ndarray,
    ) -> HomographyResult:
        """
        从两张图像估计单应矩阵 H，并返回匹配可视化与warp结果。

        Returns:
            HomographyResult
        """
        pts_ref, pts_tgt, good_matches = self.detect_and_match(img_ref, img_tgt)

        H, mask = cv2.findHomography(
            pts_tgt, pts_ref, cv2.RANSAC, self.ransac_thresh
        )
        if H is None:
            raise RuntimeError("cv2.findHomography failed.")

        inliers = int(mask.sum()) if mask is not None else len(good_matches)

        # 匹配可视化图
        matches_img = cv2.drawMatches(
            img_ref, [], img_tgt, [], good_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # warp 右图到左图视角
        h, w = img_ref.shape[:2]
        warped = cv2.warpPerspective(img_tgt, H, (w, h))

        return HomographyResult(H=H, inliers=inliers, matches_img=matches_img, warped=warped)

    @staticmethod
    def warp_image(image: np.ndarray, H: np.ndarray, dsize: Tuple[int, int]) -> np.ndarray:
        """
        仅根据给定 H 对任意图像做透视变换。
        """
        return cv2.warpPerspective(image, H, dsize)
