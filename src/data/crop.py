"""
Hand-centred crop of a DexYCB frame: the input image of HaMeR.

Same recipe as the official HaMeR code (github.com/geopavlakos/hamer, ViTDetDataset):
1. tight box around the 2D hand joints, enlarged by `scale` (2.0 in the HaMeR demo);
2. the box is adapted to the 192:256 (width:height) aspect ratio of the HaMeR input and
   the longer side is kept, so the crop is a square of side `side` pixels;
3. the square is resized to size x size (256 x 256); the HaMeR model itself keeps only the
   central 192 columns (256 x 192) before the ViT backbone.

The crop is described by box = (cx, cy, side) in pixels of the full image, enough to map
points between the full image and the crop (to_crop_coords / from_crop_coords).
Frames without an annotated hand (joints_2d = -1) get a centred square of the image height.

DexYCB annotates the hand in 3D once per scene and projects it into all 8 cameras, so in
some views the hand is outside the image (joints_2d beyond the borders) although
hand_valid is True: visible_fraction() measures how much of the hand the camera sees.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

HAMER_ASPECT = 192 / 256  # width / height of the HaMeR input


def hand_crop_box(
    joints_2d: np.ndarray,
    hand_valid: bool,
    image_hw: tuple[int, int],
    scale: float = 2.0,
) -> np.ndarray:
    """Square crop around the hand: (cx, cy, side) in pixels of the full image, float32."""
    h, w = image_hw
    if not hand_valid:
        return np.array([w / 2, h / 2, min(h, w)], dtype=np.float32)
    lo, hi = joints_2d.min(axis=0), joints_2d.max(axis=0)
    cx, cy = (lo + hi) / 2
    box_w, box_h = hi - lo
    side = scale * max(box_h, box_w / HAMER_ASPECT)
    return np.array([cx, cy, max(side, 1.0)], dtype=np.float32)


def jitter_crop_box(box: np.ndarray, scale_factor: float = 0.3, trans_factor: float = 0.02) -> np.ndarray:
    """
    Training augmentation of the hand crop, as in the official HaMeR training (SCALE_FACTOR 0.3,
    TRANS_FACTOR 0.02 in hamer/configs): the side is multiplied by 1 + scale_factor * r and the
    centre moved by trans_factor * side * r, with r ~ N(0, 1) clipped to [-1, 1].
    Only the crop changes: joints, vertices and the camera stay in full-image / camera coordinates
    and crop_box is returned with the jittered values, so every label stays consistent.
    (No rotation: HaMeR also rotates the crop, but our crop-to-camera conversion assumes an
    axis-aligned crop.) Uses the torch RNG, which DataLoader seeds differently in every worker.
    """
    r = torch.randn(3).clamp(-1.0, 1.0).numpy()
    cx, cy, side = (float(v) for v in box)
    return np.array([cx + r[0] * trans_factor * side, cy + r[1] * trans_factor * side,
                     max(side * (1.0 + r[2] * scale_factor), 1.0)], dtype=np.float32)


def visible_fraction(joints_2d: np.ndarray, image_hw: tuple[int, int]) -> float:
    """Fraction of the 21 joints that fall inside the image (0 = hand out of view)."""
    h, w = image_hw
    x, y = joints_2d[:, 0], joints_2d[:, 1]
    return float(np.mean((x >= 0) & (x < w) & (y >= 0) & (y < h)))


def crop_affine(box: np.ndarray, size: int) -> np.ndarray:
    """2x3 affine matrix: full-image pixel -> crop pixel."""
    cx, cy, side = (float(v) for v in box)
    s = size / side
    return np.array([[s, 0.0, size / 2 - s * cx],
                     [0.0, s, size / 2 - s * cy]], dtype=np.float32)


def crop_image(rgb: np.ndarray, box: np.ndarray, size: int = 256) -> np.ndarray:
    """Crop (and resize) the box from the image; outside the image the crop is black."""
    return cv2.warpAffine(rgb, crop_affine(box, size), (size, size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_crop_coords(points: np.ndarray, box: np.ndarray, size: int = 256) -> np.ndarray:
    """(N, 2) full-image pixels -> crop pixels."""
    A = crop_affine(box, size)
    return points @ A[:, :2].T + A[:, 2]


def from_crop_coords(points: np.ndarray, box: np.ndarray, size: int = 256) -> np.ndarray:
    """(N, 2) crop pixels -> full-image pixels."""
    cx, cy, side = (float(v) for v in box)
    return (points - size / 2) * (side / size) + np.array([cx, cy])
