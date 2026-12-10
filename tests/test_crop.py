"""
Tests for the hand-centred crop (src/data/crop.py).
"""
import numpy as np

from src.data.crop import (
    HAMER_ASPECT,
    crop_image,
    from_crop_coords,
    hand_crop_box,
    to_crop_coords,
    visible_fraction,
)

JOINTS = np.array([[300.0, 200.0], [340.0, 260.0], [320.0, 230.0]])  # box 40 x 60 px


def test_box_is_centred_and_scaled():
    cx, cy, side = hand_crop_box(JOINTS, True, (480, 640), scale=2.0)
    assert (cx, cy) == (320.0, 230.0)
    # 60 px high, 40 px wide: the height wins (40 / 0.75 = 53.3 < 60) -> 2 x 60
    assert np.isclose(side, 120.0)


def test_wide_hand_uses_hamer_aspect_ratio():
    wide = np.array([[100.0, 100.0], [190.0, 130.0]])  # 90 x 30 px
    side = hand_crop_box(wide, True, (480, 640), scale=1.0)[2]
    assert np.isclose(side, 90.0 / HAMER_ASPECT)


def test_no_hand_gives_centred_square():
    box = hand_crop_box(-np.ones((21, 2)), False, (480, 640))
    assert np.allclose(box, [320.0, 240.0, 480.0])


def test_visible_fraction():
    assert visible_fraction(JOINTS, (480, 640)) == 1.0
    below = JOINTS + [0.0, 400.0]                     # y = 600-660: under a 480-pixel image
    assert visible_fraction(below, (480, 640)) == 0.0
    half = np.array([[10.0, 10.0], [700.0, 10.0]])    # one inside, one beyond the right border
    assert visible_fraction(half, (480, 640)) == 0.5


def test_points_round_trip_and_land_in_crop():
    box = hand_crop_box(JOINTS, True, (480, 640), scale=2.0)
    inside = to_crop_coords(JOINTS, box, 256)
    assert np.allclose(from_crop_coords(inside, box, 256), JOINTS, atol=1e-3)
    assert np.allclose(inside[2], [128.0, 128.0])     # the box centre goes to the crop centre
    assert (inside >= 0).all() and (inside <= 256).all()


def test_crop_image_moves_pixels_with_the_points():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[226:235, 316:325] = 255                      # white square around (320, 230)
    box = hand_crop_box(JOINTS, True, (480, 640), scale=2.0)
    crop = crop_image(img, box, 256)
    assert crop.shape == (256, 256, 3) and crop.dtype == np.uint8
    assert crop[128, 128].min() > 200                # still white at the crop centre
    assert crop[10, 10].max() == 0
