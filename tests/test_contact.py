"""
Tests for the active-object logic (src/utils/contact.py), no real data needed.
"""
import numpy as np
import pytest

from src.utils.contact import (
    NO_OBJECT,
    ObjectSurface,
    active_lookup,
    contact_statistics,
    select_active_object,
)
from src.utils.objects import is_valid_pose, transform_points_np


def sphere_surface(radius=50.0, n=20000, seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return radius * p / np.linalg.norm(p, axis=1, keepdims=True)


def test_distance_to_object_surface():
    surface = ObjectSurface(sphere_surface())
    identity = np.hstack([np.eye(3), np.zeros((3, 1))])
    assert surface.distance(np.array([[0, 0, 60.0]]), identity) == pytest.approx(10.0, abs=1.5)
    assert surface.distance(np.array([[0, 0, 60.0], [0, 0, 52.0]]), identity) == pytest.approx(2.0, abs=1.5)


def test_distance_uses_object_pose():
    """Object moved and rotated by its pose: the distance must follow it."""
    surface = ObjectSurface(sphere_surface())
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])  # 90 deg around z
    pose = np.hstack([R, [[100.0], [0.0], [0.0]]])        # sphere centered at x = 100 mm
    assert surface.distance(np.array([[100.0, 0, 70.0]]), pose) == pytest.approx(20.0, abs=1.5)
    assert surface.distance(np.array([[0.0, 0, 0.0]]), pose) == pytest.approx(50.0, abs=1.5)


def test_select_active_object():
    ids = np.array([1, 5, 6])
    assert select_active_object(np.array([30.0, 2.0, 80.0]), ids, 5.0) == (5, 2.0)
    assert select_active_object(np.array([30.0, 9.0, 80.0]), ids, 5.0) == (NO_OBJECT, 9.0)


def test_select_active_object_skips_objects_without_pose():
    """nan = object without a pose in the frame: ignored; all nan -> no active object."""
    ids = np.array([1, 5, 6])
    assert select_active_object(np.array([np.nan, 3.0, 80.0]), ids, 5.0) == (5, 3.0)
    active, closest = select_active_object(np.array([np.nan, np.nan, np.nan]), ids, 5.0)
    assert active == NO_OBJECT and np.isnan(closest)


def test_is_valid_pose():
    assert is_valid_pose(np.hstack([np.eye(3), [[10.0], [0.0], [900.0]]]))
    assert not is_valid_pose(np.zeros((3, 4)))                      # DexYCB: pose not available
    assert not is_valid_pose(np.full((3, 4), np.nan))


def test_transform_points():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    pose = np.hstack([R, [[10.0], [0.0], [0.0]]])
    assert transform_points_np(np.array([[1.0, 0, 0]]), pose) == pytest.approx(np.array([[10.0, 1.0, 0.0]]))


def test_table_helpers():
    table = {
        "sequence": np.array(["s1", "s1", "s1"]),
        "frame": np.array([0, 1, 2]),
        "hand_valid": np.array([True, True, False]),
        "min_dist_mm": np.array([1.0, 8.0, np.nan], dtype=np.float32),
        "active_ycb_id": np.array([5, NO_OBJECT, NO_OBJECT]),
        "grasped_id": np.array([5, 5, 5]),
    }
    assert active_lookup(table) == {("s1", 0): 5, ("s1", 1): NO_OBJECT, ("s1", 2): NO_OBJECT}
    stats = contact_statistics(table, thresholds=(5.0,))
    assert stats["frames_with_hand"] == 2 and stats["frames_measured"] == 2
    assert stats["frames_with_active_object"] == 1
    assert stats["active_is_grasped_object"] == 1.0 and stats["share_active_5mm"] == 0.5
