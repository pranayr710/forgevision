"""Calibration against a synthetic camera whose intrinsics are known exactly."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from calibration.calibrate import (
    Calibration, board_points, calibrate_images, calibrate_points, scale_from_gauge, undistort)

SIZE = (1280, 800)
K_TRUE = np.array([[1450.0, 0, 652.3], [0, 1452.5, 397.8], [0, 0, 1]])
D_TRUE = np.array([-0.21, 0.09, 0.0004, -0.0003, 0.0])
COLS, ROWS, SQ = 9, 6, 5.0


def poses(n=14, seed=3):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        r = rng.uniform(-0.45, 0.45, 3)
        t = np.array([rng.uniform(-25, 5), rng.uniform(-18, 2), rng.uniform(95, 140)])
        yield r, t


def test_recovers_known_intrinsics_from_noisy_corners():
    objp = board_points(COLS, ROWS, SQ)
    rng = np.random.default_rng(0)
    obj, img = [], []
    for r, t in poses():
        p, _ = cv2.projectPoints(objp, r, t, K_TRUE, D_TRUE)
        obj.append(objp)
        img.append((p + rng.normal(0, 0.1, p.shape)).astype(np.float32))  # 0.1 px corner noise
    cal = calibrate_points(obj, img, SIZE)
    K = cal.camera_matrix
    assert abs(K[0, 0] / K_TRUE[0, 0] - 1) < 0.005
    assert abs(K[1, 1] / K_TRUE[1, 1] - 1) < 0.005
    assert abs(K[0, 2] - K_TRUE[0, 2]) < 3 and abs(K[1, 2] - K_TRUE[1, 2]) < 3
    assert abs(cal.dist_coeffs.ravel()[0] - D_TRUE[0]) < 0.02
    # per-axis noise 0.1 px -> 2-D RMS 0.1 * sqrt(2), a little less after the fit
    assert cal.rms_px == pytest.approx(0.1 * np.sqrt(2), abs=0.015)


def render_board(r, t, K, square_px=40):
    """Render the checkerboard seen from pose (r, t) through a pinhole camera."""
    cols, rows = COLS + 1, ROWS + 1
    board = np.full(((rows + 2) * square_px, (cols + 2) * square_px), 255, np.uint8)
    for j in range(rows):
        for i in range(cols):
            if (i + j) % 2 == 0:
                y, x = (j + 1) * square_px, (i + 1) * square_px
                board[y:y + square_px, x:x + square_px] = 0
    # board pixel (u, v) -> board plane mm, inner corner (0,0) at square (1,1)+1
    to_mm = np.array([[SQ / square_px, 0, -2 * SQ], [0, SQ / square_px, -2 * SQ], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.asarray(r, float))
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ to_mm
    return cv2.warpPerspective(board, H, SIZE, flags=cv2.INTER_AREA, borderValue=255)


def test_end_to_end_on_rendered_images(tmp_path):
    paths = []
    for k, (r, t) in enumerate(poses(10, seed=5)):
        img = render_board(r * 0.6, t, K_TRUE)
        p = tmp_path / f"b{k}.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))
    cal = calibrate_images(paths, COLS, ROWS, SQ)
    assert cal.views_used >= 8
    assert cal.rms_px < 0.3
    assert abs(cal.camera_matrix[0, 0] / K_TRUE[0, 0] - 1) < 0.02

    out = tmp_path / "camera.yaml"
    cal.save(out)
    back = Calibration.load(out)
    np.testing.assert_allclose(back.camera_matrix, cal.camera_matrix)
    assert back.image_size == SIZE


def test_undistort_straightens_a_line():
    # a straight line, distorted by D_TRUE, comes back straight
    xs = np.linspace(-0.4, 0.4, 41)
    pts = np.stack([xs, np.full_like(xs, 0.25), np.ones_like(xs)], 1)
    d, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K_TRUE, D_TRUE)
    und = cv2.undistortPoints(d, K_TRUE, D_TRUE, P=K_TRUE).reshape(-1, 2)
    bent = d.reshape(-1, 2)
    assert np.ptp(bent[:, 1]) > 5             # visibly curved before
    assert np.ptp(und[:, 1]) < 0.01            # straight after
    img = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    cal = Calibration(K_TRUE, D_TRUE.reshape(1, -1), SIZE, 0.0, [], 0)
    assert undistort(img, cal).shape == img.shape


def test_too_few_views_and_gauge_scale():
    with pytest.raises(ValueError):
        calibrate_points([board_points(COLS, ROWS, SQ)] * 2, [np.zeros((54, 1, 2), np.float32)] * 2, SIZE)
    assert scale_from_gauge(673.9, 47.0) == pytest.approx(0.069743, rel=1e-4)
    with pytest.raises(ValueError):
        scale_from_gauge(0, 47.0)
