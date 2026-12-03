"""Camera calibration from checkerboard images, and undistortion.

    python -m calibration.calibrate calib/*.png --board 9x6 --square-mm 5 \\
        --out calibration/camera.yaml
    python -m calibration.calibrate --undistort frame.bmp --camera calibration/camera.yaml \\
        -o frame_undistorted.png

``--board`` counts INNER corners (columns x rows). ``camera.yaml`` is written
with OpenCV's FileStorage, so the C++ side can read it with cv::FileStorage.

What calibration gives the metrology engine: the camera matrix and lens
distortion, so straight edges are straight before the calipers fit lines to
them, and the RMS reprojection error, which says how far to trust it. What it
does not give: mm per pixel at the part. That depends on the working distance
and is set from a gauge block of known length imaged on the back-light, see
``scale_from_gauge``.
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Calibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]          # (width, height)
    rms_px: float                        # RMS reprojection error
    per_view_px: list[float]
    views_used: int

    def save(self, path: str | Path) -> None:
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
        fs.write("image_width", self.image_size[0])
        fs.write("image_height", self.image_size[1])
        fs.write("camera_matrix", self.camera_matrix)
        fs.write("dist_coeffs", self.dist_coeffs)
        fs.write("rms_reprojection_px", self.rms_px)
        fs.write("views_used", self.views_used)
        fs.release()

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise FileNotFoundError(path)
        c = cls(fs.getNode("camera_matrix").mat(), fs.getNode("dist_coeffs").mat(),
                (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())),
                fs.getNode("rms_reprojection_px").real(), [],
                int(fs.getNode("views_used").real()))
        fs.release()
        return c


def board_points(cols: int, rows: int, square: float) -> np.ndarray:
    """Inner-corner coordinates on the board plane (z = 0), in square units."""
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return g


def find_corners(gray: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    ok, corners = cv2.findChessboardCorners(
        gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))


def calibrate_points(object_points: list[np.ndarray], image_points: list[np.ndarray],
                     image_size: tuple[int, int]) -> Calibration:
    """Zhang calibration from corresponding board/image points (>= 3 views)."""
    if len(image_points) < 3:
        raise ValueError(f"need at least 3 views with the board found, got {len(image_points)}")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None)
    per_view = []
    for op, ip, r, t in zip(object_points, image_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=-1)))))
    return Calibration(K, dist, image_size, float(rms), per_view, len(image_points))


def calibrate_images(paths: list[str], cols: int, rows: int, square: float) -> Calibration:
    objp = board_points(cols, rows, square)
    obj, img, size = [], [], None
    for p in paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"skip {p}: unreadable")
            continue
        size = (gray.shape[1], gray.shape[0])
        c = find_corners(gray, cols, rows)
        if c is None:
            print(f"skip {p}: board not found")
            continue
        obj.append(objp)
        img.append(c)
    if size is None:
        raise ValueError("no readable images")
    return calibrate_points(obj, img, size)


def undistort(image: np.ndarray, cal: Calibration) -> np.ndarray:
    return cv2.undistort(image, cal.camera_matrix, cal.dist_coeffs)


def scale_from_gauge(measured_px: float, gauge_mm: float) -> float:
    """mm per pixel from a gauge block of known length measured by the caliper."""
    if measured_px <= 0:
        raise ValueError("gauge not measured")
    return gauge_mm / measured_px


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="*", help="checkerboard images (globs allowed)")
    ap.add_argument("--board", default="9x6", help="inner corners, COLSxROWS")
    ap.add_argument("--square-mm", type=float, default=1.0)
    ap.add_argument("--out", default="calibration/camera.yaml")
    ap.add_argument("--undistort", help="image to undistort with --camera")
    ap.add_argument("--camera", help="camera.yaml from a previous run")
    ap.add_argument("-o", "--output", help="where to write the undistorted image")
    a = ap.parse_args(argv)

    if a.undistort:
        cal = Calibration.load(a.camera or a.out)
        img = cv2.imread(a.undistort, cv2.IMREAD_UNCHANGED)
        out = a.output or str(Path(a.undistort).with_suffix(".undistorted.png"))
        cv2.imwrite(out, undistort(img, cal))
        print(f"-> {out}")
        return 0

    cols, rows = (int(v) for v in a.board.lower().split("x"))
    paths = sorted(p for g in a.images for p in glob.glob(g))
    cal = calibrate_images(paths, cols, rows, a.square_mm)
    cal.save(a.out)
    K = cal.camera_matrix
    print(f"{cal.views_used} views, RMS reprojection {cal.rms_px:.3f} px, "
          f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} -> {a.out}")
    worst = sorted(zip(cal.per_view_px, paths), reverse=True)[:3]
    for err, p in worst:
        print(f"  worst view {p}: {err:.3f} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
