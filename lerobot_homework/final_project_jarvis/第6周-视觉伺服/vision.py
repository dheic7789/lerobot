# -*- coding: utf-8 -*-
"""相机 / 标定板 / ArUco 的公共工具（第 6 周）

- 打开摄像头（Windows 下优先用 DSHOW，打开更稳）
- 相机内参、手眼矩阵的存取（JSON，方便直接贴进报告）
- 棋盘格角点检测（优先用 findChessboardCornersSB，失败退回经典方法）
- ArUco 码检测与位姿解算（solvePnP）
- 画面叠加显示的绘图函数
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CALIB_DIR = ROOT / "calib"
PATTERN_DIR = ROOT / "patterns"

CHECKERBOARD = (9, 6)          # 内角点数量 (列, 行)
CHECKERBOARD_SQUARE = 0.025    # 单个方格边长 25 mm
ARUCO_DICT = "DICT_4X4_50"
ARUCO_SIZE = 0.05              # ArUco 码外框边长 50 mm


# ---------------------------------------------------------------------------
# 摄像头
# ---------------------------------------------------------------------------
def open_camera(index: int = 0, width: int = 1280, height: int = 720):
    """打开摄像头并尽量设置分辨率，返回 cv2.VideoCapture。"""
    def try_open(candidate: int):
        if os.name == "nt":
            cap_local = cv2.VideoCapture(candidate, cv2.CAP_DSHOW)
            if not cap_local.isOpened():
                cap_local.release()
                cap_local = cv2.VideoCapture(candidate, cv2.CAP_MSMF)
        else:
            cap_local = cv2.VideoCapture(candidate)
        if not cap_local.isOpened():
            cap_local.release()
            cap_local = cv2.VideoCapture(candidate)
        return cap_local

    cap = try_open(index)
    if not cap.isOpened():
        # 新电脑上相机编号会变：自动扫 0~5
        cap.release()
        for candidate in range(6):
            if candidate == index:
                continue
            cap = try_open(candidate)
            if cap.isOpened():
                print(f"摄像头 {index} 打不开，已自动改用编号 {candidate}")
                break
            cap.release()
    if not cap.isOpened():
        raise RuntimeError(
            "一个摄像头都打不开。先用 python list_cameras.py 看有哪些可用编号，"
            "并确认没有被别的程序占用。")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(5):  # 丢掉前几帧，等自动曝光稳定
        cap.read()
    return cap


def imwrite(path, image) -> bool:
    """存图。路径里有中文时 OpenCV 自带的 imwrite 在 Windows 上会失败，所以自己来。"""
    path = Path(path)
    suffix = path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        return False
    with open(path, "wb") as handle:
        handle.write(buffer.tobytes())
    return True


def imread(path, flags=cv2.IMREAD_COLOR):
    """读图，同样避开中文路径的问题。"""
    try:
        with open(Path(path), "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)


# ---------------------------------------------------------------------------
# 内参 / 外参存取
# ---------------------------------------------------------------------------
def save_intrinsics(path, camera_matrix, dist_coeffs, image_size, extra=None) -> None:
    payload = {
        "camera_matrix": np.asarray(camera_matrix, dtype=float).tolist(),
        "distortion": np.asarray(dist_coeffs, dtype=float).ravel().tolist(),
        "image_size": [int(image_size[0]), int(image_size[1])],
    }
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_intrinsics(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "camera_matrix": np.asarray(data["camera_matrix"], dtype=float).reshape(3, 3),
        "distortion": np.asarray(data["distortion"], dtype=float).ravel(),
        "image_size": tuple(int(v) for v in data["image_size"]),
        "raw": data,
    }


def save_matrix(path, matrix, extra=None) -> None:
    payload = {"matrix": np.asarray(matrix, dtype=float).reshape(4, 4).tolist()}
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_matrix(path) -> np.ndarray:
    return np.asarray(json.loads(Path(path).read_text(encoding="utf-8"))["matrix"],
                      dtype=float).reshape(4, 4)


# ---------------------------------------------------------------------------
# 棋盘格
# ---------------------------------------------------------------------------
def checkerboard_object_points(pattern=CHECKERBOARD, square=CHECKERBOARD_SQUARE) -> np.ndarray:
    """棋盘格内角点在标定板坐标系下的三维坐标（z=0，单位米）。"""
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return obj * float(square)


def find_checkerboard(gray, pattern=CHECKERBOARD, fast: bool = False):
    """返回角点 (N,1,2) 或 None。

    ``fast=True`` 时只做一次快速检测，用来"扫描规格"；正常标定用默认的
    高精度模式（EXHAUSTIVE + ACCURACY），失败再退回经典方法。
    """
    cols, rows = int(pattern[0]), int(pattern[1])
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = 0
        if not fast:
            for name in ("CALIB_CB_EXHAUSTIVE", "CALIB_CB_ACCURACY", "CALIB_CB_NORMALIZE_IMAGE"):
                flags |= getattr(cv2, name, 0)
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if ok:
            return corners.astype(np.float32)
    if fast:
        return None
    flags = getattr(cv2, "CALIB_CB_ADAPTIVE_THRESH", 0) | getattr(cv2, "CALIB_CB_FAST_CHECK", 0)
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags=flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.astype(np.float32)


def checkerboard_pose(corners, camera_matrix, dist_coeffs,
                      pattern=CHECKERBOARD, square=CHECKERBOARD_SQUARE):
    """用 solvePnP 求标定板在相机系下的位姿，返回 (rvec, tvec, T_cm)。"""
    obj = checkerboard_object_points(pattern, square)
    img = corners.reshape(-1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, None
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.ravel()
    return rvec, tvec, transform


# ---------------------------------------------------------------------------
# ArUco
# ---------------------------------------------------------------------------
class ArucoDetector:
    """ArUco 检测 + 单码位姿估计。"""

    def __init__(self, dict_name: str = ARUCO_DICT, size: float = ARUCO_SIZE):
        self.dict_name = dict_name
        self.size = float(size)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", 0)
        # dict_name="AUTO" 时把常见字典都试一遍：课上发的码不一定是 4x4_50
        names = ([dict_name] if dict_name != "AUTO" else
                 ["DICT_4X4_50", "DICT_5X5_50", "DICT_6X6_50", "DICT_7X7_50",
                  "DICT_ARUCO_ORIGINAL", "DICT_4X4_100", "DICT_5X5_100"])
        self.detectors = []
        for name in names:
            if not hasattr(cv2.aruco, name):
                continue
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
            self.detectors.append((name, cv2.aruco.ArucoDetector(dictionary, params)))
        self.dictionary = self.detectors[0][1]
        self.detector = self.dictionary
        self.last_dict = None

    def detect(self, frame_bgr):
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        best_corners, best_ids, best_name = [], [], None
        for name, detector in self.detectors:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is None or len(corners) == 0:
                continue
            if len(corners) > len(best_corners):
                best_corners, best_ids, best_name = corners, ids, name
        self.last_dict = best_name
        if not best_corners:
            return [], []
        return ([c.reshape(4, 2).astype(np.float32) for c in best_corners],
                best_ids.ravel().tolist())

    def object_points(self) -> np.ndarray:
        """码本身坐标系下四个角点（左上、右上、右下、左下），z=0，单位米。"""
        half = self.size / 2.0
        return np.array([[-half, half, 0], [half, half, 0],
                         [half, -half, 0], [-half, -half, 0]], dtype=np.float64)

    def pose(self, corners, camera_matrix, dist_coeffs):
        """返回 (rvec, tvec, T_cm)：码在相机系下的位姿。"""
        ok, rvec, tvec = cv2.solvePnP(self.object_points(), corners.reshape(4, 1, 2).astype(np.float64),
                                      camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, None, None
        rotation, _ = cv2.Rodrigues(rvec)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = tvec.ravel()
        return rvec, tvec, transform

    def corners_camera(self, corners, camera_matrix, dist_coeffs):
        """四个角点在相机系下的三维坐标 (4,3)，单位米（用来算深度 Z）。"""
        _, _, transform = self.pose(corners, camera_matrix, dist_coeffs)
        if transform is None:
            return None
        points = np.hstack([self.object_points(), np.ones((4, 1))])
        return (transform @ points.T).T[:, :3]


def draw_aruco(frame, corners_list, ids, rvecs=None, tvecs=None,
               camera_matrix=None, dist_coeffs=None, axis_len=0.03):
    if corners_list:
        cv2.aruco.drawDetectedMarkers(
            frame, [c.reshape(1, 4, 2) for c in corners_list],
            np.asarray(ids, dtype=np.int32).reshape(-1, 1))
    if rvecs is None or camera_matrix is None:
        return frame
    for rvec, tvec in zip(rvecs, tvecs):
        try:
            cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, axis_len)
        except Exception:
            pass
    return frame


def draw_center_target(frame, target_corners=None, color=(0, 255, 0)):
    """画出目标位置（4 个角点的期望位置）。"""
    if target_corners is None:
        return frame
    pts = np.asarray(target_corners, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], True, color, 2)
    return frame


def put_lines(frame, lines, origin=(10, 24), color=(0, 255, 0), scale=0.6):
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (origin[0], origin[1] + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return frame
