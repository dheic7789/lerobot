"""One local wrist-camera stream shared by the preview and fresh observations."""
from contextlib import closing
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np

from .board_camera import _capture_frames, detect
from .chess_music import PaperReading, judge
from .robot import check_cancel


class WristView:
    def __init__(self):
        self.ready = Condition()
        self.stop = Event()
        self.seq = 0
        self.frame = None
        self.stamp = 0
        self.error = ""
        self.overlay = False
        self.overlay_note = ""
        self.annotated = None
        self.piece_markers = None
        self.geometry = None
        self.displayed = None
        self.painter = Thread(target=self._paint, daemon=True, name="pen-preview")
        self.thread = Thread(target=self._run, daemon=True, name="wrist-view")

    def start(self):
        self.thread.start()
        self.painter.start()
        return self

    def close(self):
        self.stop.set()
        with self.ready:
            self.frame = None
            self.ready.notify_all()
        if self.thread.is_alive():
            self.thread.join(.6)
        if self.painter.is_alive():
            self.painter.join(.6)

    def _paint(self):
        import cv2
        from .pen_preview import render, SteadyGrid
        steady = SteadyGrid()
        previous = 0
        while not self.stop.is_set():
            with self.ready:
                if not self.overlay or self.frame is None or previous == self.seq:
                    self.ready.wait(.1)
                    continue
                previous, frame, stamp = self.seq, self.frame, self.stamp
            geometry = {}
            try:
                image, _, note = render(frame, steady=steady, stamp=stamp, geometry=geometry)
            except (cv2.error, ValueError, ArithmeticError, RuntimeError):
                steady = SteadyGrid()
                geometry.clear()
                image, note = frame, "无法定位 · 请检查棋盘画面"
            with self.ready:
                self.annotated = previous, image, stamp, note
                self.geometry = geometry

    def observation(self):
        with self.ready:
            if (self.overlay and not self.stop.is_set() and not self.error and self.displayed
                    and monotonic()-self.displayed[0] < .5):
                return self.displayed[1].copy()
        return None

    def _run(self):
        import ctypes
        import cv2
        com = ctypes.windll.ole32
        status = com.CoInitializeEx(None, 0)
        try:
            if status not in (0, 1, -2147417850):
                raise ValueError("com")
            with closing(_capture_frames("dshow")) as stream:
                for raw in stream:
                    upright = cv2.rotate(raw, cv2.ROTATE_180)
                    with self.ready:
                        if self.stop.is_set():
                            return
                        self.seq += 1
                        self.frame = upright
                        self.stamp = monotonic()
                        self.ready.notify_all()
        except Exception:
            with self.ready:
                self.error = "未接通 GENERAL WEBCAM，请检查连接或关闭占用相机的程序。"
                self.frame = None
                self.ready.notify_all()
        finally:
            if status in (0, 1):
                com.CoUninitialize()

    def set_piece_markers(self, source=None, target=None):
        """Annotate only the operator preview. Detection always uses fresh raw frames."""
        with self.ready:
            self.piece_markers = None if source is None else (tuple(source), tuple(target) if target else None)

    def preview(self, previous, size):
        import cv2
        with self.ready:
            seq, frame, stamp = self.seq, self.frame, self.stamp
            geometry = None
            self.overlay_note = ""
            markers = self.piece_markers
            if self.overlay and markers is None:
                if self.annotated and monotonic()-self.annotated[2] < .5:
                    seq, frame, stamp, self.overlay_note = self.annotated
                    geometry = self.geometry
                else:
                    self.overlay_note = "正在定位棋盘…"
            if frame is None or seq == previous or monotonic()-stamp > 1:
                return previous, None
            self.displayed = (stamp,dict(geometry,frame=seq)) if geometry else None
        h,w = frame.shape[:2]
        if markers is not None:
            frame = frame.copy()
            source, target = markers
            center = tuple(round(v) for v in source)
            for colour, width in [((0, 0, 0), 6), ((255, 255, 255), 3)]:
                cv2.circle(frame, center, 29, colour, width)
                cv2.drawMarker(frame, center, colour, cv2.MARKER_CROSS, 21, width)
            if target is not None:
                point = tuple(round(v) for v in target)
                for colour, width in [((0, 0, 0), 7), ((255, 255, 0), 4)]:
                    cv2.drawMarker(frame, point, colour, cv2.MARKER_TILTED_CROSS, 43, width)
        ratio = min(size[0]/w, size[1]/h)
        small = cv2.resize(frame, (max(1,int(w*ratio)), max(1,int(h*ratio))))
        return seq, cv2.imencode(".ppm", small)[1].tobytes()

    def _fresh(self, cancel, timeout):
        deadline = monotonic()+timeout
        last = self.seq
        while monotonic() < deadline:
            check_cancel(cancel)
            with self.ready:
                if self.error or self.stop.is_set():
                    raise ValueError(self.error or "取景已停止。")
                if self.seq == last or self.frame is None:
                    self.ready.wait(.08)
                    continue
                last, frame, stamp = self.seq, self.frame, self.stamp
            if monotonic()-stamp < .5:
                yield frame

    def board(self, cancel, timeout=20):
        previous, anchor, count = None, None, 0
        reason = "未看清整个九宫格，请检查阴影和反光。"
        for frame in self._fresh(cancel, timeout):
            centers = []
            try:
                cells = tuple(detect(frame, centers=centers))
                judge(cells)
            except ValueError as exc:
                count = 0
                if str(exc) == "ink":
                    reason = "笔迹不清，请检查 O 是否闭合、X 是否交叉。"
                elif str(exc) == "gripper":
                    reason = "夹爪挡住了格内笔迹区，暂不判棋。请核对棋盘取景位置。"
                continue
            h,w = frame.shape[:2]
            points = np.asarray(centers)
            if not count or previous != cells or np.linalg.norm(points-anchor,axis=1).max()>max(4,w*.01):
                count, anchor = 0, points
            previous = cells
            count += 1
            if count >= 3:
                check_cancel(cancel)
                return PaperReading(cells,dict(resolution=[w,h],upright_px=centers,
                    sensor_px=([w-1,h-1]-points).round(2).tolist()))
        raise ValueError(reason)

    def piano(self, cancel, timeout=12):
        from .toy_piano import KeyTrack
        track = KeyTrack()
        for frame in self._fresh(cancel, timeout):
            try:
                result = track.update(frame)
            except ValueError:
                continue
            if result:
                check_cancel(cancel)
                return result
        raise ValueError("请让八个音名、黑键和红边完整入镜。")
