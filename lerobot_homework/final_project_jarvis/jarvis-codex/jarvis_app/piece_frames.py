"""Best-effort observation evidence. No device access or additional captures."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

import cv2
import numpy as np


class PieceFrames:
    def __init__(self, log_path, workspace):
        self.log_path = log_path
        self.workspace = np.rint(workspace).astype(np.int32)
        self.slots = BoundedSemaphore(3)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="piece-png")
        self.count = self.saved = 0

    def submit(self, frame, kind, *, grid=None, piece=None, target=None):
        self.count += 1
        if frame is None or not self.slots.acquire(blocking=False):
            return None
        try:
            name = f"{self.log_path.stem}-{self.count:03}-{kind}.png"
            self.pool.submit(self._save, name, frame.copy(), grid, piece, target)
            return name
        except Exception:
            self.slots.release()
            return None

    def _save(self, name, image, grid, piece, target):
        try:
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, self.workspace, 255)
            image[mask == 0] = 0
            cv2.polylines(image, [self.workspace], True, (80, 225, 80), 2)
            if grid is not None:
                points = np.rint(grid).astype(np.int32)
                for lines in (points, points.transpose(1, 0, 2)):
                    for line in lines:
                        cv2.polylines(image, [np.ascontiguousarray(line)], False, (0, 205, 255), 2)
            if piece is not None:
                center = tuple(np.rint(piece).astype(int))
                cv2.circle(image, center, 24, (255, 255, 255), 2)
                cv2.drawMarker(image, center, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            if target is not None:
                cv2.drawMarker(image, tuple(np.rint(target).astype(int)),
                               (255, 255, 0), cv2.MARKER_TILTED_CROSS, 36, 3)
            ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            if ok:
                with self.log_path.with_name(name).open("xb") as out:
                    out.write(data)
                self.saved += 1
        except Exception:
            # Missing evidence is counted separately from motion success.
            pass
        finally:
            self.slots.release()

    def finish(self):
        # Only called once the bus has been released and closed.
        self.pool.shutdown()
        return {"saved": self.saved, "missed": self.count - self.saved}
