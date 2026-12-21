"""Quality checks for a 1280 x 720 wrist camera and an 8 x 6 inner grid."""
import numpy as np


def grid_problem(corners, rms, frame_shape):
    """Only the observed corners need to be in view, including a subpixel patch."""
    p = np.asarray(corners)
    if p.shape != (48, 2) or not np.isfinite(p).all():
        return "未找全 48 个内角点，请让黑白交点入镜"
    height, width = frame_shape[:2]
    x, y = p.min(axis=0)
    right, bottom = (width - 1, height - 1) - p.max(axis=0)
    for margin, side in zip((x, right, y, bottom), "左右上下"):
        if margin < 7:
            return f"{side}侧交点太贴边，请把格区往画面中间移"
    grid = p.reshape(6, 8, 2)
    if min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1)) < 12:
        return "相邻交点太近，请稍微靠近或减小斜度"
    if not np.isfinite(rms) or rms > 3.5:
        return "角点拟合误差大，请稳住或减小斜度"
    return ""


def displacement(p, q):
    # An unmarked checkerboard can be returned in either order.
    return min(float(np.linalg.norm(p - v, axis=1).mean()) for v in (q, q[::-1]))


class PoseWindow:
    """Check the entire dwell, including return motion and slow drift."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = []

    def update(self, timestamp, corners, before, after, check_ids):
        sample = (timestamp, corners.copy(), np.stack([before, after]), tuple(check_ids))
        if self.samples and not 0 < timestamp - self.samples[-1][0] <= 1.1:
            self.reset()
        if np.max(np.abs(before - after)) > 2:
            self.reset()
            return None, "关节还在变化，请继续托稳"
        if self.samples:
            drift = max(displacement(corners, p) for _, p, _, _ in self.samples)
            steps = np.vstack([v[2] for v in self.samples] + [sample[2]])
            if drift > 6 or np.ptp(steps, axis=0).max() > 2:
                self.samples = [sample]
                return None, ("画面仍有漂移，请继续托稳" if drift > 6 else "关节还在变化，请继续托稳")
        self.samples.append(sample)
        span = timestamp - self.samples[0][0]
        if span < .9:
            return None, "保持当前姿势，正在复核稳定性"
        peak = max(displacement(i[1], j[1]) for i in self.samples for j in self.samples)
        result = dict(dwell_s=round(span, 3), max_drift_px=round(peak, 3),
                      check_pairs=[v[3] for v in self.samples])
        self.reset()
        return result, ""


def pairing_problem(before, after, p, q, pairs):
    if np.max(np.abs(before - after)) > 2:
        return "关节还在动，请再稳住半秒"
    if displacement(p, q) >= 4:
        return "画面还有晃动，请再稳住半秒"
    joints = (before + after) / 2
    for pair in pairs:
        if np.linalg.norm(joints[:5] - pair["steps"][:5]) < 10:
            return "关节姿势已采过，请换一个倾角"
        if displacement(q, np.asarray(pair["corners"])) < 10:
            return "取景与已记录的太接近，请换个角度"
    return ""
