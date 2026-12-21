"""Image-only geometry for the wrist display. Never returns moves or occupancy."""
from itertools import combinations

import cv2
import numpy as np

from .gripper import fingers


def _foreground(gray):
    # A thick dark shaft can connect both fingers or extend above the midpoint.
    h, w = gray.shape
    mask = fingers(gray)
    # Avoid merging a shaded tabletop with both dark jaws.
    core = cv2.morphologyEx((gray < 32).astype('uint8'), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    for i in range(1, n):
        x, y, a, b, area = stats[i]
        if y+b >= h-3 and x < .85*w and x+a > .15*w and area > .002*w*h:
            mask[labels == i] = 1
    return cv2.dilate(mask, np.ones((9, 9), np.uint8))


def _families(segments, vertical, shape):
    # Represent each line as x = m*y+b (or y = m*x+b).
    span = shape[0 if vertical else 1]
    candidates = []
    for segment in segments:
        x, y, u, v = map(float, segment)
        if not vertical:
            x, y, u, v = y, x, v, u
        if abs(v-y) < max(24, min(shape)*.115) or abs(u-x) > .84*abs(v-y):
            continue
        m = (u-x)/(v-y)
        b = x-m*y
        candidates.append((abs(v-y), m, b, (v+y)/2))
    kept = []
    for length, m, b, mid in sorted(candidates, reverse=True):
        if any(abs(m-k) < .14 and abs((m-k)*mid+b-c) < 10 for _, k, c in kept):
            continue
        kept.append((length, m, b))
        if len(kept) == 12:
            break
    kept.sort(key=lambda t: t[1]*span/2+t[2])
    groups = []
    for group in combinations(kept, 4):
        lengths, slopes, intercepts = np.array(group).T
        gaps = np.diff(slopes*span/2+intercepts)
        if gaps.min() < 19 or gaps.max() > gaps.min()*2.3:
            continue
        if np.max(np.abs(np.diff(slopes))) > .38:
            continue
        score = lengths.sum()/(1+gaps.std()/gaps.mean()+np.abs(np.diff(slopes, 2)).sum())
        groups.append((score, slopes, intercepts))
    return sorted(groups, key=lambda t: -t[0])[:10]


def _fit(gray, blocked):
    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    ink = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 35, 6)
    ink[blocked > 0] = 0
    segments = cv2.HoughLinesP(ink, 1, np.pi/360, 36, minLineLength=max(35,h*.12),
                               maxLineGap=14)
    if segments is None:
        return None
    segments = segments.reshape(-1, 4)
    columns = _families(segments, True, gray.shape)
    rows = _families(segments, False, gray.shape)
    support = cv2.dilate(ink, np.ones((11, 11), np.uint8)) > 0
    t = np.linspace(0, 1, 100)[None, :, None]
    best, result = 0, None
    for _, m, b in columns:
        for _, k, c in rows:
            y = (k[:, None]*b+c[:, None])/(1-k[:, None]*m)
            p = np.stack((y*m+b, y), axis=-1)
            if (p < 0).any() or (p > [w-1,h-1]).any():
                continue
            dx, dy = np.diff(p[:,:,0], axis=1), np.diff(p[:,:,1], axis=0)
            if min(dx.min(),dy.min()) < 16 or dx.max()>dx.min()*2.6 or dy.max()>dy.min()*2.6:
                continue
            a = np.concatenate((p[0], p[:,0]))[:,None]
            z = np.concatenate((p[-1], p[:,-1]))[:,None]
            x, y = np.rint(a+t*(z-a)).astype(int).transpose(2,0,1)
            visible = blocked[y,x] == 0
            coverage = (support[y,x] & visible).sum(1)/np.maximum(visible.sum(1),1)
            if visible.mean(1).min()<.32 or coverage.min()<.53 or coverage.mean()<.75:
                continue
            score = coverage.mean()+.1*coverage.min()+.04*(dx.mean()+dy.mean())/h
            if score > best:
                best, result = score, p.astype(np.float32)
    return result


class SteadyGrid:
    """Compare 16 intersections across fresh frames in the upright preview."""
    def __init__(self):
        self.anchor = None
        self.count = 0
        self.last = 0

    def update(self, grid, stamp, tolerance):
        if grid is None:
            self.anchor = None
            self.count = 0
            return False
        if (self.anchor is None or not 0 < stamp-self.last < .5
                or np.linalg.norm(grid-self.anchor, axis=2).max() > tolerance):
            self.anchor = grid.copy()
            self.count = 0
        self.last = stamp
        self.count += 1
        return self.count >= 3


def _guide(out, mask, grid, ratio, steady, stamp):
    """An image-space framing guide only. No reach or pen calibration implied."""
    h, w = mask.shape
    margin = max(4, round(.02*min(h,w)))
    contours = [np.array([[margin,margin],[w-1-margin,margin],
                          [w-1-margin,h-1-margin],[margin,h-1-margin]])]
    ready = steady is None or steady.update(grid, stamp, max(3,h*.014))
    red, yellow, green = (74,76,239), (0,202,255), (105,215,32)
    color, note = red, '未定位 · 请让横竖各四条线都露出一段'
    blocked = set()
    if grid is not None:
        # Same active crop as fixed_vision. Border contact alone is acceptable.
        from .fixed_vision import _CELL_SIZE, _CELL_MARGIN
        dst = np.float32([[0,0],[1,0],[1,1],[0,1]])*(_CELL_SIZE-1)
        for i,j in np.ndindex(3,3):
            quad = grid[[i,i,i+1,i+1],[j,j+1,j+1,j]].astype(np.float32)
            warp = cv2.getPerspectiveTransform(quad,dst)
            cut = cv2.warpPerspective(mask,warp,(_CELL_SIZE,_CELL_SIZE),flags=cv2.INTER_NEAREST)
            m = _CELL_MARGIN
            if cut[m:-m,m:-m].any():
                blocked.add(3*i+j+1)
        rim = np.concatenate((grid[0],grid[1:,-1],grid[-1,-2::-1],grid[-2:0:-1,0]))
        gaps = [rim[:,0].min(),w-1-rim[:,0].max(),rim[:,1].min(),h-1-rim[:,1].max()]
        if blocked:
            note = '遮挡推算格 ' + '、'.join(map(str,sorted(blocked))) + ' · 这些格暂不判棋'
        elif min(gaps) < margin:
            move = ('右','左','下','上')[np.argmin(gaps)]
            color, note = yellow, f'靠近边缘 · 让棋盘在画面中向{move}移'
        elif not ready:
            color, note = yellow, '九格已定位 · 等待画面稳定'
        else:
            color, note = green, '九格取景合适 · 仅检查视野，未验证可达性'
    edges = [np.rint(c/ratio).astype('int32') for c in contours]
    cv2.drawContours(out, edges, -1, (48,37,26), 4, cv2.LINE_AA)
    cv2.drawContours(out, edges, -1, color, 2, cv2.LINE_AA)
    return note, color == green, blocked


def render(frame, *, steady=None, stamp=0., geometry=None):
    """Return an annotated copy and nine (left, center, right) pixel triples."""
    h,w = frame.shape[:2]
    ratio = min(1., 800/w)
    small = cv2.resize(frame, (round(w*ratio),round(h*ratio)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = _foreground(gray)
    grid = _fit(gray, mask)
    out = frame.copy()
    note, clear, blocked = _guide(out, mask, grid, ratio, steady, stamp)
    if geometry is not None:
        geometry.clear()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    amber = (0,165,255)
    cv2.drawContours(out, [np.rint(c/ratio).astype('int32') for c in contours], -1, amber, 2)
    if grid is None:
        return out, None, note
    unit = np.float32([[0,0],[1,0],[1,1],[0,1]])
    samples = np.float32([[[.375,.5],[.5,.5],[.625,.5]]])
    paths = []
    for i in range(3):
        for j in range(3):
            quad = grid[[i,i,i+1,i+1],[j,j+1,j+1,j]]
            mat = cv2.getPerspectiveTransform(unit, quad)
            path = cv2.perspectiveTransform(samples, mat)[0]
            occluded = 3*i+j+1 in blocked
            paths.append(path/ratio)
            a,b,c = map(tuple,np.rint(path/ratio).astype(int))
            color = amber if occluded else (246,215,0)
            radius = max(3, round(w/260))
            for stroke, thickness in [((28,25,22),radius+4),(color,radius)]:
                cv2.line(out,a,c,stroke,thickness,cv2.LINE_AA)
            cv2.circle(out,b,radius+2,(30,25,20),-1,cv2.LINE_AA)
            cv2.circle(out,b,radius,(255,255,255),-1,cv2.LINE_AA)
    if clear and geometry is not None and steady is not None:
        geometry.update(kind='upright_pixel_preview', resolution=[w,h],
                        grid_px=(grid/ratio).round(2).tolist(),
                        strokes_px=np.asarray(paths).round(2).tolist())
    return out, np.array(paths), note
