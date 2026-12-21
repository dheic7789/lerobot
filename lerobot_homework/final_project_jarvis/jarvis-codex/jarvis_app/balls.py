"""Local, ordered red/green/blue round regions. Never infers reachability."""
from dataclasses import dataclass
from math import gcd, hypot
import struct


MAX_BYTES = 12*1024*1024
MAX_AREA = 12_000_000


@dataclass(frozen=True)
class Ball:
    color: str
    # Pixel rectangle in the source image, for human review only.
    box: tuple[int,int,int,int]
    shape: str = "球"


def validate_png(raw):
    if not (24<=len(raw)<=MAX_BYTES and raw[:8]==b"\x89PNG\r\n\x1a\n" and raw[12:16]==b"IHDR"):
        raise ValueError("请选择小于 12 MiB 的 PNG 文件。")
    w,h = struct.unpack(">II",raw[16:24])
    if not w or not h or max(w,h)>6000 or w*h>MAX_AREA:
        raise ValueError("图片尺寸无效或太大，请先裁到桌面区域。")


def read_png(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES+1)
    validate_png(raw)
    return raw


def _pixels(image, step):
    scaled = image.subsample(step,step) if step>1 else image
    w,h = scaled.width(),scaled.height()
    # Tk 8.6 / Python 3.13: flatten transparency and cross Tcl once per picture.
    if hasattr(scaled,"data"):
        raw = scaled.data(format="ppm", background="white")
        if isinstance(raw,bytes) and raw.startswith(b"P6\n") and len(raw)>w*h*3:
            data = iter(raw[-w*h*3:])
            for i,rgb in enumerate(zip(data,data,data)):
                yield i%w,i//w,rgb
            return
    for y in range(h):
        for x in range(w):
            if not scaled.transparency_get(x,y):
                yield x,y,scaled.get(x,y)


def _classify(rgb):
    low, middle, high = sorted(rgb)
    span = high-low
    if high < 72 or span < max(42,high*0.30):
        return None
    channel = rgb.index(high)
    # Preserve strongly colored, unsupported regions. A missed ball can reverse
    # a count comparison even when the remaining red/green/blue balls are clear.
    # Allow medium sky blue while keeping the violet edge and the red/orange
    # boundary narrow. A nearly equal pair of high channels is still ambiguous.
    hue_limit = .56 if channel==2 and rgb[1]>rgb[0] else .44
    if high-middle < 34 or (middle-low) > span*hue_limit:
        return "?"
    return "红绿蓝"[channel]


def _components(pixels):
    while pixels:
        (x,y),color = pixels.popitem()
        points = [(x,y)]
        for x,y in points:
            for neighbor in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if pixels.get(neighbor)==color:
                    del pixels[neighbor]
                    points.append(neighbor)
        if len(points)>=30:
            yield color,points


def _silhouette(points):
    """Classify a filled projection, independent of its rotation in the image plane."""
    # Monotonic chains discard interior pixels. A rotated square can occupy
    # the same fraction of an axis-aligned box as a disc.
    def chain(ordered):
        hull = []
        for x, y in ordered:
            while len(hull) >= 2:
                (a, b), (c, d) = hull[-2], hull[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    ordered = sorted(points)
    hull = chain(ordered) + chain(reversed(ordered))
    if len(hull) < 3:
        return None
    twice_area = boundary = 0
    candidates = []
    for i, (x, y) in enumerate(hull):
        a, b = hull[i-1]
        dx, dy = x-a, y-b
        twice_area += a*y - b*x
        boundary += gcd(dx, dy)
        # One side of a minimum-area rectangle follows a hull edge.
        along = [px*dx + py*dy for px, py in hull]
        across = [py*dx - px*dy for px, py in hull]
        length = hypot(dx, dy)
        w = (max(along)-min(along))/length
        h = (max(across)-min(across))/length
        candidates.append((w*h, min(w, h)/max(w, h), min(w, h)))

    # Pick's theorem counts pixel centres on or inside the polygon. Reject
    # large holes or occlusions instead of interpreting them as a round object.
    capacity = (abs(twice_area) + boundary) / 2 + 1
    area, aspect, short_side = min(candidates)
    if len(points) < 0.90 * capacity or aspect < 0.78 or short_side < 13:
        return None
    fill = abs(twice_area) / (2 * area)
    if fill >= 0.93:
        return "方块"
    return "球" if 0.70 <= fill <= 0.90 else None


def locate(image, *, allow_blocks=False):
    step = max(1,(max(image.width(),image.height())+319)//320)
    pixels = {}
    for x,y,rgb in _pixels(image,step):
        color = _classify(rgb)
        if color:
            pixels[x,y] = color
    found = []
    ambiguous = False
    for color,points in _components(pixels):
        if color=="?":
            raise ValueError("有无法确认的颜色。请只保留红、绿、蓝球并检查光线。")
        xs,ys = zip(*points)
        x1,x2,y1,y2 = min(xs),max(xs),min(ys),max(ys)
        w,h = x2-x1+1,y2-y1+1
        fill = len(points)/(w*h)
        if allow_blocks:
            shape = _silhouette(points)
        else:
            shape = "球" if 0.71<=w/h<=1.4 and 0.54<=fill<=.93 else None
        if not shape:
            ambiguous = True
            continue
        if x1==0 or y1==0 or (x2+1)*step>=image.width() or (y2+1)*step>=image.height():
            ambiguous = True
            continue
        found.append(Ball(color,(x1*step,y1*step,(x2+1)*step-1,(y2+1)*step-1),shape))
    if ambiguous:
        raise ValueError("存在不完整或形状不明确的色块。请分开彩球，裁去其他彩色物体。")
    if not 1<=len(found)<=12:
        raise ValueError("请使用浅色背景、互不遮挡的 1–12 个红绿蓝球。")
    found.sort(key=lambda b:b.box[0])
    if any(a.box[2]>=b.box[0] for a,b in zip(found,found[1:])):
        raise ValueError("彩球在水平方向重叠，无法确认左右顺序。请排成一行。")
    return tuple(found)


def detect(image):
    return tuple(ball.color for ball in locate(image))
