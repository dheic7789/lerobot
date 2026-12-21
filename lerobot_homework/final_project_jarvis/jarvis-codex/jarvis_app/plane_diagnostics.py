"""Read-only analysis of a five-point piece rig. Never opens devices."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .plane_map import DEFAULT_PLANE_RIG_PATH, PlaneMapper, cell_center_from_grid, load_visual_plane
from .plane_teach import _synthetic_targets_in_quad
from .stage.teaching import MARGIN


def vector(a):
    return np.asarray(a).round(3).tolist()


def bounds(values):
    a = np.asarray(values)
    return [vector(a.min(axis=0)), vector(a.max(axis=0))]


def analyze(book, source=None, observed_targets=None, grid=None):
    mapper, ref = book.mapper, book.piece_grasp
    if mapper is None or ref is None:
        raise ValueError("需要完整五点与棋子参考")
    # Counterfactual: replace only TL J4 by the median of the other corners,
    # refit the center bubble and recalibrate the grasp offset in memory.
    anchors = dict(book.anchors)
    tl = anchors["tl"]
    def flat(level):
        pose = getattr(tl, level)
        j4 = int(np.median([getattr(anchors[k], level)[3] for k in ("tr", "br", "bl")]))
        return (*pose[:3], j4, pose[4], pose[5])
    anchors["tl"] = replace(tl, up=flat("up"), down=flat("down"))
    other = PlaneMapper(anchors, book.resolution, book.ranges_map)
    synthetic = grid is None
    if synthetic:
        grid = _synthetic_targets_in_quad(mapper)[0]
    cells = [cell_center_from_grid(book, mapper, grid, i) for i in range(9)]
    w, h = book.resolution
    points = [(x, y) for y in range(0, h, 5) for x in range(0, w, 5)
              if mapper.contains_pixel((x, y))]
    if not points:
        raise ValueError("工作区内没有采样点")
    left = [i for i, (x, y) in enumerate(points) if 150 <= x <= 500 and 100 <= y <= 600]
    report = dict(rig=book.identity, observe=book.observe_pose, grid_synthetic=synthetic,
                  samples=len(points), left_samples=len(left), centers=vector(cells))
    lo, hi = np.asarray(book.ranges[:5]).T
    predictions, offsets = {}, {}
    for level, pose in (("up", ref.ref_piece_up), ("down", ref.ref_piece_open)):
        def delta(m):
            return np.asarray(pose[:5]) - m.predict_raw_arm(ref.ref_center_px, level)
        offset, flat_offset = delta(mapper), delta(other)
        offsets[level] = offset, flat_offset
        def sample(p):
            actual = mapper.predict_raw_arm(p, level) + offset
            alternative = other.predict_raw_arm(p, level) + flat_offset
            return [*actual, actual[3] - alternative[3]]
        rows = np.array([sample(p) for p in points])
        predictions[level] = np.rint(rows[:, :5])
        invalid = (predictions[level] < lo + MARGIN) | (predictions[level] > hi - MARGIN)
        errors = [mapper.predict_raw_arm(a.pixel, level) - getattr(a, level)[:5]
                  for a in book.anchors.values()]
        layer = dict(center_residual=getattr(mapper, "center_residual_" + level),
                     max_anchor_error=round(float(np.max(np.abs(errors))), 6),
                     delta=vector(offset), flat_delta=vector(flat_offset),
                     workspace=bounds(rows), outside_margin_by_joint=invalid.sum(axis=0).tolist(),
                     cells=vector([sample(p) for p in cells]))
        if left:
            layer["left"] = bounds(rows[left])
        if source is not None:
            layer["source"] = vector(sample(source))
        # Pixel sweeps. Each row is x, y, corrected J1..5, signed J4 effect.
        layer["curves"] = [[x, y, *vector(rows[i])] for i, (x, y) in enumerate(points)
                           if y in (100, 250, 400, 550, 600) and x % 50 == 0]
        report[level] = layer
    if observed_targets is not None:
        up, drop = observed_targets
        mid = np.rint((predictions["up"] + predictions["down"]) / 2)
        # Refine near coarse hits at 0.5 px. Quantization makes the inverse
        # non-unique. These are candidate pixels, not a measured grid.
        near = (abs(predictions["up"] - up) <= 2).all(axis=1) & (abs(mid - drop) <= 2).all(axis=1)
        hits = []
        for x, y in np.asarray(points)[near]:
            for dx, dy in np.ndindex(10, 10):
                p = (x + dx / 2 - 2.5, y + dy / 2 - 2.5)
                if not mapper.contains_pixel(p):
                    continue
                u, d = (mapper.predict_raw_arm(p, k) + offsets[k][0] for k in ("up", "down"))
                if np.array_equal(np.rint(u), up) and np.array_equal(np.rint((np.rint(u) + np.rint(d))/2), drop):
                    effects = [a[3] - other.predict_raw_arm(p, k)[3] - offsets[k][1][3]
                               for k, a in (("up", u), ("down", d))]
                    hits.append([*p, *effects])
        report["matching_samples"] = len(hits)
        report["candidate_xy_j4_bounds"] = bounds(hits) if hits else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", type=Path, default=DEFAULT_PLANE_RIG_PATH)
    parser.add_argument("--source", type=float, nargs=2)
    parser.add_argument("--targets", type=int, nargs=10, help="J1..5 up, then 50%% drop")
    parser.add_argument("--session", type=Path, help="use the last logged 3x3 grid")
    args = parser.parse_args()
    book = load_visual_plane(args.rig)
    grid = None
    if args.session:
        identified = False
        with args.session.open(encoding="utf8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("status") == "configured":
                    if event.get("rig_identity") != book.identity:
                        raise ValueError("会话标定与当前配置不一致")
                    identified = True
                if event.get("status") == "piece_board_read":
                    grid = event.get("grid_px")
        if not identified or grid is None:
            raise ValueError("会话没有保存棋盘网格")
    targets = (args.targets[:5], args.targets[5:]) if args.targets else None
    print(json.dumps(analyze(book, args.source, targets, grid), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
