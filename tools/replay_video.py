"""用用户的靶场视频做闭环回放，量化「锁定后准心是否在目标区域乱晃」。

和 check_lock_stability 的区别：这里跑的是**完整 pipeline**（检测→tracker→aim），
并且把「准心实际会移动多少」也算出来，直接给出「乱晃幅度」。

关键指标：
    hold_p2p    锁定稳定后，瞄准点峰峰值（px）。越小越「死死锁住」
    hold_sd     瞄准点标准差
    move_frames 200 帧里有多少帧真的发了位移。越少越稳
    flips       瞄准点方向翻转率。理想 < 10%
    det_jump    检测框帧间跳变 p90（输入噪声，用于对照）

用法：
    python tools\\replay_video.py
    python tools\\replay_video.py --start 479 --count 80 --compare
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from app.aim import AimController
from app.config import Config
from app.detector import Detector
from app.tracker import TargetTracker, class_filter


def load(video, size, start, count):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(count):
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        s = min(size, h, w)
        cy, cx = h // 2, w // 2
        crop = fr[cy - s // 2:cy - s // 2 + s, cx - s // 2:cx - s // 2 + s]
        out.append(cv2.resize(crop, (size, size)))
    cap.release()
    return out


def run(cfg, det, frames, classes, part="head", conf=None):
    tr = TargetTracker(cfg, spec=det.spec, frame_size=cfg.capture_size)
    aim = AimController()
    dt = 1.0 / 30.0
    if conf is None:
        conf = cfg.conf
    pts, moves = [], []
    for i, f in enumerate(frames):
        ds = det.detect(f, conf, classes)
        t = i * dt
        targets, locked = tr.update(ds, t, triggered=True)
        if locked is not None:
            pt = tr.aim_point(locked, part, t, dt)
            pts.append(pt)
            cx = cy = cfg.capture_size * 0.5
            g = tr.engagement_gain(t)
            mx, my = aim.compute(pt[0] - cx, pt[1] - cy,
                                 locked.part_size(part), cfg.smooth,
                                 cfg.speed * g, dt)
            moves.append((mx, my))
        else:
            pts.append(None)
            moves.append((0, 0))
    return pts, moves, tr


def build_segs(pts, min_len=15):
    """把连续锁定的帧切成段（None = 丢锁）。"""
    segs, cur = [], []
    for i, p in enumerate(pts):
        if p is not None:
            cur.append(p)
        else:
            if len(cur) >= min_len:
                segs.append(cur)
            cur = []
    if len(cur) >= min_len:
        segs.append(cur)
    return segs


def summarize(pts, moves):
    segs = build_segs(pts)
    if not segs:
        return None
    p2ps, flips = [], []
    for s in segs:
        a = np.asarray(s)
        p2ps.append(float(np.max(a[:, 0]) - np.min(a[:, 0])))
        if len(a) > 3:
            ang = np.arctan2(np.diff(a[:, 1]), np.diff(a[:, 0]))
            d = np.abs(np.diff(ang))
            d = np.minimum(d, 2 * np.pi - d)
            flips.append(float(np.mean(d > np.pi / 2)))
    mv = np.abs(np.asarray(moves)).sum(axis=1)
    return dict(
        segs=len(segs),
        frames=sum(len(s) for s in segs),
        p2p=float(np.median(p2ps)),
        p2p_max=float(np.max(p2ps)),
        flips=float(np.mean(flips)) if flips else 0.0,
        move_frames=int(np.sum(mv > 0)),
        total=len(pts),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?",
                    default=r"E:\Temp\aimbot\cdc1f9819e8b3f337da7f8c19e9fb049.mp4")
    ap.add_argument("--model", default="models/sjz_bb_260305_v11s_320.onnx")
    ap.add_argument("--start", type=int, default=479)
    ap.add_argument("--count", type=int, default=80)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    det = Detector(args.model, imgsz=320)
    det.load()
    cls = class_filter(det.spec, "practice") or class_filter(det.spec, "enemy")
    print("model=%s classes=%s" % (os.path.basename(args.model), cls))

    frames = load(args.video, 320, args.start, args.count)
    print("frames=%d start=%d conf=%.2f" % (len(frames), args.start, args.conf))
    if not frames:
        return

    # 输入噪声基线
    steps, prev = [], None
    for f in frames:
        ds = det.detect(f, args.conf, cls)
        if ds:
            c = max(ds, key=lambda d: d.conf).center
            if prev is not None:
                steps.append(math.dist(c, prev))
            prev = c
    if steps:
        print("det box jump: median %.1f  p90 %.1f  max %.1f px"
              % (np.median(steps), np.percentile(steps, 90), max(steps)))
    print()

    variants = []
    if args.compare:
        c0 = Config()
        c0.aim_hold_px = 0.0
        c0.aim_smooth = 1.0
        variants.append(("baseline-nohold", c0))
        c1 = Config()
        c1.aim_hold_px = 0.0
        c1.aim_smooth = 0.55
        variants.append(("old-smooth0.55", c1))
    c2 = Config()
    variants.append(("hold6", c2))
    c3 = Config()
    c3.aim_hold_px = 9.0
    variants.append(("hold9", c3))
    c4 = Config()
    c4.aim_hold_px = 6.0
    c4.predict_enable = False
    variants.append(("hold6-nopredict", c4))

    print("=" * 72)
    print("  %-16s %3s %4s %8s %8s %7s %7s" %
          ("variant", "seg", "frm", "p2p", "p2p_max", "flip", "mv_frm"))
    print("=" * 72)
    for name, cfg in variants:
        pts, moves, tr = run(cfg, det, frames, cls, conf=args.conf)
        st = summarize(pts, moves)
        if st is None:
            print("  %-16s  no lock segment" % name)
            continue
        print("  %-16s %3d %4d %8.2f %8.2f %6.0f%% %7d" %
              (name, st["segs"], st["frames"], st["p2p"], st["p2p_max"],
               st["flips"] * 100, st["move_frames"]))
    print()


if __name__ == "__main__":
    main()
