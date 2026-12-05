"""锁定稳定性回归：多目标场景下，锁定是否会在「两个人之间来回跳」。

这个工具直接回答「为什么乱晃」，并用可复现的合成场景做对照：

    S1 双目标并排（间距 5/10/15/20px）—— 最容易误匹配的场景
    S2 双目标大小不同（一个贴脸一个远）
    S3 单目标 + 检测框噪声 —— 基线，应该几乎不跳
    S4 真实视频连续段回放

指标：
    switch  锁定在两人之间「换人」的次数（理想 0）
    jump    帧间锁定点跳变的 p90（理想 ≈ 目标真实移动速度）
    dirflip 瞄准点方向翻转率（理想 < 10%）

用法：
    python tools\\check_lock_stability.py
    python tools\\check_lock_stability.py --video 视频.mp4 --model 模型.onnx
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.config import Config
from app.tracker import TargetTracker
from app.types import Detection


def make_pair(cx1, cy, w1, cx2, w2, head=True):
    """构造两个目标的检测框。

    cy 是**头部中心**的 y，身体在头下方。比例按真实人物：
    头 0.28w 见方，身体 1.0w 宽、2.4w 高，头在身体顶部。
    """
    dets = []
    for cx, w in ((cx1, w1), (cx2, w2)):
        hw = w * 0.14          # 头半宽
        hh = w * 0.28          # 头高
        bw = w / 2.0           # 身体半宽
        bh = w * 2.4           # 身体高
        if head:
            dets.append(Detection(box=(cx - hw, cy - hh, cx + hw, cy),
                                  conf=0.85, cls=1))            # head
            dets.append(Detection(box=(cx - bw, cy, cx + bw, cy + bh),
                                  conf=0.85, cls=0))            # body
        else:
            dets.append(Detection(box=(cx - bw, cy - hh, cx + bw, cy + bh),
                                  conf=0.85, cls=5))
    return dets


def run_scenario(dets_fn, frames=180, noise=0.0, seed=7, warm=30):
    cfg = Config()
    tr = TargetTracker(cfg, spec=None, frame_size=320)
    tr.set_frame_size(320)
    rng = np.random.default_rng(seed)
    pts = []
    jumps = []
    switches = 0
    prev_center = None
    for i in range(frames):
        dets = dets_fn(i, rng, noise)
        t = i / 60.0
        # 绕开 spec（None 时 _pair 拿不到类别）；直接注入类别过滤
        from app import tracker as T
        targets = tr._pair(dets, 1, 0)
        tr._track_motion(targets, t, keep_tid=tr._locked.tid if tr._locked else None)
        if i < warm:
            # 预热阶段：直接上锁
            if tr._locked is None:
                tr._locked = tr._select(targets)
            else:
                m = tr._match_locked(targets)
                if m is not None:
                    tr._locked = m
        else:
            prev = tr._locked.center if tr._locked else None
            m = tr._match_locked(targets)
            if m is not None:
                if prev is not None:
                    j = math.hypot(m.center[0] - prev[0], m.center[1] - prev[1])
                    jumps.append(j)
                    if j > max(8.0, m.width * 0.8):
                        switches += 1
                tr._locked = m
            else:
                tr._locked = tr._select(targets)
        if tr._locked is not None:
            # 走完整链路：aim_point 才会应用滞回锁存
            pts.append(tr.aim_point(tr._locked, "head", t, 1 / 60))

    a = np.asarray(pts)
    if len(a) < 10:
        return dict(switch=0, jump90=0, dirflip=0, n=len(a))
    step = np.linalg.norm(np.diff(a, axis=0), axis=1)
    ang = np.arctan2(np.diff(a[:, 1]), np.diff(a[:, 0]))
    d = np.abs(np.diff(ang))
    d = np.minimum(d, 2 * np.pi - d)
    return dict(
        switch=switches,
        jump90=float(np.percentile(jumps, 90)) if jumps else 0.0,
        dirflip=float(np.mean(d > np.pi / 2)) if len(d) else 0.0,
        n=len(a),
        jitter_p2p=float(np.max(a[:, 0]) - np.min(a[:, 0])),
    )


def scenario_s1(gap):
    def fn(i, rng, noise):
        n1 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        n2 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        return make_pair(140 + n1[0], 150 + n1[1], 22,
                         140 + gap + n2[0], 150 + n2[1], 22)
    return fn


def scenario_s2():
    def fn(i, rng, noise):
        n1 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        n2 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        # 左边小人（远），右边大人（近）
        return make_pair(120 + n1[0], 150 + n1[1], 18,
                         168 + n2[0], 150 + n2[1], 55)
    return fn


def scenario_s3():
    """单目标 + 噪声。第二个「干扰目标」放在 FOV(120px) 之外，且尺寸正常。"""
    def fn(i, rng, noise):
        n1 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        n2 = rng.normal(0, noise, 2) if noise else np.zeros(2)
        dets = make_pair(160 + n1[0], 150 + n1[1], 22, 160, 150, 22)
        # 把第二个目标整体搬到 FOV 外（x=310，y=150），尺寸不变
        dets[2] = Detection(box=(310 - 11, 100, 310 + 11, 300), conf=0.85, cls=1)
        dets[3] = Detection(box=(310 - 11, 100, 310 + 11, 300), conf=0.7, cls=0)
        return dets
    return fn


def real_video(video, model, max_frames=1200):
    import cv2
    from app.detector import Detector
    from app.tracker import class_filter

    cfg = Config()
    det = Detector(model, imgsz=cfg.imgsz)
    det.load()
    classes = class_filter(det.spec, cfg.target_mode) or class_filter(det.spec, "enemy")
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 460)
    tr = TargetTracker(cfg, spec=det.spec, frame_size=320)
    n = 0
    jumps, switches = [], 0
    pts = []
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        small = cv2.resize(fr, (320, 320))
        ds = det.detect(small, 0.35, classes)
        t = n / 30.0
        n += 1
        targets, locked = tr.update(ds, t, triggered=True)
        if locked is not None:
            pts.append(tr.aim_point(locked, "head", t, 1 / 30))
    cap.release()
    a = np.asarray(pts)
    if len(a) < 10:
        return None
    step = np.linalg.norm(np.diff(a, axis=0), axis=1)
    ang = np.arctan2(np.diff(a[:, 1]), np.diff(a[:, 0]))
    d = np.abs(np.diff(ang))
    d = np.minimum(d, 2 * np.pi - d)
    return dict(
        switch=tr.switch_count,
        locked_frames=len(a),
        jump_median=float(np.median(step)),
        jump_p90=float(np.percentile(step, 90)),
        jump_max=float(step.max()),
        dirflip=float(np.mean(d > np.pi / 2)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"E:\Temp\aimbot\cdc1f9819e8b3f337da7f8c19e9fb049.mp4")
    ap.add_argument("--model", default="models/sjz_bb_260305_v11s_320.onnx")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    print("=" * 84)
    print("S1 双目标并排（同尺寸，间距不同，无噪声） —— 锁定是否在两人之间跳")
    print("=" * 84)
    print(f"  {'间距px':>7} {'换人次数':>9} {'跳变p90':>9} {'方向翻转':>9} {'锁定x范围':>10}")
    for gap in (5, 10, 15, 20, 30, 50):
        r = run_scenario(scenario_s1(gap))
        print(f"  {gap:>7} {r['switch']:>9} {r['jump90']:>9.2f} "
              f"{r['dirflip']:>8.0%} {r['jitter_p2p']:>10.1f}")
    print()

    print("=" * 84)
    print("S2 双目标大小不同（远小 + 近大，间隔 48px）")
    print("=" * 84)
    for noise in (0.0, 1.5, 3.0):
        r = run_scenario(scenario_s2(), noise=noise)
        print(f"  框噪声σ={noise:>4.1f}  换人 {r['switch']:>4}  "
              f"跳变p90 {r['jump90']:>6.2f}  翻转 {r['dirflip']:>4.0%}")
    print()

    print("=" * 84)
    print("S3 单目标（另一目标在 FOV 外）+ 框噪声 —— 基线")
    print("=" * 84)
    for noise in (0.0, 1.5, 3.0, 5.0):
        r = run_scenario(scenario_s3(), noise=noise)
        print(f"  框噪声σ={noise:>4.1f}  换人 {r['switch']:>4}  "
              f"跳变p90 {r['jump90']:>6.2f}  翻转 {r['dirflip']:>4.0%}  "
              f"准心x范围 {r['jitter_p2p']:>5.1f}px")
    print()

    if not args.no_video and os.path.exists(args.video):
        print("=" * 84)
        print("S4 真实视频回放（第 460 帧起，靶场多目标）")
        print("=" * 84)
        r = real_video(args.video, args.model)
        if r is None:
            print("  连续锁定时长不足，无法统计")
        else:
            print(f"  锁定帧数 {r['locked_frames']}   换人次数 {r['switch']}")
            print(f"  帧间跳变  中位 {r['jump_median']:.2f}px  "
                  f"p90 {r['jump_p90']:.2f}px  最大 {r['jump_max']:.2f}px")
            print(f"  方向翻转率 {r['dirflip']:.0%}")


if __name__ == "__main__":
    main()
