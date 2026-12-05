"""诊断「锁定后准心乱晃」：把链路拆成 检测 → 配对 → 瞄准点 → 增益 → 发射器，
逐段测量噪声放大倍数，定位晃动到底从哪一层来。

模型：
    准心位置 = 屏幕中心 + 累计位移  (world 坐标 = 160 + moved)
    目标在 world 坐标静止于 T
    每帧画面给出检测框中心 = T - moved + noise   (画面是准心视角)
    误差 err = (检测框中心 - 160)  即目标相对画面中心
    理想：err → 0，moved → T - 160

用法：
    python tools\\diagnose_shake.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import app.aim as aim_mod
from app.aim import AimController, DEADZONE_PX
from app.config import Config
from app.types import Detection


# ----------------------------------------------------------------------
def aim_point_noise(cfg, noise_px, frames=400, seed=1):
    """检测框每帧独立抖动 σ，经过 tracker._pair + _build 后的瞄准点噪声。"""
    from app.tracker import TargetTracker

    rng = np.random.default_rng(seed)
    tr = TargetTracker(cfg, spec=None, frame_size=320)
    pts = []
    for _ in range(frames):
        n = rng.normal(0.0, noise_px, size=2)
        cx, cy = 200.0 + n[0], 150.0 + n[1]
        head = Detection(box=(cx - 10, cy - 10, cx + 10, cy + 10), conf=0.9, cls=0)
        body = Detection(box=(cx - 20, cy + 5, cx + 20, cy + 75), conf=0.9, cls=1)
        ts = tr._pair([head, body], head_cls=0, body_cls=1)
        if ts:
            pts.append((ts[0].head[0], ts[0].head[1]))
    return np.array(pts)


def closed_loop(cfg, noise_px, frames=600, seed=2, part_w=20.0, dist_px=60.0):
    """静止目标闭环仿真。返回 (moved, errors, moves)。"""
    rng = np.random.default_rng(seed)
    aim = AimController()
    dt = 1.0 / 60.0
    # 目标在 world 坐标中位于屏幕中心右侧 dist_px
    target = np.array([160.0 + dist_px, 160.0])
    moved = np.zeros(2)
    out_moved, out_err, out_move = [], [], []
    for _ in range(frames):
        n = rng.normal(0.0, noise_px, size=2)
        # 画面中看到的位置 = world 目标 - 准心位移 + 检测噪声
        seen = target - moved + np.array([160.0, 160.0]) - np.array([160.0, 160.0])
        seen = target - moved + n
        err = seen - 160.0
        mx, my = aim.compute(err[0], err[1], part_w, cfg.smooth, cfg.speed, dt)
        moved += np.array([mx, my], dtype=float)
        out_moved.append(moved.copy())
        out_err.append(err.copy())
        out_move.append((mx, my))
    return np.array(out_moved), np.array(out_err), np.array(out_move)


def p2p(a):
    a = np.asarray(a, dtype=float)
    return float(np.max(a) - np.min(a)) if a.size else 0.0


def sd(a):
    a = np.asarray(a, dtype=float)
    return float(np.std(a)) if a.size else 0.0


def emitter_steps(amount, frames=1, dt=1.0 / 60.0):
    import app.emitter as em

    class Sink:
        def __init__(self):
            self.out = []

        def move(self, dx, dy):
            self.out.append((dx, dy))

    e = em.Emitter(target_hz=1000.0)
    sink = Sink()
    e._sink = sink
    e._active = False
    if not hasattr(e, "_done"):
        e._done = (0.0, 0.0)
    t = 0.0
    for _ in range(frames):
        e._start_ts = t
        e.set_target(amount, 0.0, dt)
        for _k in range(int(round(dt * 1000))):
            t += 0.001
            e._tick(t)
    return [dx for dx, _ in sink.out]


def main():
    cfg = Config()
    print("=" * 80)
    print("当前参数")
    print("=" * 80)
    print(f"  base_kp = 0.42+0.45*(1-smooth={cfg.smooth}) = "
          f"{0.42 + 0.45 * (1 - cfg.smooth):.3f}   speed={cfg.speed}")
    print(f"  deadzone = {DEADZONE_PX}px   aim_smooth = {cfg.aim_smooth}   "
          f"lead_ms = {cfg.lead_ms}   部位宽 = 20px(头)")
    print()

    print("=" * 80)
    print("A. 检测框噪声 σ → tracker 输出瞄准点 σ")
    print("=" * 80)
    print(f"  {'框噪声σ':>9}  {'瞄准点σ':>9}  {'增益':>7}")
    for n in (1.0, 2.0, 4.0, 6.0):
        pts = aim_point_noise(cfg, n)
        s = sd(pts[:, 1])
        print(f"  {n:>9.1f}  {s:>9.2f}  {s / n if n else 0:>7.2f}x")
    print()

    print("=" * 80)
    print("B. 闭环：静止目标（距离 60px），看准心停下后的抖动幅度")
    print("=" * 80)
    print(f"  {'框噪声σ':>9}  {'稳态误差':>9}  {'抖动峰峰':>9}  "
          f"{'抖动σ':>8}  {'200帧内发位移':>13}")
    for n in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
        moved, err, mv = closed_loop(cfg, n)
        tail = slice(-200, None)
        moving = int(np.sum(np.abs(mv[tail, 0]) + np.abs(mv[tail, 1]) > 0))
        print(f"  {n:>9.1f}  {np.hypot(*err[-1]):>9.2f}  "
              f"{p2p(moved[tail, 0]):>9.2f}  {sd(moved[tail, 0]):>8.2f}  "
              f"{moving:>9d} / 200")
    print()

    print("=" * 80)
    print("C. 发射器把单帧位移摊成 1px 步长（1000Hz 正常，但看是否有突发）")
    print("=" * 80)
    for amt in (3.0, 6.0):
        vals = emitter_steps(amt)
        nonzero = [v for v in vals if v != 0]
        print(f"  {amt:>4.0f}px/帧 → {len(vals)} tick，非零 {len(nonzero)} 个，"
              f"序列 {vals}")
    print()

    print("=" * 80)
    print("D. 参数扫描：静止目标 + 4px 框噪声，抖动峰峰(p2p) 与到位误差")
    print("=" * 80)
    print(f"  {'smooth':>7}  {'deadzone':>9}  {'抖动峰峰':>9}  {'到位误差':>9}")
    old = aim_mod.DEADZONE_PX
    for sm, dz in ((0.30, 3.5), (0.45, 3.5), (0.55, 3.5), (0.70, 3.5),
                   (0.85, 3.5), (0.55, 1.5), (0.55, 6.0), (0.55, 9.0),
                   (0.70, 6.0), (0.85, 6.0)):
        aim_mod.DEADZONE_PX = dz
        c = Config()
        c.smooth = sm
        moved, err, mv = closed_loop(c, 4.0)
        tail = slice(-200, None)
        print(f"  {sm:>7.2f}  {dz:>9.1f}  {p2p(moved[tail, 0]):>9.2f}  "
              f"{np.hypot(*err[-1]):>9.2f}")
    aim_mod.DEADZONE_PX = old


if __name__ == "__main__":
    main()
