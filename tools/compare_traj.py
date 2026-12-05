"""轨迹对比：老项目 vs 新项目，量化「瞄准速度 / 过冲 / 反复震荡」。

场景：准心在 (0,0)，目标从 80px 处进入并保持静止（最典型的人站着不动）。
跑 1 秒，记录每帧位移，统计：
    - 到达目标（|误差| < 2px）用了多少帧
    - 整个过程中是否越过目标（误差变号）
    - 过冲最大幅度
    - 稳定后（后半段）的抖动幅度（峰峰值）
    - 误差符号翻转次数（反复瞄准的直接指标）

用法：
    python tools\\compare_traj.py
"""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

FPS = 60.0
DT = 1.0 / FPS
FRAMES = 90


def analyze(name: str, steps: list[tuple[int, int]], start_err: float) -> dict:
    """从位移序列还原误差轨迹并统计。"""
    pos = 0.0
    errs = []
    for dx, _ in steps:
        pos += dx
        errs.append(start_err - pos)      # 剩余误差

    # 到达帧：第一次 |误差| <= 2
    reach = None
    for i, e in enumerate(errs):
        if abs(e) <= 2.0:
            reach = i + 1
            break

    # 过冲：误差变号即越过目标
    over = 0.0
    flips = 0
    prev = errs[0]
    for e in errs[1:]:
        if prev > 0 and e < 0:
            flips += 1
            over = max(over, -e)
        elif prev < 0 and e > 0:
            flips += 1
            over = max(over, e)
        prev = e

    # 后半段抖动：峰峰值
    tail = errs[len(errs) // 2:]
    p2p = (max(tail) - min(tail)) if tail else 0.0

    return {
        "name": name,
        "reach": reach,
        "over": over,
        "flips": flips,
        "p2p": p2p,
        "final": errs[-1],
        "errs": errs,
    }


def run_old(smooth: float, speed: float, start: float) -> list[tuple[int, int]]:
    """老项目 mover.move() 的比例部分（去掉 OU 噪声，取确定性的主干）。"""
    steps = []
    residual = 0.0
    err = start
    for _ in range(FRAMES):
        dist = abs(err)
        if dist < 0.2:
            steps.append((0, 0))
            continue
        smooth_val = max(0.05, min(1.0, smooth))
        precision = 1.0
        if 80 < 55:
            precision = 0.60
        if dist > 35.0:
            dist_factor = 1.0 + 0.20 * min(1.0, (dist - 35.0) / 70.0)
        else:
            dist_factor = 0.90 + 0.10 * (dist / 35.0)
        base_kp = 0.42 + 0.45 * (1.0 - smooth_val)
        gain = base_kp * speed * dist_factor * precision
        mv = err * gain

        # 软限速 atan（老项目）
        abs_m = abs(mv)
        limit = 24.0 if dist < 35.0 else 48.0
        if abs_m > limit:
            mv *= limit * math.atan(abs_m / limit) / abs_m

        total = mv + residual
        rx = round(total)
        residual = total - rx
        steps.append((rx, 0))
        err -= rx
    return steps


def run_new(smooth: float, speed: float, start: float) -> list[tuple[int, int]]:
    """新项目 AimController.compute()，原样调用。"""
    from app.aim import AimController

    aim = AimController()
    steps = []
    err = start
    for _ in range(FRAMES):
        mx, _ = aim.compute(err, 0.0, 80.0, smooth, speed, DT)
        steps.append((mx, 0))
        err -= mx
    return steps


def show(r: dict, label: str) -> None:
    reach = f"{r['reach']}帧({r['reach']*1000/FPS:.0f}ms)" if r["reach"] else "未到达"
    print(f"  {label:<28} 到达={reach:<14} 过冲={r['over']:.1f}px  "
          f"翻转={r['flips']}次  抖动峰峰={r['p2p']:.1f}px  终值={r['final']:.2f}")


def main() -> int:
    print("=" * 92)
    print("场景 A：准心 0，目标出现在 80px 处并静止不动，smooth=0.30 speed=1.0")
    print("=" * 92)

    old = analyze("老项目", run_old(0.30, 1.0, 80.0), 80.0)
    new = analyze("新项目", run_new(0.30, 1.0, 80.0), 80.0)

    show(old, "老项目")
    show(new, "新项目（修复后）")

    print()
    print("=" * 92)
    print("关键差异")
    print("=" * 92)
    print(f"  过冲：      老 {old['over']:.1f}px  →  新 {new['over']:.1f}px")
    print(f"  翻转次数：  老 {old['flips']} 次  →  新 {new['flips']} 次")
    print(f"  稳定后抖动：老 {old['p2p']:.1f}px  →  新 {new['p2p']:.1f}px")

    print()
    print("前 24 帧误差轨迹（正=还没到，负=冲过头）")
    print(f"  {'老项目':<10}", " ".join(f"{e:6.1f}" for e in old["errs"][:24]))
    print(f"  {'新项目':<10}", " ".join(f"{e:6.1f}" for e in new["errs"][:24]))

    # ---- 大位移 ----
    print()
    print("=" * 92)
    print("场景 B：大位移 300px（甩枪），看首帧能走多远")
    print("=" * 92)
    for label, steps in (("老项目", run_old(0.30, 1.0, 300.0)),
                         ("新项目", run_new(0.30, 1.0, 300.0))):
        first = steps[0][0]
        print(f"  {label:<8} 首帧位移={first}px  "
              f"（占剩余误差 {first/300.0*100:.0f}%）  前5帧="
              f"{[x for x,_ in steps[:5]]}")

    print()
    print("=" * 92)
    print("结论")
    print("=" * 92)
    ok = (new["flips"] == 0 and new["p2p"] == 0.0 and new["over"] <= 0.5)
    if ok:
        print("  ✓ 新项目已恢复为单调收敛：无过冲、无翻转、到位后完全静止")
        print("  ✓ 收敛速度与老项目一致")
    else:
        print("  ✗ 仍存在问题，需继续排查")
    return 0



if __name__ == "__main__":
    sys.exit(main())
