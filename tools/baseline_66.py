"""6.6 版控制器基准线：作为重写验收的对照标准。

为什么需要它
------------
用户要求「安全和效果都不能比 6.6 差」。这就要求先把 6.6 的
实际表现量化成一组数字，重写后的新控制器逐项对比，
任何一项变差都必须停下来报告。

这里**逐行复刻** E:\\Temp\\aimbot 的 8a20f6d 版本（2026-06-06 19:50）
mover.py 的真实算法，包括：
    · PythonAdaptivePID：kp=0.24，smooth_factor=0.45
    · 一阶低通平滑 dt（0.95/0.05）
    · 微分项高阻尼低通（0.96/0.04）
    · 自适应跟枪增益 gain_scale（0.75~1.35）
    · precision_boost（目标越窄增益越低）
    · OU 噪声（theta=0.25, sigma=0.08，按距离自适应 0.01/0.08/0.35）
    · 随机概率舍入（stochastic rounding）
    · 二阶软限速 atan（12/24px）

用法：
    python tools\\baseline_66.py            # 打印基准表
    python tools\\baseline_66.py --json     # 输出 JSON（供自动对比）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout  # noqa: E402

utf8_stdout()


# ----------------------------------------------------------------------
# 6.6 版算法复刻（逐行对照 git show 8a20f6d:mover.py）
# ----------------------------------------------------------------------
class PID66:
    """G:\Temp\aimbot\mover.py 的 PythonAdaptivePID（6.6 版）。"""

    def __init__(self, kp=0.24, ki=0.0, kd=0.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.last_error = None
        self.smooth_factor = 0.45          # 全局平滑因子
        self._sdt = 0.008                  # 平滑后的 dt
        self._srate = 0.0                  # 平滑后的误差变化率

    def update(self, error: float, dt: float) -> float:
        # 1) 一阶低通平滑 dt，消除线程调度抖动引起的 D 项震颤
        self._sdt = 0.95 * self._sdt + 0.05 * dt
        dtc = max(0.004, min(0.020, self._sdt))

        if self.last_error is None:
            self.last_error = error

        # 2) P 项
        p_out = self.kp * error

        # 3) I 项（带 anti-windup）
        self.integral += error * dtc
        self.integral = max(-30.0, min(30.0, self.integral))
        i_out = self.ki * self.integral

        # 4) D 项（0.96 高阻尼低通，隔离 YOLO 框跳变）
        raw_rate = (error - self.last_error) / dtc
        self._srate = 0.96 * self._srate + 0.04 * raw_rate
        d_out = self.kd * self._srate

        self.last_error = error
        return self.smooth_factor * (p_out + i_out + d_out)

    def reset(self) -> None:
        self.integral = 0.0
        self.last_error = None
        self._sdt = 0.008
        self._srate = 0.0


class OUNoise:
    """Ornstein-Uhlenbeck 过程：模拟手部微颤。"""

    def __init__(self, theta=0.25, mu=0.0, sigma=0.08, dt=0.01):
        self.theta, self.mu, self.sigma, self.dt = theta, mu, sigma, dt
        self.state = 0.0
        self.alpha = 0.35                  # 输出一阶低通
        self.smoothed = 0.0

    def update(self) -> float:
        e = random.gauss(0.0, 1.0)
        self.state += (self.theta * (self.mu - self.state) * self.dt
                       + self.sigma * math.sqrt(self.dt) * e)
        self.smoothed = (1 - self.alpha) * self.smoothed + self.alpha * self.state
        return self.smoothed


def stochastic_round(val: float) -> int:
    """随机概率舍入：消灭整型截断导致的电控脉冲感。"""
    frac, integer = math.modf(val)
    if frac == 0.0:
        return int(integer)
    prob = abs(frac)
    sign = 1.0 if val >= 0 else -1.0
    if random.random() < prob:
        return int(integer + sign)
    return int(integer)


class Mover66:
    """6.6 版 MouseController.move() 的完整逻辑。"""

    def __init__(self, smooth=0.5):
        self.smooth = smooth
        self.pid_x = PID66()
        self.pid_y = PID66()
        self.ou_x = OUNoise()
        self.ou_y = OUNoise()
        self.residual_x = 0.0
        self.residual_y = 0.0

    def reset(self) -> None:
        self.pid_x.reset()
        self.pid_y.reset()
        self.residual_x = 0.0
        self.residual_y = 0.0

    def move(self, dx: float, dy: float, dt: float,
             target_w: float = 20.0) -> tuple[int, int]:
        # 1) PID 更新步长
        step_x = self.pid_x.update(dx, dt)
        step_y = self.pid_y.update(dy, dt)

        # 2) 远距离小目标降低增益
        precision_boost = 1.0
        if target_w < 60:
            precision_boost = 0.45 + 0.55 * (max(12, target_w) - 12) / 48.0

        # 3) 自适应跟枪增益（0.75 ~ 1.35）
        dist = math.hypot(dx, dy)
        speed_factor = math.hypot(step_x, step_y)
        excitation = dist + speed_factor * 1.5
        gain_scale = 0.75 + 0.60 * (excitation ** 2) / (excitation ** 2 + 100.0)
        active_smooth = self.smooth * gain_scale

        move_x = step_x * active_smooth * 2.8 * precision_boost
        move_y = step_y * active_smooth * 2.8 * precision_boost

        # 4) 微动状态自动去噪（按距离自适应）
        if dist < 4.0:
            jitter_scale = 0.01
        elif dist < 12.0:
            jitter_scale = 0.08
        else:
            jitter_scale = 0.35

        move_x += self.ou_x.update() * jitter_scale
        move_y += self.ou_y.update() * jitter_scale

        # 5) 浮点残差累积
        total_x = move_x + self.residual_x
        total_y = move_y + self.residual_y

        # 6) 随机概率舍入
        fx = stochastic_round(total_x)
        fy = stochastic_round(total_y)
        self.residual_x = total_x - fx
        self.residual_y = total_y - fy

        if fx == 0 and fy == 0:
            return 0, 0

        # 7) 二阶渐进式软限速
        mv = max(abs(fx), abs(fy))
        max_limit = 12.0 if dist < 30.0 else 24.0
        if mv > max_limit:
            scale = max_limit * math.atan(mv / max_limit) / mv
            fx = stochastic_round(fx * scale)
            fy = stochastic_round(fy * scale)

        return fx, fy


# ----------------------------------------------------------------------
# 闭环仿真（与 tools/loop_sim.py 同一套指标）
# ----------------------------------------------------------------------
SCENARIOS = [
    ("静止40px", 40.0, 20.0, 0.0),
    ("静止80px", 80.0, 20.0, 0.0),
    ("静止160px", 160.0, 20.0, 0.0),
    ("甩枪300px", 300.0, 20.0, 0.0),
    ("横移300px/s", 80.0, 20.0, 300.0),
]


def run_66(start_err: float, target_w: float, target_v: float = 0.0,
           frames: int = 240, fps: float = 60.0, latency: int = 2,
           noise: float = 0.0, seed: int = 0) -> dict:
    """6.6 版闭环仿真。"""
    random.seed(seed)
    dt = 1.0 / fps
    mv = Mover66(smooth=0.5)

    true_pos = 0.0
    target_pos = start_err
    obs_q = deque([start_err] * max(1, latency), maxlen=max(1, latency))
    out_q = deque([0] * max(1, latency), maxlen=max(1, latency))

    flips = 0
    prev = None
    over = 0.0
    reach = None
    moves_after = 0
    settled = None

    for f in range(frames):
        obs = obs_q.popleft()
        if noise > 0:
            obs += (math.sin(f * 12.9898) * 43758.5453 % 1.0 - 0.5) * 2 * noise * 1.732

        mx, _ = mv.move(obs, 0.0, dt, target_w)

        if latency <= 0:
            applied = mx
        else:
            applied = out_q.popleft()
            out_q.append(mx)
        true_pos += applied
        target_pos += target_v * dt
        obs_q.append(target_pos - true_pos)

        e = target_pos - true_pos
        if prev is not None and prev * e < 0:
            flips += 1
        prev = e
        if target_v == 0.0 and e < 0:
            over = max(over, -e)
        if reach is None and abs(e) <= 1.0:
            reach = f
        if reach is not None and settled is None and f > reach + 6:
            settled = f
        if settled is not None and mx != 0:
            moves_after += 1

    final = target_pos - true_pos
    return {
        "reach": reach,
        "over": over,
        "flips": flips,
        "final": final,
        "moves_after": moves_after,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--latency", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    results = {}
    for (name, err0, tw, tv) in SCENARIOS:
        rs = [run_66(err0, tw, tv, latency=args.latency, seed=s)
              for s in range(args.seeds)]
        reaches = [r["reach"] for r in rs if r["reach"] is not None]
        results[name] = {
            "reach_ms_min": round(min(reaches) * 1000 / 60, 0) if reaches else None,
            "reach_ms_max": round(max(reaches) * 1000 / 60, 0) if reaches else None,
            "over_px": round(max(r["over"] for r in rs), 2),
            "flips": max(r["flips"] for r in rs),
            "final_px": round(max(abs(r["final"]) for r in rs), 2),
            "moves_after": max(r["moves_after"] for r in rs),
        }

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print("=" * 92)
    print(f"6.6 版基准线（8a20f6d / 2026-06-06）  延迟 {args.latency} 帧 / "
          f"{args.seeds} 个随机种子取最差值")
    print("=" * 92)
    print(f"  {'场景':<14} {'到位':>16} {'过冲':>9} {'翻转':>5} {'终值':>9} {'到位后位移':>10}")
    print("  " + "-" * 70)
    for name, d in results.items():
        rd = (f"{d['reach_ms_min']:.0f}-{d['reach_ms_max']:.0f}ms"
              if d["reach_ms_min"] is not None else "未到")
        print(f"  {name:<14} {rd:>16} {d['over_px']:8.1f}px {d['flips']:5d} "
              f"{d['final_px']:8.2f}px {d['moves_after']:10d}")

    print()
    print("说明：这些数字是重写验收的**下限**。")
    print("      新控制器任何一项比这里差，都必须停下来报告。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
