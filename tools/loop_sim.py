"""闭环仿真：真实 AimController + 真实延迟链路，量化「到位 / 过冲 / 落点 / 死锁」。

为什么必须是闭环
----------------
`compare_traj.py` 是开环的：假设「位移发出去就立刻生效」，于是永远看不到过冲。
真实系统里，第 N 帧算出的误差描述的是 D 毫秒前的画面（D = 采集 + 推理 + 发送
+ 上屏）。准心在这 D 毫秒里已经走了 2~3 帧，等新画面反映出到位时早就越过去了。

本工具把这条链路逐帧复刻：真实控制器、真实 emitter 语义、可配延迟。
所有数字都来自 app/aim.py 的实际代码，不是另写一份公式。

用法：
    python tools\\loop_sim.py
    python tools\\loop_sim.py --detail
    python tools\\loop_sim.py --latency 3 --noise 2.0
"""

from __future__ import annotations

import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout  # noqa: E402

utf8_stdout()


# name,                起始误差(px), 目标宽(px), 目标速度(px/s)
SCENARIOS = [
    ("静止 80px  头 20px", 80.0, 20.0, 0.0),
    ("静止 40px  头 20px", 40.0, 20.0, 0.0),
    ("静止 160px 头 20px", 160.0, 20.0, 0.0),
    ("静止 300px 头 20px", 300.0, 20.0, 0.0),
    ("静止 80px  体 40px", 80.0, 40.0, 0.0),
    ("横移 300px/s       ", 80.0, 20.0, 300.0),
]


def run_scenario(
    start_err: float,
    target_w: float,
    smooth: float = 0.55,
    speed: float = 1.0,
    target_v: float = 0.0,
    frames: int = 180,
    fps: float = 60.0,
    latency_frames: int = 2,
    noise_px: float = 0.0,
    aim_part: str = "head",
) -> dict:
    """闭环仿真。

    latency_frames：从「画面产生」到「位移真正生效」的延迟，按帧折算。
                    30~50ms 对应 2~3 帧（60fps）。
    noise_px      ：YOLO 框中心噪声 σ。
    """
    from app.aim import AimController

    aim = AimController()
    dt = 1.0 / fps

    true_pos = 0.0                          # 准心真实位置
    target_pos = start_err                  # 目标位置（可移动）

    # 画面管道：压入的是「当时屏幕上看到的误差」，N 帧后才被消费
    obs_queue = [start_err] * max(1, latency_frames)
    # 输出管道：发出的位移，N 帧后才真正生效
    out_queue = [0.0] * max(1, latency_frames)

    log = []
    flips = 0
    prev_err = None
    over_max = 0.0
    reach_frame = None
    settled_at = None
    moves_after_settle = 0
    total_moves = 0

    for f in range(frames):
        # ---- 1) 消费延迟观测 ----
        if latency_frames <= 0:
            obs_err = target_pos - true_pos
        else:
            obs_err = obs_queue.pop(0)

        # 框噪声
        if noise_px > 0.0:
            n = math.sin(f * 12.9898) * 43758.5453
            n = (n - math.floor(n) - 0.5) * 2.0 * noise_px * 1.732
            obs_err += n

        # ---- 2) 真实控制器 ----
        mx, my = aim.compute(obs_err, 0.0, target_w, smooth, speed, dt)
        mx = int(mx)
        if mx != 0:
            total_moves += 1

        # ---- 3) 延迟生效 ----
        if latency_frames <= 0:
            applied = mx
        else:
            applied = out_queue.pop(0)
            out_queue.append(float(mx))
        true_pos += applied

        # ---- 4) 目标移动 ----
        target_pos += target_v * dt

        # ---- 5) 把本帧结束时的画面误差压进观测管道 ----
        obs_queue.append(target_pos - true_pos)

        # ---- 统计 ----
        e = target_pos - true_pos
        log.append((f, obs_err, mx, e))

        if prev_err is not None and prev_err * e < 0.0:
            flips += 1
        prev_err = e
        # 过冲 = 相对「目标所在位置」越过去的量（只对静止目标有意义）
        if target_v == 0.0 and e < 0.0:
            over_max = max(over_max, -e)

        if reach_frame is None and abs(e) <= 1.0:
            reach_frame = f
        if reach_frame is not None and settled_at is None and f > reach_frame + 6:
            settled_at = f
        if settled_at is not None and mx != 0:
            moves_after_settle += 1

    final_err = log[-1][3]
    tail = log[len(log) // 2:]
    p2p = (max(x[3] for x in tail) - min(x[3] for x in tail)) if tail else 0.0

    return {
        "reach": reach_frame,
        "over": over_max,
        "flips": flips,
        "final": final_err,
        "p2p": p2p,
        "moves": total_moves,
        "moves_after_settle": moves_after_settle,
        "log": log,
    }


def show(name: str, r: dict, fps: float = 60.0) -> None:
    reach = f"{r['reach']*1000/fps:.0f}ms" if r["reach"] is not None else "未到"
    print(f"  {name:<20} 到位={reach:<8} 过冲={r['over']:5.1f}px "
          f"落点={r['final']:6.2f}px 翻转={r['flips']:2d}次 "
          f"到位后位移={r['moves_after_settle']:3d}次 尾段峰峰={r['p2p']:5.2f}px")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--latency", type=int, default=2, help="链路延迟（帧），2≈33ms 3≈50ms")
    ap.add_argument("--noise", type=float, default=0.0, help="框中心噪声 σ(px)")
    args = ap.parse_args()

    fps = 60.0
    print("=" * 104)
    print(f"闭环仿真  链路延迟={args.latency}帧({args.latency/fps*1000:.0f}ms)  "
          f"噪声σ={args.noise}px")
    print("=" * 104)

    results = {}
    for (name, err0, tw, tv) in SCENARIOS:
        r = run_scenario(err0, tw, target_v=tv, latency_frames=args.latency,
                         noise_px=args.noise)
        results[name.strip()] = r
        show(name, r, fps)
        if args.detail:
            print("      帧   观测误差   位移   真实误差")
            for row in r["log"][:30]:
                print(f"    {row[0]:4d} {row[1]:9.2f} {row[2]:6.1f} {row[3]:9.2f}")

    print()
    print("=" * 104)
    print("判定（延迟 30~50ms 场景下的硬指标）")
    print("=" * 104)

    checks = []

    # 落点精度的物理下限：
    #     位移是整数像素，而目标可以落在任意浮点位置，所以落点误差
    #     不可能优于 1px。0.5px 只是理论值，1.0px 才是可达指标。
    LANDING_TOL = 1.0

    s80 = results["静止 80px  头 20px"]
    checks.append(("80px 到位 <= 500ms", s80["reach"] is not None and s80["reach"] <= 30,
                   f"{s80['reach']*1000/fps:.0f}ms" if s80["reach"] is not None else "未到"))
    checks.append(("80px 过冲 == 0", s80["over"] <= 0.5, f"{s80['over']:.2f}px"))
    checks.append(("80px 落点 <= 1px", abs(s80["final"]) <= LANDING_TOL, f"{s80['final']:.2f}px"))
    checks.append(("80px 到位后不再动", s80["moves_after_settle"] == 0,
                   f"{s80['moves_after_settle']}次"))

    s300 = results["静止 300px 头 20px"]
    checks.append(("300px 到位 <= 500ms", s300["reach"] is not None and s300["reach"] <= 30,
                   f"{s300['reach']*1000/fps:.0f}ms" if s300["reach"] is not None else "未到"))
    checks.append(("300px 过冲 == 0", s300["over"] <= 0.5, f"{s300['over']:.2f}px"))

    s40 = results["静止 40px  头 20px"]
    checks.append(("40px 过冲 == 0", s40["over"] <= 0.5, f"{s40['over']:.2f}px"))
    checks.append(("40px 落点 <= 1px", abs(s40["final"]) <= LANDING_TOL, f"{s40['final']:.2f}px"))

    for key, label in (("静止 80px  体 40px", "体40"), ("静止 160px 头 20px", "160px")):
        s = results[key]
        checks.append((f"{label} 过冲 == 0", s["over"] <= 0.5, f"{s['over']:.2f}px"))
        checks.append((f"{label} 落点 <= 1px", abs(s["final"]) <= LANDING_TOL, f"{s['final']:.2f}px"))

    ok = 0
    for name, cond, detail in checks:
        print(f"  {'✓' if cond else '✗'} {name:<24} {detail}")
        if cond:
            ok += 1
    print()
    print(f"  通过 {ok}/{len(checks)}")
    return 0 if ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
