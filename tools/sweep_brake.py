"""参数扫描：为「0 过冲 + 0.5 秒内到位」找 OBS_GAIN / MAX_FRACTION 的最优组合。

用法：
    python tools\\sweep_brake.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout  # noqa: E402

utf8_stdout()

import app.aim as A  # noqa: E402
from tools.loop_sim import SCENARIOS, run_scenario  # noqa: E402


def main() -> int:
    print("=" * 108)
    print("扫描 OBS_GAIN × MAX_FRACTION（延迟 2 帧 = 33ms，静止目标）")
    print("=" * 108)
    print(f"  {'OBS':>5} {'FRAC':>5}  " + "  ".join(f"{c[0][:8]:>8}" for c in SCENARIOS[:5])
          + "   最大过冲  最长到位")

    best = None
    for obs_gain in (0.4, 0.5, 0.6, 0.7, 0.85, 1.0):
        for frac in (0.55, 0.72, 0.85, 1.0):
            A.OBS_GAIN = obs_gain
            A.MAX_FRACTION = frac
            overs = []
            reaches = []
            for (_, err0, tw, tv) in SCENARIOS[:5]:
                r = run_scenario(err0, tw, target_v=tv, latency_frames=2)
                overs.append(r["over"])
                reaches.append(r["reach"] if r["reach"] is not None else 999)
            mo = max(overs)
            mr = max(reaches)
            print(f"  {obs_gain:5.2f} {frac:5.2f}  "
                  + "  ".join(f"{o:8.1f}" for o in overs)
                  + f"   {mo:8.1f}  {mr*1000/60:7.0f}ms")
            score = mo * 100 + mr
            if best is None or score < best[0]:
                best = (score, obs_gain, frac, mo, mr)

    print()
    print("=" * 108)
    print(f"最优：OBS_GAIN={best[1]:.2f}  MAX_FRACTION={best[2]:.2f}  "
          f"最大过冲={best[3]:.1f}px  最长到位={best[4]*1000/60:.0f}ms")
    print("=" * 108)
    return 0


if __name__ == "__main__":
    sys.exit(main())
