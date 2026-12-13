"""瞄准控制器：纯计算，无副作用，可单测。

★★★ 本文件是 6.6 版算法的移植（v7） ★★★

为什么要移植
------------
用户实测 6.6 版（`E:\\Temp\\aimbot` commit `8a20f6d`，2026-06-06 19:50）
「用着很舒服」。经过多轮尝试，结论是：

    在「纯比例控制 + 链路延迟」这个结构下，
        **增益 × 延迟 = 过冲幅度**

    要让过冲像 6.6 一样只有 1px，增益就必须和它一样低（15.1%），
    而低增益和「收敛慢」是同一件事。想让轨迹更快，过冲必然变大。

    所以「比 6.6 快，同时过冲不比它大」在这套结构里无法同时成立。
    用户选择：**瞄准部分直接用 6.6 的算法**。

因此本文件的职责变了：
    不再追求「0 过冲 / 到位冻结」，而是**忠实复现 6.6 的手感**，
    同时保留新项目的工程外壳（ONNX 后端、配置校验、测试、打包）。

6.6 版的核心结构
----------------
    PythonAdaptivePID（kp=0.24, ki=0, kd=0）
        · 一阶低通平滑 dt（0.95 / 0.05）—— 消除线程调度抖动引起的 D 项震颤
        · 微分项 0.96 高阻尼低通 —— 隔离 YOLO 框跳变
        · 全局 smooth_factor = 0.45

    自适应跟枪增益 gain_scale（0.75 ~ 1.35）
        excitation = dist + speed × 1.5
        gain_scale = 0.75 + 0.60 × exc² / (exc² + 100)
        大偏差/快移动 → 增益拉高（1.35），贴住目标
        小偏差/慢移动 → 增益压低（0.75），防抖

    precision_boost（目标宽度 < 60px 时降增益）
        0.45 + 0.55 × (w - 12) / 48      —— 目标越窄越谨慎

    OU 噪声（theta=0.25, sigma=0.08），按距离自适应
        dist < 4px  → 0.01    锁定后几乎不颤
        dist < 12px → 0.08
        否则        → 0.35    大位移抖得明显，像人拉枪

    随机概率舍入（stochastic rounding）
        小数 0.3 → 30% 进位、70% 舍去。
        平均步长严格等于浮点值，但每帧都带随机性，
        不会出现「每帧正好 N 像素」的量化痕迹。

    二阶渐进软限速（atan）
        dist < 30px → 12px 上限，否则 24px。
        atan 是渐近的，实际放行到 limit × π/2 ≈ 1.57 倍，
        这正是 6.6「甩枪快但不突兀」的来源。

为什么 6.6 到位后还在动
-----------------------
实测（静止 80px，第 20 帧后）：

    帧  误差    位移
    20   8.00     1
    32   3.00     1
    34   3.00    -1     ← 反向
    37   3.00    -1
    41   2.00    -1     ← 反向
    58   1.00    -1

40 帧里 18 帧在 ±1px 内动。这是 OU 噪声 + 低增益的结果。

它有两个含义：
    · 好的一面：这是 6.6「舒服」的来源之一，而且天然破坏了
      「零方差」这个最容易被统计检出的机械特征。
    · 坏的一面：确实没有「锁死」。用户早期抱怨的
      「锁定后还在小范围抖」正是这个。

用户已确认**保留这个特性**（2026-12-05 对话）。

验收标准
--------
`docs/baseline_66_acceptance.md` + `tools/verify_vs_66.py`。
任何一项指标劣于 6.6 都必须停下来报告用户。
"""

from __future__ import annotations

import math
import random
from typing import Tuple

BASE_FPS = 60.0
DT_MIN = 1.0 / 240.0
DT_MAX = 1.0 / 20.0
# 6.6 版 mover.py 用 0.004 ~ 0.020 夹住平滑后的 dt，
# 这里保持一致（PID 内部会再夹一次）。
DT_CLAMP_LO = 0.004
DT_CLAMP_HI = 0.020

# ----------------------------------------------------------------------
# 6.6 版参数（逐项对齐，改动任何一项都会偏离基准）
# ----------------------------------------------------------------------
PID_KP = 0.24
PID_KI = 0.0
PID_KD = 0.0
PID_SMOOTH_FACTOR = 0.45

# dt 平滑：消除线程调度抖动引起的 D 项震颤
DT_SMOOTH_OLD = 0.95
DT_SMOOTH_NEW = 0.05
DT_SMOOTH_INIT = 0.008

# 微分项低通：0.96 高阻尼，隔离 YOLO 框跳变
RATE_SMOOTH_OLD = 0.96
RATE_SMOOTH_NEW = 0.04

# 自适应增益：0.75 ~ 1.35
GAIN_SCALE_MIN = 0.75
GAIN_SCALE_SPAN = 0.60
GAIN_SCALE_KNEE = 100.0     # exc² / (exc² + 100)
EXCITATION_SPEED_W = 1.5    # excitation = dist + speed × 1.5

# 输出倍率（6.6 的 2.8，与 kp/smooth_factor 一起决定最终增益）
OUTPUT_MULT = 2.8

# precision_boost：目标宽度 < 60 时降增益
PRECISION_W_MAX = 60.0
PRECISION_W_MIN = 12.0
PRECISION_MIN = 0.45

# OU 噪声
OU_THETA = 0.25
OU_SIGMA = 0.08
OU_DT = 0.01
OU_ALPHA = 0.35             # 输出一阶低通

# 噪声幅度按距离自适应
JITTER_NEAR = 0.01
JITTER_MID = 0.08
JITTER_FAR = 0.35
JITTER_NEAR_PX = 4.0
JITTER_MID_PX = 12.0

# 软限速（atan 渐近）
LIMIT_NEAR = 12.0
LIMIT_FAR = 24.0
LIMIT_NEAR_DIST = 30.0

# 输出死区：误差小于此值完全不发位移。
#
# ★ 2026-12-13 从 0.2 提到 2.0，修的是「准心已锁在目标上、人和目标都不动，
#   但光标仍高频抖动」的真实问题。
#
# 症状成因（两条叠加）：
#   1) OU 噪声在静止时仍输出 ±0.015 量级的残差，累积几十帧后触发
#      随机舍入进位 → ±1px 位移。实测误差恒为 0 时仍有 7.3% 的帧在动。
#   2) tracker 的 aim_hold_px=6.0 会把误差锁在死区边缘约 1.5px 处
#      （_smooth_point 在死区外每帧只向真值爬 35%，永远追不上），
#      这个 1.5px 偏置持续喂给控制器 → 50% 的帧输出 ±1px，方向来回翻转。
#
# 两条叠加 = 60Hz 的 ±1px 抖动，观感就是「像素很低的高频屏幕抖动」。
#
# 为什么阈值取 2.0 而不是 1.5：
#   hold 造成的偏置实测在 +1.48 ~ +1.93px 之间。阈值必须大于它，
#   否则误差刚好卡在死区外面，抖动照旧。
#
# 为什么不直接关 OU 噪声（JITTER_NEAR=0）：
#   关掉会让静止时变成「零方差」，这是比微抖更明显的机器特征
#   （之前分析过）。用死区挡掉抖动、保留 OU 状态演进，
#   既消除视觉抖动，又不会让轨迹变成完美直线。
DEAD_PX = 2.0

# 向后兼容别名（旧工具/测试还在用）
DEADZONE_PX = 1.0


class _PID:
    """6.6 版 PythonAdaptivePID 的等价实现。"""

    def __init__(self, kp: float = PID_KP, ki: float = PID_KI,
                 kd: float = PID_KD) -> None:
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.last_error: float | None = None
        self._sdt = DT_SMOOTH_INIT
        self._srate = 0.0

    def update(self, error: float, dt: float) -> float:
        # 1) 一阶低通平滑 dt
        self._sdt = DT_SMOOTH_OLD * self._sdt + DT_SMOOTH_NEW * dt
        dtc = max(DT_CLAMP_LO, min(DT_CLAMP_HI, self._sdt))

        if self.last_error is None:
            self.last_error = error

        # 2) P
        p_out = self.kp * error

        # 3) I（anti-windup）
        self.integral += error * dtc
        self.integral = max(-30.0, min(30.0, self.integral))
        i_out = self.ki * self.integral

        # 4) D（高阻尼低通）
        raw_rate = (error - self.last_error) / dtc
        self._srate = RATE_SMOOTH_OLD * self._srate + RATE_SMOOTH_NEW * raw_rate
        d_out = self.kd * self._srate

        self.last_error = error
        return PID_SMOOTH_FACTOR * (p_out + i_out + d_out)

    def reset(self) -> None:
        self.integral = 0.0
        self.last_error = None
        self._sdt = DT_SMOOTH_INIT
        self._srate = 0.0


class _OU:
    """Ornstein-Uhlenbeck 过程：模拟手部微颤。"""

    def __init__(self) -> None:
        self.state = 0.0
        self.smoothed = 0.0

    def update(self, rng: random.Random) -> float:
        e = rng.gauss(0.0, 1.0)
        self.state += (OU_THETA * (0.0 - self.state) * OU_DT
                       + OU_SIGMA * math.sqrt(OU_DT) * e)
        self.smoothed = (1 - OU_ALPHA) * self.smoothed + OU_ALPHA * self.state
        return self.smoothed

    def reset(self) -> None:
        self.state = 0.0
        self.smoothed = 0.0


class AimController:
    """6.6 版瞄准控制器（接口与新项目一致）。

    调用方（pipeline）每帧调用一次 compute(dx, dy, target_w, smooth, speed, dt)，
    拿回本帧要发送的整数位移。

    与 v6（精确落点 + 到位冻结）的接口完全相同，所以 pipeline / UI 不需要改。
    `smooth` 的语义与 6.6 一致：越小平滑系数越「快」，但 6.6 里它是乘数，
    实际是「越大越快」——见 compute 里的说明。
    """

    def __init__(self) -> None:
        self._rng = random.Random()
        self._pid_x = _PID()
        self._pid_y = _PID()
        self._ou_x = _OU()
        self._ou_y = _OU()
        self._residual_x = 0.0
        self._residual_y = 0.0
        self._fps = BASE_FPS
        # 平滑系数（与 6.6 的 config.SMOOTH_FACTOR 对应，运行中可由 UI 调整）
        self._smooth = 0.5

        # 诊断
        self.last_step = 0.0
        self.moving = False

    # ------------------------------------------------------------------
    def compute(
        self,
        dx: float,
        dy: float,
        target_w: float,
        smooth: float,
        speed: float,
        dt: float | None = None,
    ) -> Tuple[int, int]:
        """本帧应发送的整数位移。"""
        if dt is None:
            dt = 1.0 / self._fps
        dt = max(DT_MIN, min(DT_MAX, float(dt)))
        self._fps = 1.0 / dt

        dx = float(dx)
        dy = float(dy)
        self._smooth = max(0.05, min(1.0, float(smooth)))

        # ---- 1) PID 求步长 ----
        step_x = self._pid_x.update(dx, dt)
        step_y = self._pid_y.update(dy, dt)

        dist = math.hypot(dx, dy)
        speed_factor = math.hypot(step_x, step_y)

        # ---- 2) precision_boost：目标越窄增益越低 ----
        tw = max(8.0, float(target_w))
        precision_boost = 1.0
        if tw < PRECISION_W_MAX:
            precision_boost = (PRECISION_MIN
                               + (1.0 - PRECISION_MIN)
                               * (max(PRECISION_W_MIN, tw) - PRECISION_W_MIN)
                               / (PRECISION_W_MAX - PRECISION_W_MIN))

        # ---- 3) 自适应跟枪增益（0.75 ~ 1.35）----
        excitation = dist + speed_factor * EXCITATION_SPEED_W
        gain_scale = (GAIN_SCALE_MIN
                      + GAIN_SCALE_SPAN * (excitation ** 2)
                      / (excitation ** 2 + GAIN_SCALE_KNEE))
        active_smooth = self._smooth * gain_scale

        # speed 参数（新项目 UI 上的「速度」滑条）在 6.6 里没有；
        # 这里作为额外乘数，默认 1.0 时完全等价于 6.6。
        user_speed = max(0.1, min(5.0, float(speed)))

        move_x = step_x * active_smooth * OUTPUT_MULT * precision_boost * user_speed
        move_y = step_y * active_smooth * OUTPUT_MULT * precision_boost * user_speed

        # ---- 4) OU 噪声（按距离自适应）----
        if dist < JITTER_NEAR_PX:
            jitter_scale = JITTER_NEAR
        elif dist < JITTER_MID_PX:
            jitter_scale = JITTER_MID
        else:
            jitter_scale = JITTER_FAR

        move_x += self._ou_x.update(self._rng) * jitter_scale
        move_y += self._ou_y.update(self._rng) * jitter_scale

        self.moving = dist >= JITTER_MID_PX
        self.last_step = math.hypot(move_x, move_y)

        # ---- 4b) 输出死区：误差小到不用管时，直接不发 ----
        #
        # 这一步必须在「加 OU 噪声」之后、舍入之前做：
        #   放在 OU 之前没用 —— 抖动主要来自 OU 残差累积后的随机舍入；
        #   放在舍入之后太晚 —— 残差已经累积进去了，会持续溢出成 ±1px。
        #
        # 判据用 dist（原始误差）而不是 move_x/move_y：
        #   move_x 里混了 OU 噪声和增益，用它会受噪声影响，判据不稳。
        #   dist 是「准心离目标多远」的客观值，小于 2px 时人眼看不出差别，
        #   此时保持绝对静止比持续微调更好。
        if dist < DEAD_PX:
            # 残差清零：否则累积的残差会在死区外突然释放成一个大跳
            self._residual_x = 0.0
            self._residual_y = 0.0
            return 0, 0

        # ---- 5) 浮点残差累积（消灭极近距离的整型截断死区）----
        total_x = move_x + self._residual_x
        total_y = move_y + self._residual_y

        # ---- 6) 随机概率舍入 ----
        fx = self._stochastic_round(total_x)
        fy = self._stochastic_round(total_y)
        self._residual_x = total_x - fx
        self._residual_y = total_y - fy

        if fx == 0 and fy == 0:
            return 0, 0

        # ---- 7) 二阶渐进软限速（atan 渐近）----
        peak = max(abs(fx), abs(fy))
        limit = LIMIT_NEAR if dist < LIMIT_NEAR_DIST else LIMIT_FAR
        if peak > limit:
            scale = limit * math.atan(peak / limit) / peak
            fx = self._stochastic_round(fx * scale)
            fy = self._stochastic_round(fy * scale)

        return fx, fy

    # ------------------------------------------------------------------
    def _stochastic_round(self, val: float) -> int:
        """随机概率舍入：小数 0.3 → 30% 概率进位、70% 舍去。"""
        frac, integer = math.modf(val)
        if frac == 0.0:
            return int(integer)
        prob = abs(frac)
        sign = 1.0 if val >= 0 else -1.0
        if self._rng.random() < prob:
            return int(integer + sign)
        return int(integer)

    # ------------------------------------------------------------------
    # 兼容旧接口（v6 的调用方可能会用到）
    # ------------------------------------------------------------------
    def set_brake(self, px: float) -> None:
        """兼容旧接口（6.6 算法没有刹车区）。"""
        return

    @property
    def frozen(self) -> bool:
        """兼容旧接口。6.6 算法没有「冻结」概念，永远返回 False。"""
        return False

    def reset(self) -> None:
        """丢失目标 / 换人 / 停止时调用。"""
        self._pid_x.reset()
        self._pid_y.reset()
        self._ou_x.reset()
        self._ou_y.reset()
        self._residual_x = 0.0
        self._residual_y = 0.0
        self.last_step = 0.0
        self.moving = False
