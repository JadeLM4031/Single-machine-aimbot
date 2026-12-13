"""锁定状态机：头身配对 + 目标保持 + 行为拟人 + 时序预测。

这是整个项目「丝滑 + 安全」的核心，把原先散落在 ui.py 的 137 行嵌套逻辑
收敛成一个独立、可单测的状态机。

对外只有两个方法：
    targets, locked = tracker.update(detections, now, triggered)
    pt             = tracker.aim_point(locked, part, now, dt)

内部承担：
1. 头身配对（IoU + 解剖学约束，不再用 200px 硬半径）
2. 目标保持（上一帧锁定的目标优先延续，避免频繁跳）
3. 切换反应延迟（丢失目标后 110~190ms 不锁新目标）
4. 开火前反应时间（新锁定后 150~250ms 增益缓升）
5. 时序预测（每个目标用 EMA 估速，瞄准点按固定提前时间外推）

刻意不做的事：
- 弹道/下坠查表：通用方案不做，交给使用者按游戏自己接
- 锁定微漂移：实测被 round() 量化成 60Hz ±1px 方波，比绝对静止更像机器
- 弹着点离散：固定偏置造成永久偏离，且与死区互相拉扯产生跳变

为什么旧的「速度前馈」失败、新的预测能做：
    旧实现用相邻两帧差分估速，1px 检测抖动 / 1/60s = 60px/s 的假速度，
    而且它把速度直接叠加到本帧位移上，误差随帧数累积放大。
    新实现：(1) EMA 低通把单帧跳变压成 alpha 倍；
            (2) 外推量 = 速度 × 固定 lead 时间，是绝对量不是增量，不会累积；
            (3) 外推量单独限幅（max_lead_px），根治「预测飞出去」。
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config
from .modelspec import ModelSpec, build_spec
from .types import Detection, Point, Target

# 头部瞄准点的水平校正参数
#
# 为什么需要校正：
#     人物侧身/被遮挡时，YOLO 的头部框会偏向露出的一侧（比如只露耳朵），
#     框中心就落在耳朵附近。如果直接用框中心当瞄准点，准心会停在耳朵上
#     而不是头部中心 —— 游戏里表现就是「锁到肩膀上方/耳朵附近就不动了」。
#
# 校正依据：人头在身体上一定是居中的（不管朝哪边），
# 所以用身体框的水平中线作为「人真正的位置」。
#
# ---- HEAD_CORRECT_GAIN ----
#
# 取值 0.70（老项目实测值），不是 1.0。
#
# 为什么不能取 1.0（这个坑实测踩过）：
#     1.0 意味着瞄准点**完全**等于身体框中线。但身体框本身也有噪声，
#     而且头框与身体框的噪声是独立的 —— 完全跟随中线等于把身体框的
#     全部噪声注入瞄准点，同时丢掉了头框的定位信息。
#     实测（4000 样本，σ_out 单位 px）：
#         noise=4:  纯头框 4.02 → gain=1.0 时 4.07（无改善）
#         noise=8:  纯头框 8.03 → gain=1.0 时 7.92（无改善）
#     而 gain=0.7 时：noise=4 → 3.11，noise=8 → 5.98（明显降噪）。
#
#     原因：0.7 是头框与身体中线的**加权平均**，两个独立噪声源
#     平均后方差下降，等效于一次天然低通。1.0 则完全丢弃头框信息。
#
# 换句话说：0.7 既校正了侧身偏移，又顺带降了噪；1.0 只有前者。
HEAD_MAX_PULL = 0.60
# HEAD_CORRECT_GAIN：校正强度。0.70 = 头框与身体中线加权平均。
HEAD_CORRECT_GAIN = 0.70

# 身体瞄准点在身体框内的垂直位置（0 = 框顶，1 = 框底）。
#
# 取 0.35：身体框通常从肩膀/头顶开始到腰或膝，0.35 处大致是
# 上胸/胸腔中心 —— 避开头部，又比腰腹更容易命中。
#
# 旧公式是「头底往下 0.95 个头高」，按 20px 头算只往下 19px，
# 落在脖子附近，选「身体」几乎和选「头」没区别（用户实测反馈过）。
BODY_AIM_RATIO = 0.35

# ---- 估算头部（单类模型专用）------------------------------------------
#
# 背景：person 类模型只框整个人，没有头框。为了打狙能瞄头，按人体解剖
# 比例从整个人框反推头部位置。这是**猜**，不是检测，精度远不如真头框。
#
# 成年人站立时的头身比（从框顶往下，占框高比例）：
#     头顶        0.000
#     眼睛        0.060
#     下巴/头底   0.125
#     肩线        0.180
#
# 取 0.06 作为瞄准点（眼睛高度）：爆头判定区通常覆盖眉骨到鼻尖，
# 眼睛高度是命中率最高的位置。0.125 是头底，再往下就是脖子。
EST_HEAD_RATIO = 0.06

# 估算头的宽度（占身体框宽的比例）。人体头宽约为肩宽的 1/3，
# 而肩宽约等于框宽，所以头宽 ≈ 0.33 × 框宽。取 0.35 稍宽一点，
# 因为 aim 的 precision 因子用它做小目标降增益，宁可略宽不要过窄。
EST_HEAD_W_RATIO = 0.35

# ---- 姿态守卫 ---------------------------------------------------------
#
# 只有「站立/半蹲」姿态下，头才在框顶往下 6% 的位置。
# 以下情况比例失效，宁可退回身体瞄准，也不要锁到空气：
#
#   趴下 / 蹲伏 / 只露上半身 → 框变得很扁（h/w 小）
#   全身拉得很长（第三人称远距离）→ 比例仍成立，可以放行
#
# 用高宽比判定：站立的人 h/w 通常 > 1.6，蹲着约 1.0~1.4，
# 趴着 < 0.8。取 1.30 作为下限，低于它不估算头。
EST_HEAD_MIN_ASPECT = 1.30

# 框太小的时候比例推算误差会被放大（框高 30px 时 6% 只有 1.8px，
# 框的 ±2px 噪声就能让头点偏到脖子）。低于这个高度不估算。
EST_HEAD_MIN_H = 36.0


def class_filter(spec: Optional[ModelSpec], target_mode: str) -> List[int]:
    """给检测器用的类别过滤列表。

    完全由模型的类别名推导，不硬编码任何 id。
    spec 为 None 或模式不存在时返回空列表（不检测任何东西）。
    """
    if spec is None:
        return []
    mode = spec.mode(target_mode) or spec.default_mode()
    return mode.classes if mode else []


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _Motion:
    """单个目标的运动估计：EMA 速度（像素/秒）。

    噪声分析：
        raw 速度 = Δp / Δt，Δt≈16.7ms 时 1px 抖动 → 60px/s 假速度；
        EMA(alpha) 把噪声压到 alpha 倍，alpha=0.25 → 15px/s，
        再被 lead 窗口（默认 40ms）折算成 0.6px 的外推抖动，肉眼不可见。
    """

    __slots__ = ("vx", "vy", "px", "py", "wx", "wy", "t", "n",
                 "_same_sign_x", "_same_sign_y", "history")

    def __init__(self) -> None:
        self.vx = 0.0
        self.vy = 0.0
        self.px = 0.0
        self.py = 0.0
        self.wx = 0.0
        self.wy = 0.0
        self.t = 0.0
        self.n = 0
        # 相邻帧增量与当前速度估计的「同号计数」，用于区分真移动与噪声
        self._same_sign_x = 0
        self._same_sign_y = 0
        # 最近 6 帧伪世界坐标位置，用于判断「位移是否单调推进」（真跑动判据）
        self.history: list = []

    def update(
        self,
        x: float,
        y: float,
        now: float,
        alpha: float,
        cam_dx: float = 0.0,
        cam_dy: float = 0.0,
    ) -> None:
        if self.n == 0:
            self.px, self.py = x, y
            self.wx, self.wy = x, y
            self.t, self.n = now, 1
            self.history.append((self.wx, self.wy))
            return
        dt = now - self.t
        # 帧间隔异常（暂停/卡顿后恢复）就不估速，避免一次巨大假速度
        if dt <= 1e-4 or dt > 0.2:
            self.px, self.py, self.t = x, y, now
            self.vx *= 0.5
            self.vy *= 0.5
            self.history.append((self.wx, self.wy))
            if len(self.history) > 6:
                self.history.pop(0)
            return

        sdx = x - self.px
        sdy = y - self.py
        self.px, self.py = x, y

        # 相机自运动解耦：
        # 画面坐标增量 sdx = 目标世界增量 - 准心旋转屏幕增量 (s * cam_dx)。
        # 当目标静止而准心主动拉枪时，sdx 与 cam_dx 严格异号，且 |sdx| = s * |cam_dx|。
        # 只要在 |cam_dx| >= 0.5 且异号回拉占主导时将世界增量置零，就能在任意游戏灵敏度下
        # 彻底杜绝「自己拉视角被误判成目标反向跑动」。
        if abs(cam_dx) >= 0.5:
            if sdx * cam_dx < 0.0 and abs(sdx) > max(5.0, 0.40 * abs(cam_dx)):
                wdx = 0.0
                self.vx *= 0.4
            else:
                wdx = sdx + cam_dx
        else:
            wdx = sdx

        if abs(cam_dy) >= 0.5:
            if sdy * cam_dy < 0.0 and abs(sdy) > max(5.0, 0.40 * abs(cam_dy)):
                wdy = 0.0
                self.vy *= 0.4
            else:
                wdy = sdy + cam_dy
        else:
            wdy = sdy

        self.wx += wdx
        self.wy += wdy

        ivx = wdx / dt
        ivy = wdy / dt
        a = max(0.02, min(1.0, float(alpha)))
        self.vx += a * (ivx - self.vx)
        self.vy += a * (ivy - self.vy)
        self.t = now
        self.n += 1
        self.history.append((self.wx, self.wy))
        if len(self.history) > 6:
            self.history.pop(0)

        SIGN_CAP = 6
        for axis, iv in (("x", ivx), ("y", ivy)):
            if axis == "x":
                v, c = self.vx, self._same_sign_x
            else:
                v, c = self.vy, self._same_sign_y
            if abs(iv) < 8.0:
                c = int(c * 0.5)
            elif v * iv > 0:
                c = c + 1 if c > 0 else 1
            else:
                c = -1 if c > 0 else c - 1
            c = max(-SIGN_CAP, min(SIGN_CAP, c))
            if axis == "x":
                self._same_sign_x = c
            else:
                self._same_sign_y = c

        # 同号不够 3 帧 → 认为速度不可信，强衰减
        if abs(self._same_sign_x) < 3:
            self.vx *= 0.5
        if abs(self._same_sign_y) < 3:
            self.vy *= 0.5

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def moving(self) -> bool:
        """目标是否「确实在动」—— 用最近几帧位移的单调性判断。

        ★ 为什么不能只看 speed
        -------------------------
        静止目标的框噪声经 EMA 后仍有 20~160px/s 的假速度，
        单靠 speed 阈值永远挡不住（实测噪声 σ=3px 时峰值 159px/s）。

        ★ 判据：真实移动的相邻帧位移同向且幅度接近；噪声方向随机。
            最近 6 帧里 >= 75% 的位移同向，且最近 3 帧每步都 >= 3px。
        """
        hist = self.history
        if len(hist) < 4:
            return False
        dxs = [hist[i][0] - hist[i - 1][0] for i in range(1, len(hist))]
        dys = [hist[i][1] - hist[i - 1][1] for i in range(1, len(hist))]
        n = len(dxs)
        if n < 3:
            return False
        mx = sum(dxs) / n
        my = sum(dys) / n
        same_x = sum(1 for v in dxs if v * mx > 0) / n if abs(mx) > 1e-9 else 0.0
        same_y = sum(1 for v in dys if v * my > 0) / n if abs(my) > 1e-9 else 0.0
        net_disp = math.hypot(hist[-1][0] - hist[0][0], hist[-1][1] - hist[0][1])
        ok_dir = (same_x >= 0.75 and abs(mx) >= 2.2) or \
                 (same_y >= 0.75 and abs(my) >= 2.2)
        return ok_dir and net_disp >= 2.6 * n

    def predicted(self, x: float, y: float, lead_s: float) -> Point:
        return (x + self.vx * lead_s, y + self.vy * lead_s)

    def reset(self) -> None:
        self.vx = self.vy = 0.0
        self.px = self.py = 0.0
        self.wx = self.wy = 0.0
        self.t = 0.0
        self.n = 0
        self._same_sign_x = 0
        self._same_sign_y = 0
        self.history.clear()


class TargetTracker:
    def __init__(self, cfg: Config, spec: Optional[ModelSpec] = None,
                 frame_size: int = 320) -> None:
        self.cfg = cfg
        self.spec = spec
        self.frame_size = int(frame_size)
        self._next_tid = 1
        self._locked: Optional[Target] = None
        self._locked_ts = 0.0
        self._reaction_until = 0.0
        self._lock_misses = 0
        self._head_miss_streak = 0
        self._engage_start = 0.0
        self._engage_until = 0.0
        # 可替换的随机源，测试时注入确定性实现（反应/开火延迟用）
        self._rng = random.Random()
        # tid -> 运动估计。只保留当前帧出现过的，防止无限增长
        self._motion: Dict[int, _Motion] = {}
        # 上一帧各目标的位置，用于按位置把旧 motion 继承给新 tid
        self._prev_pos: List[Tuple[float, float, int]] = []
        # 本帧与上一帧相对前帧已下发的鼠标位移（计数），用于解耦相机旋转与目标移动（含 1 帧上屏延迟覆盖）
        self._last_cam_delta: Tuple[float, float] = (0.0, 0.0)
        self._prev_cam_delta: Tuple[float, float] = (0.0, 0.0)
        # 瞄准点低通状态（仅在准心静止时抑制检测框高频噪声）
        self._smooth_pt: Optional[Point] = None
        self._smooth_tid: Optional[int] = None
        self._smooth_by_part: Dict[str, Point] = {}

        # ---- 诊断计数（只读，供 UI / 工具观察「锁定是否在跳」）----
        self.switch_count = 0
        self.last_jump = 0.0

    # ------------------------------------------------------------------
    def set_frame_size(self, size: int) -> None:
        self.frame_size = int(size)

    def set_spec(self, spec: Optional[ModelSpec]) -> None:
        """换模型时更新能力描述。"""
        self.spec = spec
        self.reset()

    def set_rng(self, rng: random.Random) -> None:
        self._rng = rng

    @property
    def locked(self) -> Optional[Target]:
        return self._locked

    @property
    def is_coast_frame(self) -> bool:
        """当前帧是否为单帧漏检容忍帧（目标框本帧未检出，仅保留旧锁，不应继续盲发位移）。"""
        return self._lock_misses > 0

    def reset(self) -> None:
        """清空所有锁定状态与运动估计（停止 / 换模型 / 清屏时调用）。"""
        self._locked = None
        self._locked_ts = 0.0
        self._reaction_until = 0.0
        self._lock_misses = 0
        self._head_miss_streak = 0
        self._engage_start = 0.0
        self._engage_until = 0.0
        self._motion.clear()
        self._prev_pos = []
        self._last_cam_delta = (0.0, 0.0)
        self._prev_cam_delta = (0.0, 0.0)
        self.switch_count = 0
        self.last_jump = 0.0
        self._smooth_tid = None
        self._smooth_pt = None
        self._smooth_by_part.clear()

    def reset_motion(self) -> None:
        """只清运动估计，保留锁定。帧间隔异常大时调用，防止 EMA 估出假速度。"""
        self._motion.clear()
        self._prev_pos = []
        self._last_cam_delta = (0.0, 0.0)
        self._prev_cam_delta = (0.0, 0.0)

    def _current_mode(self):
        if self.spec is None:
            return None
        return self.spec.mode(self.cfg.target_mode) or self.spec.default_mode()

    # ------------------------------------------------------------------
    def update(
        self,
        detections: List[Detection],
        now: float,
        triggered: bool,
        cam_delta: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[List[Target], Optional[Target]]:
        self._prev_cam_delta = self._last_cam_delta
        self._last_cam_delta = (float(cam_delta[0]), float(cam_delta[1]))
        mode = self._current_mode()
        head_cls = mode.head_class if mode else None
        body_cls = mode.body_class if mode else None

        targets = self._pair(detections, head_cls, body_cls)
        # 先按位置继承运动估计（带入本帧已发鼠标位移以解耦相机自运动）
        self._track_motion(
            targets,
            now,
            keep_tid=self._locked.tid if self._locked else None,
            cam_delta=self._last_cam_delta,
        )

        if not triggered:
            self._reset_lock()
            return targets, None

        # 1) 反应延迟窗口内一律不输出
        if now < self._reaction_until:
            return targets, None

        # 2) 尝试保持当前锁定
        if self._locked is not None:
            prev_locked = self._locked
            prev_center = prev_locked.center
            matched = self._match_locked(targets)
            if matched is not None:
                # 头部框偶发漏检保护：若上一帧有头而本帧只检出同目标身体框，
                # 在 2 帧内沿用头部相对身体框的位置比例与头宽，避免瞄准点突跳 15~20px。
                if prev_locked.has_head and not matched.has_head and self._head_miss_streak < 2:
                    self._head_miss_streak += 1
                    matched = self._preserve_head_from(prev_locked, matched)
                else:
                    self._head_miss_streak = 0

                old_tid = prev_locked.tid
                if matched.tid != old_tid:
                    self._rebind_motion(matched, old_tid, now)
                self.last_jump = math.hypot(matched.center[0] - prev_center[0],
                                            matched.center[1] - prev_center[1])
                if self.last_jump > max(8.0, matched.width * 0.8):
                    self.switch_count += 1
                self._locked = matched
                self._locked_ts = now
                self._lock_misses = 0
                return targets, matched
            self._lock_misses += 1
            if self._lock_misses <= 1 and targets:
                return targets, self._locked
            self._drop_lock(now)
            return targets, None

        # 3) 选新目标
        best = self._select(targets)
        if best is not None:
            self._locked = best
            self._locked_ts = now
            self._lock_misses = 0
            self._head_miss_streak = 0
            self._start_lock_session(best, now)
        return targets, best

    # ------------------------------------------------------------------
    def aim_point(self, target: Target, part: str, now: float, dt: float) -> Point:
        """瞄准点 = 部位点 + 真实目标速度 × 提前时间（限幅），准心静止时做框抖动抑制。"""
        base = target.point(part)
        cfg = self.cfg
        pt = base
        self._smooth_part_key = part

        if getattr(cfg, "predict_enable", True):
            mot = self._motion_for(target)
            if mot is not None and mot.n >= 2:
                lead_s = max(0.0, float(getattr(cfg, "lead_ms", 40))) / 1000.0
                dead = float(getattr(cfg, "lead_deadband", 12.0))
                same = max(abs(mot._same_sign_x), abs(mot._same_sign_y))
                if lead_s > 0.0 and mot.speed >= dead and (same >= 4 or mot.moving()):
                    px, py = mot.predicted(base[0], base[1], lead_s)
                    cap = max(4.0, min(
                        float(getattr(cfg, "max_lead_px", 28.0)),
                        max(6.0, target.part_size(part)) * 0.6,
                    ))
                    dx, dy = px - base[0], py - base[1]
                    mag = math.hypot(dx, dy)
                    if mag > cap:
                        s = cap / mag
                        px, py = base[0] + dx * s, base[1] + dy * s
                    pt = (px, py)

        return self._smooth_point(pt, target, dt)

    # ------------------------------------------------------------------
    def _smooth_point(self, pt: Point, target: Target, dt: float) -> Point:
        """瞄准点抗抖稳定器（严禁在相机主动移动时锁存旧屏幕坐标）。

        核心物理约束：
            `pt` 是以准心为中心的屏幕相对坐标，而不是世界绝对坐标！
            当鼠标正在输出位移（cam_moved=True）时，准心每帧都在旋转，
            静止目标在画面上的坐标每帧都会反向移动数十像素。
            若在此时锁存旧的 `_smooth_pt` 或用 0.25 的慢增益追赶，
            会把「几帧前的大误差」持续喂给控制器，必然导致严重过冲与大范围来回摆动。

            因此：
            1) 只要上一帧鼠标发出了实际位移（cam_moved=True），立即对齐当前 `pt`，零相位滞后；
            2) 当准心已停稳（cam_moved=False）且目标未跑动时，屏幕坐标与世界坐标等价，
               此时启用滞回锁存（hold_px），彻底冻结 YOLO 检测框 ±1~4px 的高频白噪声。
        """
        alpha = float(getattr(self.cfg, "aim_smooth", 1.0))
        hold_px = float(getattr(self.cfg, "aim_hold_px", 6.0))

        part_key = getattr(self, "_smooth_part_key", "head")
        state = self._smooth_by_part.get(part_key)

        def _commit(p: Point) -> Point:
            self._smooth_pt = p
            self._smooth_by_part[part_key] = p
            self._smooth_tid = target.tid
            return p

        if state is None:
            return _commit(pt)
        self._smooth_pt = state

        # 相机刚发生主动移动（含上一帧因显示延迟刚上屏的位移）：屏幕参考系已旋转，立即对齐当前 pt
        cam_moved = (
            math.hypot(self._last_cam_delta[0], self._last_cam_delta[1]) >= 0.5
            or math.hypot(self._prev_cam_delta[0], self._prev_cam_delta[1]) >= 0.5
        )
        if cam_moved:
            return _commit(pt)

        # 真跑动目标：直接透传，不引入跟随滞后
        mot = self._motion_for(target)
        if mot is not None and mot.n >= 5 and mot.moving():
            return _commit(pt)

        jump = math.hypot(pt[0] - self._smooth_pt[0], pt[1] - self._smooth_pt[1])
        if jump > max(20.0, target.width * 1.5):
            return _commit(pt)

        thr = min(hold_px, max(3.0, target.width * 0.22)) if hold_px > 0.0 else 0.0
        dvx = pt[0] - self._smooth_pt[0]
        dvy = pt[1] - self._smooth_pt[1]
        dev = math.hypot(dvx, dvy)
        if dev <= 1e-9:
            self._smooth_tid = target.tid
            return self._smooth_pt

        if thr > 0.0 and dev < thr:
            self._smooth_tid = target.tid
            # 关键：只有当锁存点已经落在准心死区内（< 3.1px），才完全冻结以彻底消除框噪声；
            # 若锁存点仍停在死区外（例如上一帧拉枪刚停下时采到了一个偏 +6px 的噪声尖峰），
            # 必须以温和 EMA 向真实均值收敛，绝不能把死区外的假偏差永久锁死！
            cx = cy = self.frame_size * 0.5
            dist_from_center = math.hypot(self._smooth_pt[0] - cx, self._smooth_pt[1] - cy)
            if dist_from_center <= 3.1:
                return self._smooth_pt
            return _commit((self._smooth_pt[0] + dvx * 0.35,
                            self._smooth_pt[1] + dvy * 0.35))

        # 相机静止时的越界平滑推进（抑制刚越过阈值边缘时的阶跃方波，但不过度滞后）
        PUSH_GAIN = 0.60
        excess = max(0.0, dev - thr)
        move = excess * PUSH_GAIN

        if alpha < 1.0:
            a = max(0.02, min(1.0, float(alpha)))
            dtc = max(1.0 / 240.0, min(1.0 / 20.0, float(dt)))
            k = 1.0 - (1.0 - a) ** (dtc * 60.0)
            move *= k

        if move <= 0.0:
            return _commit(self._smooth_pt)

        move = min(move, dev)
        ux, uy = dvx / dev, dvy / dev
        return _commit((self._smooth_pt[0] + ux * move,
                        self._smooth_pt[1] + uy * move))

    # ------------------------------------------------------------------
    def engagement_gain(self, now: float) -> float:
        """开火前反应时间：新锁定后的前 150~250ms 只给部分增益。

        人类「看到 → 识别 → 手跟上」有 150~250ms 的认知延迟。
        这段时间准心应当缓慢靠近，而不是瞬间到位。
        返回 0.0~1.0 的增益系数；不在 engage 窗口内时恒为 1.0。
        """
        if not self.cfg.engage_delay:
            return 1.0
        if self._engage_until <= 0.0:
            return 1.0
        total = max(1e-3, self._engage_until - self._engage_start)
        elapsed = now - self._engage_start
        if elapsed >= total:
            return 1.0
        progress = max(0.0, elapsed / total)
        lo = max(0.0, min(1.0, float(self.cfg.engage_gain_min)))
        # 线性从 lo 爬到 1.0，带一点缓入
        #
        # 注意：这个增益是乘在 speed 上的，不是乘在位移上。
        # 它只影响「追目标的速度」，不影响最终能否到位 ——
        # 增益低时准心照样会走过去，只是慢一点。
        #
        # 早期 engage_gain_min=0.30 + 150~250ms 窗口，叠加起来等于
        # 新锁定后的头 0.2 秒里准心只以 30% 速度爬行，观感就是
        # 「锁不住 / 反应慢半拍」。现在默认值已调到 0.75（见 config），
        # 只保留一点点「起手减速」的拟人感，不牺牲锁定体感。
        return lo + (1.0 - lo) * (progress * progress)

    # ------------------------------------------------------------------
    # 运动估计
    # ------------------------------------------------------------------
    def _track_motion(
        self,
        targets: List[Target],
        now: float,
        keep_tid: Optional[int] = None,
        cam_delta: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """给每个目标推进速度估计。新 tid 出生时按「位置就近」继承上一帧的估计。"""
        alpha = float(getattr(self.cfg, "predict_alpha", 0.25))
        prev = self._motion
        prev_pos = self._prev_pos
        self._motion = {}
        self._prev_pos = [(t.center[0], t.center[1], t.tid) for t in targets]
        cdx, cdy = float(cam_delta[0]), float(cam_delta[1])

        for t in targets:
            cx, cy = t.center
            mot = prev.get(t.tid if t.tid else -1)
            if mot is None and keep_tid is not None and prev.get(keep_tid) is not None:
                old_mot = prev[keep_tid]
                cam_span = (
                    math.hypot(cdx, cdy)
                    + math.hypot(self._prev_cam_delta[0], self._prev_cam_delta[1])
                ) * 2.0
                if math.hypot(cx - old_mot.px, cy - old_mot.py) <= max(60.0, t.width * 1.5) + cam_span:
                    mot = old_mot
            if mot is None and prev and prev_pos:
                best_d = float("inf")
                best_mot: Optional[_Motion] = None
                for ppx, ppy, ptid in prev_pos:
                    d = math.hypot(cx - ppx, cy - ppy)
                    if d < best_d:
                        best_d, best_mot = d, prev.get(ptid)
                if best_mot is not None and best_d <= max(60.0, t.width * 1.5):
                    mot = best_mot

            if mot is None:
                mot = _Motion()
            mot.update(cx, cy, now, alpha, cam_dx=cdx, cam_dy=cdy)
            self._motion[t.tid] = mot

    def motion_of(self, tid: int) -> Optional[_Motion]:
        return self._motion.get(tid)

    def _motion_for(self, target: Target) -> Optional[_Motion]:
        """取某个目标的运动估计。

        为什么不能只按 tid 查：
            locked.tid 与 _pair 新分配的 tid 是两套号，且改号时机会随分支而异。
            与其维护「谁在什么时候改号」这种脆弱约定，不如直接用位置找：
            锁定目标的位置在 _motion 对应的 _prev_pos 里一定存在。
        """
        mot = self._motion.get(target.tid)
        if mot is not None and mot.n >= 2:
            return mot
        cx, cy = target.center
        best_d = float("inf")
        best: Optional[_Motion] = None
        for (px, py, tid) in self._prev_pos:
            d = math.hypot(cx - px, cy - py)
            if d < best_d:
                best_d, best = d, self._motion.get(tid)
        if best is not None and best_d <= max(30.0, target.width * 0.5):
            return best
        return mot

    def _rebind_motion(self, target: Target, old_tid: int, now: float) -> None:
        """锁定目标的 tid 被改写后，把运动估计搬到新 tid 上。

        时序：_track_motion 刚按 _pair 分配的新号建了表，
        _match_locked 又把 matched.tid 改回 locked.tid。
        必须在改号之后把估计迁过来，否则 aim_point 按 tid 查不到 ——
        实测这一步漏掉时，锁定后的 motion 全是 None / n=1，预测完全失效。
        """
        src = self._motion.pop(target.tid, None)
        if src is not None:
            self._motion[old_tid] = src
        else:
            # 新号那边没有（例如只有单目标且刚复位），用锁定目标的现位置起一个
            src = self._motion.get(old_tid)
            if src is None:
                src = _Motion()
                src.update(*target.center, now, 1.0)
                self._motion[old_tid] = src

    # ------------------------------------------------------------------
    # 头身配对
    # ------------------------------------------------------------------
    def _pair(
        self,
        detections: List[Detection],
        head_cls: Optional[int],
        body_cls: Optional[int],
    ) -> List[Target]:
        heads = [d for d in detections if head_cls is not None and d.cls == head_cls]
        bodies = [d for d in detections if body_cls is not None and d.cls == body_cls]

        targets: List[Target] = []
        used_bodies: set = set()

        # 1) 有头：找最贴合的身体
        for h in heads:
            hx1, hy1, hx2, hy2 = h.box
            hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
            hw, hh = max(1.0, hx2 - hx1), max(1.0, hy2 - hy1)

            best_idx = -1
            best_score = -1.0
            for idx, b in enumerate(bodies):
                if idx in used_bodies:
                    continue
                bx1, by1, bx2, by2 = b.box
                bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
                bcx = (bx1 + bx2) * 0.5

                # 解剖学约束：头中心落在身体框顶部上方至上半段（兼容头框在肩颈框上方的模型），且水平不偏太多
                if not (by1 - 0.30 * bh <= hcy <= by1 + 0.60 * bh):
                    continue
                if abs(hcx - bcx) > 0.60 * bw:
                    continue

                # 身体框必须足够"包住"头
                if not (bx1 - 0.2 * bw <= hx1 and hx2 <= bx2 + 0.2 * bw):
                    continue

                # ★ 头身尺寸比约束（旧版缺失，是「配错人」的根因）
                #
                # 旧版只检查「头的位置是否落在身体上半段」，不检查尺寸比例。
                # 于是当画面里有「远处的头」和「近处的身体」时，
                # 远处的 18px 头会被配到近处的 150px 身体上 ——
                # 生成一个 150px 宽的怪物目标，每帧配对结果还在变：
                #
                #     f0: targets = [(153.0,147.8,w=147), (167.2,130.3,w=41), (120,w=18)]
                #     f2: targets = [(118.5,145.0,w=18),  (169.5,121.9,w=151)]
                #
                # 同一个头一会儿配到近身，一会儿单独成目标 ——
                # 瞄准点就在 153 / 169 / 120 之间来回跳，观感是剧烈晃动。
                #
                # 正常人物比例：头宽 ≈ 身体宽的 0.20 ~ 0.45（头高约 0.15 身高的 2 倍）。
                # 超出这个范围基本可以断定是「配错了」。
                hw_ = max(1.0, hx2 - hx1)
                bw_ = max(1.0, bw)
                head_ratio = hw_ / bw_
                if not (0.15 <= head_ratio <= 0.60):
                    continue

                iou = _iou(h.box, b.box)
                center_dist = math.hypot(hcx - bcx, hcy - (by1 + 0.15 * bh))
                norm_dist = center_dist / max(bw, bh)
                score = iou * 0.6 + max(0.0, 1.0 - norm_dist) * 0.4
                if score > best_score:
                    best_score, best_idx = score, idx

            if best_idx >= 0:
                used_bodies.add(best_idx)
                b = bodies[best_idx]
                targets.append(self._build(head=h, body=b))
            else:
                targets.append(self._build(head=h, body=None))

        # 2) 纯身体（无头类别，或没配上）
        for idx, b in enumerate(bodies):
            if idx in used_bodies:
                continue
            targets.append(self._build(head=None, body=b))

        return targets

    def _build(self, head: Optional[Detection], body: Optional[Detection]) -> Target:
        tid = self._allocate_tid()
        # 估算头宽度，只有「纯身体框 + 姿态可信」时才 > 0。
        # 其余分支保持 0，表示头部位置不是推算出来的。
        est_head_w = 0.0
        if head is not None and body is not None:
            hx1, hy1, hx2, hy2 = head.box
            bx1, by1, bx2, by2 = body.box
            hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
            hh = max(1.0, hy2 - hy1)
            hw = max(1.0, hx2 - hx1)

            # ---- 头部瞄准点的水平校正 ----
            #
            # 只用头部框中心是不行的：人物侧身/被遮挡时，YOLO 的头部框
            # 会明显偏向露出的一侧（比如只露耳朵那边），框中心就落在耳朵上。
            # 实测：身体框固定 x=[140,200]，头部框偏左 21px 时，
            # 瞄准点直接跟着偏 21px —— 游戏里就是「锁到耳朵上了」。
            #
            # 校正依据：人头在身体上一定是居中的（不管朝哪边），
            # 所以用身体框的水平中线作为「人真正的位置」，
            # 只在头部框偏离过大时才拉回来，避免破坏正常的头部跟随。
            #
            # 为什么要限幅（HEAD_MAX_PULL）：
            # 侧身时头部确实会偏离身体中线（最多约 1/3 个身体宽度），
            # 无限拉回会把侧身目标的头也拽到身体正中间，反而打偏。
            # 取 0.35 × 身体宽作为上限，覆盖绝大多数侧身幅度。
            bcx = (bx1 + bx2) * 0.5
            bw = max(1.0, bx2 - bx1)
            max_pull = bw * HEAD_MAX_PULL
            pull = max(-max_pull, min(max_pull, bcx - hcx))
            # 只在头部框「明显偏」时才校正，但校正量必须是**连续**的。
            #
            # ★ 旧版这里是硬阈值（if abs(diff) > hw*0.10: 全量校正 else: 不校正），
            # 造成一个隐藏的阶跃：
            #     偏移 1.9px（< 2px 阈值）→ 校正 0
            #     偏移 2.1px（> 阈值）     → 校正 0.7 × 2.1 = 1.5px
            # 框中心在阈值附近抖 ±0.2px，瞄准点就在 0 / 1.5px 之间跳 ——
            # 幅度不大但频率极高（每帧翻转），这正是「锁定后准心持续细碎抖动」。
            #
            # 改成 smoothstep 过渡：阈值附近校正量从 0 连续爬到 1，
            # 噪声级偏移（< 2px）几乎不校正，真实侧身偏移（> 8px）完整校正，
            # 中间没有跳变点。
            diff = bcx - hcx
            gate_lo = hw * 0.10          # 2px（头宽 20px）
            gate_hi = hw * 0.40          # 8px
            if abs(diff) <= gate_lo:
                aim_x = hcx
            else:
                u = min(1.0, (abs(diff) - gate_lo) / max(gate_hi - gate_lo, 1e-6))
                w_ = u * u * (3.0 - 2.0 * u)      # smoothstep
                aim_x = hcx + pull * HEAD_CORRECT_GAIN * w_

            bbox = (min(hx1, bx1), min(hy1, by1), max(hx2, bx2), max(hy2, by2))
            aim = (aim_x, hcy - hh * 0.12)        # 眉心
            neck = (hcx, hy2 + hh * 0.20)
            # ---- 身体瞄准点：取躯干中心 ----
            #
            # ★ 旧公式 `(hcx, hy2 + hh*0.95)` 是「头底往下 0.95 个头高」。
            # 按人头 20px 算，只往下 19px —— 落在脖子/锁骨位置，
            # 对真人模型等于「还是瞄头附近」，选身体几乎没有区别。
            #
            # 正确做法：用身体框算，取上半身中心。
            #     by1 + (by2 - by1) * 0.35
            # 即身体框从上往下 35% 处：避开头部，也不到腰腹。
            # 水平用身体框中线（躯干中心），比头部框更稳。
            chest = (bcx, by1 + (by2 - by1) * BODY_AIM_RATIO)
            conf = max(head.conf, body.conf)
            has_head = True
        elif head is not None:
            hx1, hy1, hx2, hy2 = head.box
            hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
            hh = max(1.0, hy2 - hy1)
            bbox = head.box
            # 与有身体框时保持同一垂直眉心基准，避免身体框闪烁导致垂直跳变
            aim = (hcx, hcy - hh * 0.12)
            neck = (hcx, hy2 + hh * 0.20)
            # 只有头框没有身体框：用头高估算躯干位置。
            # 人头约占身高 1/7，躯干中心大约在头底往下 1.2 个头高处，
            # 比旧的 0.95 更接近真实躯干，也不至于落到腿上。
            chest = (hcx, hy2 + hh * 1.20)
            conf = head.conf
            has_head = True
        else:
            assert body is not None
            bx1, by1, bx2, by2 = body.box
            bcx = (bx1 + bx2) * 0.5
            bw = max(1.0, bx2 - bx1)
            bh = max(1.0, by2 - by1)
            est = bh * 0.15
            bbox = body.box
            chest = (bcx, by1 + (by2 - by1) * BODY_AIM_RATIO)
            conf = body.conf

            # ---- 按人体比例推算头部 ----
            #
            # 只在姿态可信时估算，否则退回身体瞄准：
            #   1) 高宽比 >= EST_HEAD_MIN_ASPECT —— 站姿/半蹲才符合 0.06 的头身比
            #      趴下、蹲伏、只露上半身时框很扁，按比例算出来的「头」
            #      会落在框外或肩上，锁过去就是打空气。
            #   2) 框高 >= EST_HEAD_MIN_H —— 框太小时 6% 只有一两个像素，
            #      框本身 ±2px 的噪声就能把头点推到脖子上。
            #
            # 不满足时 aim 回退到身体上部（旧行为），has_head 仍为 False，
            # 下游的「头部保持」逻辑完全不受影响。
            aspect = bh / bw if bw > 0 else 0.0
            can_estimate = (aspect >= EST_HEAD_MIN_ASPECT
                            and bh >= EST_HEAD_MIN_H)
            if can_estimate:
                aim = (bcx, by1 + bh * EST_HEAD_RATIO)
                neck = (bcx, by1 + bh * 0.125)
                est_head_w = max(1.0, bw * EST_HEAD_W_RATIO)
            else:
                aim = (bcx, by1 + est * 0.25)
                neck = (bcx, by1 + est * 1.20)
            has_head = False

        x1, y1, x2, y2 = bbox
        # 各部位自身的宽度，供 aim 的精度因子使用。
        # 不能用整体 bbox 宽度近似：瞄头时头只有 20px，用 40px 的整体宽度
        # 会让 precision 因子从 0.69 变成 0.87，防过冲保护被削弱。
        if head is not None:
            head_w = float(max(1.0, (head.box[2] - head.box[0])))
        elif est_head_w > 0.0:
            # 估算头：用「框宽 × 头宽比」当作头宽，
            # 让 aim 的小目标降增益照常生效（否则会当成大目标，容易过冲）
            head_w = float(est_head_w)
        elif body is not None:
            # 纯身体框 + 姿态守卫拒绝估算（趴/蹲/框太小）。
            # 此时用户若仍选 head，瞄准点回退到身体上部，
            # 但头宽不能留 0 —— 0 会让 part_size 回退到整个框宽（可能 200px），
            # aim 误判成「远距大目标」，增益给满，容易过冲。
            # 按头宽比给一个保守值，保持小目标降增益。
            bw_ = max(1.0, body.box[2] - body.box[0])
            head_w = float(max(1.0, bw_ * EST_HEAD_W_RATIO))
        else:
            head_w = 0.0
        body_w = float(max(1.0, (body.box[2] - body.box[0]))) if body is not None else 0.0
        return Target(
            tid=tid,
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            head=(float(aim[0]), float(aim[1])),
            neck=(float(neck[0]), float(neck[1])),
            chest=(float(chest[0]), float(chest[1])),
            area=int(max(1.0, x2 - x1) * max(1.0, y2 - y1)),
            conf=float(conf),
            has_head=has_head,
            head_w=head_w,
            body_w=body_w,
            head_estimated=bool(est_head_w > 0.0),
        )

    # ------------------------------------------------------------------
    # 锁定维护
    # ------------------------------------------------------------------
    def _match_locked(self, targets: List[Target]) -> Optional[Target]:
        """保持锁定时挑候选 —— 「锁定粘性」的核心。

        ★ 为什么旧版会「在两个目标之间来回晃」（实测根因）
        ---------------------------------------------------
        旧版只按「离上一帧锁定位置最近」挑候选。画面里一旦有两个挨得近的
        目标（靶场靶子、双排、并排小兵、一个人+他的影子），检测框每帧的
        微小抖动就能让「谁更近」翻转：

            帧 N   : 目标 A 框中心 130  → 锁 A
            帧 N+1 : 目标 B 框中心 132，A 的框抖到 134 → 锁 B
            帧 N+2 : 又抖回去 → 锁 A

        实测真实视频（同一条连续段）：

            f72 cx=143.86   f73 cx=115.54   f74 cx=142.61   f75 cx=113.14
            f76 cx=145.95   f79 cx=130.37   f81 cx=113.75   f86 cx=158.78

        框中心在 113 / 130 / 146 / 158 之间来回跳 —— 每帧都在换人。
        方向翻转率 52%（真实静止目标应该接近 0%）。
        准心于是被拽着在两个点之间来回画线，这就是用户看到的「在原地区域乱晃」。

        ★ 修法：三重优先级，从「强证据」到「弱证据」
        ---------------------------------------------------
        1) 速度外推匹配（最强）：用上一帧的运动估计预测本帧位置，
           只有真正「时间上连续」的那个候选才落在预测点附近。
           这一步就足以把人 A 和人 B 分开，哪怕两者只差 5px。
        2) 位置匹配（次强）：预测不可用（首帧/刚跳变）时退回纯距离，
           半径收紧到 max(28, w*0.6) —— 不再用 45px 这种「够得着两个目标」的值。
        3) 尺寸+外观一致性（否决项）：尺寸比超阈值直接否决。

        并且引入 STICKY_MARGIN：候选必须比「原地不动」好出一截才允许换人，
        几乎相等的两个目标之间不做切换。
        """
        if self._locked is None or not targets:
            return None

        locked = self._locked
        lx, ly = locked.center
        cx = cy = self.frame_size * 0.5
        old_dist = math.hypot(lx - cx, ly - cy)

        # ---- 1) 速度外推：预测本帧「那个同一个人」应该出现在哪 ----
        mot = self._motion.get(locked.tid)
        pred_x, pred_y = lx, ly
        pred_ok = False
        if mot is not None and mot.n >= 2:
            speed = mot.speed
            # 只有确实在动才用外推，否则退化成位置匹配
            if speed > 10.0:
                px, py = mot.predicted(lx, ly, 1.0 / 60.0)
                # 外推量限幅：一帧最多推 1.2 个目标宽度，防跳变
                cap = max(18.0, max(locked.width, locked.height) * 1.2)
                dxp, dyp = px - lx, py - ly
                m = math.hypot(dxp, dyp)
                if m > cap:
                    dxp, dyp = dxp * cap / m, dyp * cap / m
                pred_x, pred_y = lx + dxp, ly + dyp
                pred_ok = True

        # ---- 2) 匹配半径：从 45px 收紧到 28px ----
        #
        # 旧值 max(45, size*0.85) 的问题：45px 在 320 窗口里是 14% 宽度，
        # 足够覆盖「并排两个目标」之间的距离，于是两个都能匹配上，
        # 谁先遍历到就锁谁 —— 每帧结果就随机。
        # 28px 仍然覆盖一帧内 60fps×1600px/s = 26px 的真实高速位移。
        base_r = max(28.0, max(locked.width, locked.height) * 0.60)
        cdx, cdy = self._last_cam_delta
        pcdx, pcdy = self._prev_cam_delta
        cam_mag = math.hypot(cdx, cdy) + math.hypot(pcdx, pcdy)
        if pred_ok:
            max_dist = base_r * 1.25 + cam_mag * 1.8
        else:
            max_dist = base_r + cam_mag * 1.8

        ref_base_x, ref_base_y = (pred_x, pred_y) if pred_ok else (lx, ly)
        # 覆盖 0~2 帧上屏延迟下的相机旋转反向屏幕偏移参考点
        refs = [(ref_base_x, ref_base_y)]
        if cam_mag >= 0.5:
            refs.append((ref_base_x - cdx, ref_base_y - cdy))
            refs.append((ref_base_x - pcdx, ref_base_y - pcdy))
            refs.append((ref_base_x - cdx - pcdx, ref_base_y - cdy - pcdy))

        best: Optional[Target] = None
        best_score = float("inf")
        for t in targets:
            tx, ty = t.center
            d = min(math.hypot(tx - rx, ty - ry) for rx, ry in refs)
            if d >= max_dist:
                continue

            # ★ 粘性折扣：与上一帧锁定目标「更像同一个人」的候选打折。
            #
            # 为什么要这么一层：即使做了外推和收紧半径，两个候选
            # 仍然可能都落在匹配圆内（并排很近 / 噪声很大时）。
            # 这时纯按距离挑，谁赢完全由这一帧的噪声决定 —— 又要跳。
            #
            # 用「尺寸一致度 × 位置一致度」做一个连续的打分，
            # 而不是二值判断：越像上一帧的目标，score 越低。
            size_match = 1.0 - min(1.0, abs(math.log(
                max(t.width, 1.0) / max(locked.width, 1.0))) / math.log(2.5))
            pos_match = 1.0 - min(1.0, d / max(max_dist, 1e-3))
            affinity = 0.5 * size_match + 0.5 * pos_match

            # 尺寸突变：降权而不是直接否决（见下方说明）
            ratio = max(t.width, 1.0) / max(locked.width, 1.0)
            size_penalty = 1.0
            if ratio > 2.0:
                size_penalty = 1.0 + min(3.0, ratio / 2.0 - 1.0) * 2.0
            elif ratio < 0.5:
                size_penalty = 1.0 + min(3.0, 0.5 / max(ratio, 1e-3) - 1.0) * 2.0

            # score = 距离 / (亲和度越低越被惩罚)
            score = d * size_penalty / max(0.25, affinity)

            # 朝向一致性（保留旧逻辑，但与距离合成为 score 而不是硬否决）
            if old_dist > 1e-3:
                new_dist = math.hypot(tx - cx, ty - cy)
                if new_dist > old_dist:
                    nx = (tx - cx) / max(new_dist, 1e-3)
                    ny = (ty - cy) / max(new_dist, 1e-3)
                    cos_sim = (nx * (lx - cx) + ny * (ly - cy)) / max(old_dist, 1e-3)
                    if cos_sim < math.cos(math.radians(55.0)):
                        score *= 1.8      # 严重降权而不是直接删（防误杀）

            if score < best_score:
                best_score, best = score, t

        if best is not None:
            best = self._reissue(best, locked.tid)
        return best

    def _select(self, targets: List[Target]) -> Optional[Target]:
        """选新目标。

        ★ 旧版为什么会在两个目标之间跳
        ---------------------------------
        旧版照抄老项目：score = raw / (1 + 0.00015 * min(area, 10000))。
        问题在分母：

            area= 1_000  →  boost = 1.15
            area= 5_000  →  boost = 1.75
            area=10_000  →  boost = 2.50

        一个贴脸的近目标（area 5000+）只要在 2.5 倍距离内，就能压过准心正跟前的
        另一个目标。两个面积相近、距离相近的目标之间，谁赢完全由「这一帧框多大」
        决定 —— 而框大小本身逐帧抖 ±10%。于是锁定在两者之间反复翻转。

        ★ 新的选靶判据（按优先级）
        ---------------------------------
        1) FOV 圈内的只看距离（不做面积加权）：准心旁边的人永远优先
        2) 距离相同（< 8px）时才用面积做 tie-breaker，且权重封顶 1.25x
        3) 已经锁定的目标不参与「重新选靶」（粘性由 _match_locked 负责）

        这不影响「贴脸优先」的原始意图：贴脸目标离准心天然更近，
        1) 就已经把它选出来了，不需要靠面积去放大。
        """
        if not targets:
            return None
        cx = cy = self.frame_size * 0.5
        fov = float(self.cfg.fov)
        part = self.cfg.aim_part

        scored = []
        for t in targets:
            px, py = t.point(part)
            raw = math.hypot(px - cx, py - cy)
            if raw > fov:
                continue
            scored.append((raw, t))
        if not scored:
            return None

        # 先按纯距离排序，只有近到分不出差别时才看面积
        scored.sort(key=lambda x: x[0])
        best_raw, best = scored[0]
        for raw, t in scored[1:]:
            if raw - best_raw > 8.0:
                break
            # 距离差 < 8px：面积大（更近/更大）的赢，权重封顶 1.25x
            a_old = 1.0 + 0.00015 * min(best.area, 10000)
            a_new = 1.0 + 0.00015 * min(t.area, 10000)
            a_old = min(a_old, 1.25)
            a_new = min(a_new, 1.25)
            if raw / a_new < best_raw / a_old:
                best_raw, best = raw, t

        # 新目标必须拿一个全新的 tid，不能复用已释放的编号
        return self._reissue(best, self._allocate_tid())

    def _allocate_tid(self) -> int:
        tid = self._next_tid
        self._next_tid += 1
        return tid

    def _reissue(self, t: Target, tid: int) -> Target:
        if t.tid == tid:
            return t
        return Target(
            tid=tid,
            bbox=t.bbox,
            head=t.head,
            neck=t.neck,
            chest=t.chest,
            area=t.area,
            conf=t.conf,
            has_head=t.has_head,
            head_w=t.head_w,
            body_w=t.body_w,
            head_estimated=t.head_estimated,
        )

    def _start_lock_session(self, target: Target, now: float) -> None:
        # 开火前反应时间窗口
        if self.cfg.engage_delay:
            lo = max(0, int(self.cfg.engage_ms_min)) / 1000.0
            hi = max(lo, int(self.cfg.engage_ms_max)) / 1000.0
            span = self._rng.uniform(lo, hi)
            self._engage_start = now
            self._engage_until = now + span
        else:
            self._engage_start = 0.0
            self._engage_until = 0.0

    @staticmethod
    def _preserve_head_from(prev: Target, cur: Target) -> Target:
        """头部框单帧漏检时，用上一帧头部相对外包框的比例推算本帧头部点与头宽。"""
        px1, py1, px2, py2 = prev.bbox
        cx1, cy1, cx2, cy2 = cur.bbox
        pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
        cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
        pcx = (px1 + px2) * 0.5
        ccx = (cx1 + cx2) * 0.5
        rx = (prev.head[0] - pcx) / pw
        ry = (prev.head[1] - py1) / ph
        hx = ccx + rx * cw
        hy = cy1 + ry * ch
        hw = prev.head_w * (cw / pw) if prev.head_w > 0 else cur.head_w
        return Target(
            tid=cur.tid,
            bbox=cur.bbox,
            head=(float(hx), float(hy)),
            neck=cur.neck,
            chest=cur.chest,
            area=cur.area,
            conf=cur.conf,
            has_head=True,
            head_w=float(hw),
            body_w=cur.body_w,
            head_estimated=cur.head_estimated,
        )

    def _drop_lock(self, now: float) -> None:
        self._locked = None
        self._lock_misses = 0
        self._head_miss_streak = 0
        self._engage_start = 0.0
        self._engage_until = 0.0
        self._smooth_pt = None
        self._smooth_tid = None
        self._smooth_by_part.clear()
        if self.cfg.reaction_delay:
            lo = max(0, int(self.cfg.reaction_ms_min)) / 1000.0
            hi = max(lo, int(self.cfg.reaction_ms_max)) / 1000.0
            self._reaction_until = now + self._rng.uniform(lo, hi)
        else:
            self._reaction_until = 0.0

    def _reset_lock(self) -> None:
        self._locked = None
        self._reaction_until = 0.0
        self._lock_misses = 0
        self._head_miss_streak = 0
        self._engage_start = 0.0
        self._engage_until = 0.0
        self._smooth_pt = None
        self._smooth_tid = None
        self._smooth_by_part.clear()
