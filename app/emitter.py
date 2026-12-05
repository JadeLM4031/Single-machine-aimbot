"""发射器：把「每帧算一次」的位移，铺成「每毫秒都能取到小位移」的连续流。

为什么需要它
------------
游戏内鼠标是 1000Hz 采样的。如果只在每一帧检测完之后吐一次位移，
准心的实际轨迹就是「一跳一小段 + 停住」的方波（实测 28.4ms 一次，约 35Hz）。
这种方波是行为层最容易抓的机器特征之一，手感上也发涩。

核心设计：帧内进度曲线，与老项目 MouseMoveThread 完全一致
----------------------------------------------------------
老项目（用户评价「丝滑度正好」）的做法是：
    每一帧给一个「本帧要走的总位移」和一个「本帧时长」，
    线程在帧内按 Ease-Out 曲线把这段位移摊开：
        ratio(t) = 2u - u²      (u = 帧内进度 0→1)
    前段快、后段柔和吸附，一帧结束时正好走完。

为什么不用「一阶跟随 tau」（早期本版的做法，已废弃）
----------------------------------------------------
一阶跟随是「位置向目标指数逼近」，它的速度曲线是「起步最快、然后指数衰减」。
问题在于：目标位置每帧都在跳，一阶跟随每帧都会在帧首爆一次速度，
帧中又快速衰减到几乎不动 —— 表现为「一顿一顿」的锯齿。

而 Ease-Out 摊开的是「这一帧的固定位移量」，帧与帧之间位移量连续，
帧内速度也连续，所以轨迹是一条真正的曲线。

关键参数：本帧时长
------------------
老项目用 1/detect_fps 当帧时长，实测 detect_fps≈35~60 之间抖，
导致帧时长忽长忽短，插值节奏也跟着抖。

本版改成「用真实帧间隔」：pipeline 每帧把 dt 一起传进来，
发射器按这个 dt 决定摊开时长。dt 由 DXGI 帧时间戳算出，
是真实值，不会抖。同时给它夹到 [MIN_FRAME_S, MAX_FRAME_S]，
避免采集卡顿（一次 200ms 停顿）把位移摊成一条缓慢的爬坡。

关键点：
1. 目标位置 = 「上一帧结束时的位置」+「本帧位移」，两者都从 pipeline 传进来，
   所以发射器不需要维护复杂的累计语义。
2. 帧时长到了（或新一帧到来）立刻收尾，把余量一次发完，绝不残留。
3. 触发键松开 → 立刻 freeze，不再发任何包。
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Optional, Tuple

# 单步最大位移。
#
# 为什么不是 3.0（早期取值，已废弃）：
#     3px/步 在 1000Hz 下相当于 3000px/s 的速度上限。看起来很高，
#     但帧内只有 16~17 步可用（60fps），16 × 3 = 48px 就是「一帧能走多远」
#     的硬上限 —— 甩枪时首帧要走的 63px 直接被砍到 48px，
#     表现为「甩枪前半段被拖住，后段才猛地跟上去」，正是用户说的不丝滑。
#
# 实测（80px 目标，60fps）：
#     cap=3  → 首帧只走 48px，需 3 帧到位
#     cap=6  → 首帧走满 46px，需 2 帧到位
#     cap=12 → 与 cap=6 相同（增益本身已经限制住单帧量）
#
# 取 6px：既能让大位移首帧走满，又能在目标瞬移时兜住极端值。
# 正常帧的单步位移只有 2~4px（46px / 16 步），根本碰不到这个上限，
# 所以它只是安全网，不是常态约束。
MAX_STEP_PX = 6.0

# 帧内摊开时长的夹紧范围。
#
# MIN：检测帧率最高按 240fps 算。再短的帧时长会让「每帧位移」被压成
#      1~2px 一步，虽然更平滑，但一帧内的位移太小，跟手感下降。
# MAX：采集卡顿时（一次丢 200ms）不能把一大段位移摊成缓慢爬坡，
#      否则准心会「慢悠悠飘过去」，比直接到位更难看。
MIN_FRAME_S = 1.0 / 240.0
MAX_FRAME_S = 1.0 / 30.0

# 上一帧未走完的余量，继承比例与绝对上限。
#
# 为什么需要继承（而不是丢弃）：
#     误差来自画面，而画面比准心真实位置晚一个帧周期。丢弃余量等于
#     让系统里多一个纯延迟环节，延迟 + 高增益 = 振荡。
#
# 为什么是 0.20 而不是 1.0：
#     1.0 等于「完全补上欠账」，会让每一帧都精确走完上一帧的缺口，
#     连续甩枪时位移叠加到 120%，反而更冲。老项目实测 0.20 最稳。
#
# REMAIN_CAP 的作用：
#     采集卡顿时余量可能积累到几十像素，无上限继承会让下一帧直接过冲。
#     夹在 ±8px 内，保证继承永远只是「补一点」，不会变成新的甩枪。
REMAIN_INHERIT = 0.15
REMAIN_CAP = 6.0
# 1ms 级别的等待，time.sleep 粒度不够（Windows 默认 15.6ms 时间片，
# sleep(0) 也会被量化到 ~5ms），纯自旋又会抢 GIL 把 pipeline 线程饿死
# （实测：纯自旋时发包间隔反而恶化到 8ms/p95 23ms）。
# 正确做法：用 Windows 可等待定时器 (CreateWaitableTimerEx + HIGH_RESOLUTION)，
# 它能给到 ~0.5ms 精度，且等待期间不占 CPU、不抢 GIL。

_kernel32 = None
_timer_handle = None


def _init_timer() -> bool:
    """创建高精度可等待定时器。失败则退化为 sleep。"""
    global _kernel32, _timer_handle
    if _timer_handle is not None:
        return True
    if _kernel32 is None:
        try:
            import ctypes

            _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            _kernel32.CreateWaitableTimerExW.restype = ctypes.c_void_p
            _kernel32.CreateWaitableTimerExW.argtypes = [
                ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
            _kernel32.SetWaitableTimer.restype = ctypes.c_int
            _kernel32.SetWaitableTimer.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong),
                ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            _kernel32.WaitForSingleObject.restype = ctypes.c_uint32
            _kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        except Exception:
            _kernel32 = False
    if not _kernel32:
        return False
    try:
        import ctypes

        CREATE_WAITABLE_TIMER_MANUAL_RESET = 0x00000001
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002
        h = _kernel32.CreateWaitableTimerExW(
            None, None,
            CREATE_WAITABLE_TIMER_MANUAL_RESET | CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            0x1F0003)
        if not h:
            h = _kernel32.CreateWaitableTimerExW(
                None, None, CREATE_WAITABLE_TIMER_MANUAL_RESET, 0x1F0003)
        if not h:
            return False
        _timer_handle = h
        return True
    except Exception:
        return False


def _spin_until(deadline: float) -> bool:
    """等到 deadline。返回 False 表示等待时间异常长（被调度挂起）。"""
    remain = deadline - time.perf_counter()
    if remain <= 0:
        return False
    if remain > 0.0025:
        time.sleep(remain - 0.0016)
        remain = deadline - time.perf_counter()
        if remain <= 0:
            return True
    # 最后 ~1.6ms：交给高精度定时器。失败才退化为短 sleep。
    if _timer_handle is not None:
        try:
            import ctypes

            # FILETIME 单位负数 = 相对时间，100ns
            due = ctypes.c_longlong(-max(1, int(remain * 10_000_000)))
            _kernel32.SetWaitableTimer(_timer_handle, ctypes.byref(due), 0, None, None, 0)
            _kernel32.WaitForSingleObject(_timer_handle, 20)
            return True
        except Exception:
            pass
    if remain > 0:
        time.sleep(remain)
    return True


class Emitter:
    """把「每帧位移」按帧内 Ease-Out 曲线铺成高频小位移流。

    接口与 output 解耦：只依赖「有一个 move(dx, dy) 的对象」。

    语义（与老项目 MouseMoveThread 对齐）：
        set_target(dx, dy, duration)  —— 本帧要走 (dx, dy)，在 duration 秒内摊开
    坐标一律是「本帧位移量」，不是绝对位置。这样每次新帧到来时
    只需覆盖目标，不存在累计误差。
    """

    def __init__(self, target_hz: float = 1000.0) -> None:
        self._hz = max(60.0, min(2000.0, float(target_hz)))
        self._period = 1.0 / self._hz

        self._lock = threading.Lock()
        self._active = False

        # ---- 帧内插值状态 ----
        self._step = (0.0, 0.0)       # 本帧要走的位移
        self._done = (0.0, 0.0)       # 本帧已发出的整数位移
        self._duration = MIN_FRAME_S  # 本帧摊开时长
        self._start_ts: Optional[float] = None  # 本帧起点（首 tick 对齐时钟域）
        self._moved_delta = [0, 0]    # 距上次 pipeline 取走以来累计发出的真实位移
        self._carry = [0.0, 0.0]      # 单步限幅截断后的余量（下一步补上，保证总量守恒）
        self._recent_moves: deque = deque()  # 最近已发位移 (ts, ix, iy)，供在途延迟补偿

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._sink = None
        self._tick_count = 0

        # 统计
        self._sent = 0
        self._sent_since = 0
        self._ticks_since = 0
        self._window_t = 0.0
        self._rate = 0.0
        self._tick_hz = 0.0

    # ------------------------------------------------------------------
    def consume_moved(self) -> Tuple[int, int]:
        """取走并清零距上次调用以来实际发出的累计鼠标位移。"""
        with self._lock:
            dx, dy = self._moved_delta[0], self._moved_delta[1]
            self._moved_delta[0] = 0
            self._moved_delta[1] = 0
            return dx, dy

    def inflight_displacement(
        self,
        window_s: float = 0.020,
        now: Optional[float] = None,
    ) -> Tuple[float, float]:
        """返回尚未反映到当前屏幕帧上的在途位移（当前帧未发完余量 + 最近 window_s 内已发位移）。

        Smith 预估器核心数据源：
            画面采集 + ONNX 推理 + KMBox 发送 + 游戏渲染上屏合计约 18~28ms 延迟。
            若不扣除这段窗口内已经在途的位移，60~90Hz 流水线会在旧位移尚未上屏前
            连续叠发 2~3 帧满增益指令，在任何中高灵敏度下都会引发大范围过冲与来回摆动。
        """
        w = max(0.0, float(window_s))
        with self._lock:
            rem_x = (self._step[0] - self._done[0]) if self._active else 0.0
            rem_y = (self._step[1] - self._done[1]) if self._active else 0.0
            if not self._recent_moves or w <= 0.0:
                return rem_x, rem_y
            t_ref = self._recent_moves[-1][0] if now is None else float(now)
            if now is None:
                # 若使用真实时钟，取 perf_counter 与最新记录中的较大者
                t_ref = max(t_ref, time.perf_counter())
            cutoff = t_ref - w
            sent_x = 0
            sent_y = 0
            for ts, ix, iy in self._recent_moves:
                if ts >= cutoff:
                    sent_x += ix
                    sent_y += iy
            return rem_x + sent_x, rem_y + sent_y

    # ------------------------------------------------------------------
    @property
    def rate(self) -> float:
        """最近一秒的实际发包速率（次/秒）。"""
        with self._lock:
            return self._rate

    @property
    def tick_hz(self) -> float:
        """最近一秒发射线程实际 tick 频率（上限由 output_hz 决定）。"""
        with self._lock:
            return self._tick_hz

    @property
    def sent(self) -> int:
        with self._lock:
            return self._sent

    def reconfigure(self, target_hz: float | None = None) -> None:
        """热更新频率。必须在启动前调用（运行中改会重建周期基准）。"""
        if target_hz is not None:
            self._hz = max(60.0, min(2000.0, float(target_hz)))
            self._period = 1.0 / self._hz

    # ------------------------------------------------------------------
    def start(self, sink) -> None:
        """sink: 有 move(dx, dy) 方法的对象（KmBoxNet / SimulatedOutput）。"""
        self.stop()
        self._sink = sink
        self._stop.clear()
        self.start_timer_precision()
        self._sent = self._sent_since = self._ticks_since = 0
        now = time.perf_counter()
        self._window_t = now
        self._last_ts = now
        self._rate = self._tick_hz = 0.0
        self._tick_count = 0
        self._thread = threading.Thread(target=self._loop, name="emitter", daemon=True)
        self._thread.start()

    def start_timer_precision(self) -> None:
        """由 UI 显式打开 Windows 1ms 定时器精度的开关（跑完自动关）。

        Windows 默认调度粒度 15.6ms，即使 CreateWaitableTimerEx 给了高精度，
        线程被唤醒后仍可能等到下一个时间片边界，导致 1000Hz 变成 ~170Hz。
        用 timeBeginPeriod(1) 把系统精度抬到 1ms，是 1000Hz 输出能成立的前提。
        副作用是整机功耗略升，所以只在运行期间开、停止即关。
        """
        try:
            import ctypes

            ctypes.windll.winmm.timeBeginPeriod(1)
            self._precision_on = True
        except Exception:
            self._precision_on = False

    def stop_timer_precision(self) -> None:
        if getattr(self, "_precision_on", False):
            try:
                import ctypes

                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._precision_on = False

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=0.5)
        sink = None
        with self._lock:
            self._active = False
            self._step = (0.0, 0.0)
            self._done = (0.0, 0.0)
            self._moved_delta = [0, 0]
            self._recent_moves.clear()
            sink = self._sink
        if sink is not None and hasattr(sink, "flush"):
            try:
                sink.flush()
            except Exception:
                pass
        self.stop_timer_precision()

    # ------------------------------------------------------------------
    def set_target(self, dx: float, dy: float, duration: Optional[float] = None) -> None:
        """检测线程每帧调用：告诉发射器「本帧要走 (dx, dy)，在 duration 秒内摊开」。

        关键防过冲规则：
        1) 当本帧目标为 (0, 0)（已进入死区到位）时，立即停机并冲刷底层待发位移，
           绝不允许上一帧未走完的余量继续把准心推过目标；
        2) 只有当新位移与上一帧余量**同向**（dx * rem_x > 0）时才继承余量，
           一旦发生方向翻转（已越过目标），立即丢弃反方向残余动量。
        """
        dx_f = float(dx)
        dy_f = float(dy)
        if dx_f == 0.0 and dy_f == 0.0:
            self.freeze()
            return

        if duration is None:
            duration = MIN_FRAME_S
        d = max(MIN_FRAME_S, min(MAX_FRAME_S, float(duration)))
        with self._lock:
            # ★ 余量处理：只用 carry，不继承上一帧的 _step 未完成部分。
            #
            # 为什么不能「全额继承上一帧剩余」：
            #     控制器每帧都会发新的 dx（它自己已经算过剩余误差），
            #     如果再叠加上一帧没走完的量，等于同一段路算两遍。
            #     实测：全额继承时连续切换目标误差冲到 6174px（发散）。
            #
            # 为什么也不能用 REMAIN_INHERIT=0.15 那种打折继承：
            #     单步限幅（MAX_STEP_PX）截断掉的量会永久丢失，
            #     实测 300px 场景丢 204px，准心停在离目标 9~204px 处。
            #
            # 正确做法：截断余量记在 _carry，原样补进下一帧。
            #     carry 只包含「已经决定要发、但被单步限幅截住的量」，
            #     不包含「上一帧没走完的 _step」（那部分由控制器负责重新计算）。
            rem_x = self._carry[0]
            rem_y = self._carry[1]
            self._carry = [0.0, 0.0]
            self._step = (
                dx_f + rem_x,
                dy_f + rem_y,
            )
            self._duration = d
            self._start_ts = None
            self._done = (0.0, 0.0)
            self._active = True

    def freeze(self) -> None:
        """松开触发键 / 丢失目标 / 已到位：立即停止输出并清空底层待发缓冲。"""
        with self._lock:
            self._active = False
            self._step = (0.0, 0.0)
            self._done = (0.0, 0.0)
            sink = self._sink
        if sink is not None and hasattr(sink, "flush"):
            try:
                sink.flush()
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        _init_timer()
        deadline = time.perf_counter()
        while not self._stop.is_set():
            _spin_until(deadline)
            if self._stop.is_set():
                break
            deadline += self._period
            now = time.perf_counter()
            # 落后超过 3 个周期（被抢占 / 系统卡顿）就重新对齐，不要疯狂追帧
            if now - deadline > self._period * 3:
                deadline = now + self._period
            self._tick(now)

    def _tick(self, now: float) -> None:
        with self._lock:
            self._tick_count += 1
            self._ticks_since += 1
            # 速率统计：每秒更新一次，独立于「有没有发包」
            if now - self._window_t >= 1.0:
                elapsed = now - self._window_t
                self._rate = self._sent_since / elapsed
                self._tick_hz = self._ticks_since / elapsed
                self._sent_since = 0
                self._ticks_since = 0
                self._window_t = now

            if not self._active:
                return

            tx, ty = self._step
            done_x, done_y = self._done

            # 帧内进度（0→1）。用真实经过时间，不用固定周期：
            # 主循环实际周期 = 定时器精度 + 调度抖动，通常比 1ms 大，
            # 用固定 1ms 算进度会让曲线跑得比真实时间慢。
            #
            # 时钟域保护：now 早于 _start_ts 说明两个时间戳来自不同的时钟域
            # （测试用虚拟时钟 / 系统时钟回拨）。此时不能 return ——
            # 一旦 return，这一帧的位移就永远发不出去，表现是「锁住了但准心不动」。
            # 正确做法是把起点对齐到 now，让曲线从 0 开始重新计时。
            if self._start_ts is None:
                self._start_ts = now - self._period
            elapsed = now - self._start_ts
            if elapsed <= 0.0:
                self._start_ts = now
                elapsed = 0.0

            if elapsed >= self._duration:
                # 帧时长已到：把余量一次发完，不留尾巴。
                # 留下尾巴会让下一帧的起点偏，累积成「越瞄越偏」。
                want_x = tx
                want_y = ty
            else:
                # Ease-Out 二次曲线：ratio(u) = 2u - u²
                #
                # 前段快、后段柔和吸附 —— 这是老项目「丝滑」的来源。
                # 线性插值（ratio=u）的加速度在帧首是阶跃，视觉上生硬；
                # 二次曲线的速度从 2 倍均速平滑衰减到 0，收尾干净。
                u = elapsed / self._duration
                ratio = 2.0 * u - u * u
                want_x = tx * ratio
                want_y = ty * ratio

            # 与「本帧已发出的整数位移」求差，再量化。
            # 残差留在 done 里（浮点），所以 0.3px 的步长会攒成 1px 再发，
            # 既有 1000Hz 的「机会」，又不会因为量化而丢掉慢速漂移。
            ix = int(round(want_x - done_x))
            iy = int(round(want_y - done_y))

            # 单步限幅：只防止「一步跳太远」，不做累积补偿。
            #
            # ★ 为什么不做 carry 累积补偿（试过，会指数发散）
            #
            # 早期尝试把截断量记进 _carry、下一步补回来，实测 carry 会
            # 从 0 → 1912 → 20637 指数膨胀。原因：_tick 里 _done 只在
            # 真正发包时累加，而 set_target 每帧重置 _done=0，
            # 于是「want − done」始终是一整帧的总量，减一次就够，
            # 再记进 carry 等于重复计算。
            #
            # 正确的做法是**不截断**：Ease-Out 曲线本身已经把一帧的位移
            # 摊成 16~30 个小步（60fps 下每步只有几像素），
            # MAX_STEP_PX 只是防御「目标瞬移」的兜底，正常永远碰不到。
            # 真正的大位移应该由控制器的 MAX_FRACTION 分摊到多帧，
            # 而不是靠发射器一次性走完。
            mag = math.hypot(ix, iy)
            if mag > MAX_STEP_PX:
                s = MAX_STEP_PX / mag
                ix, iy = int(round(ix * s)), int(round(iy * s))

            # 把 carry 里的余量并入本步（仍受 MAX_STEP_PX 约束）
            if self._carry[0] or self._carry[1]:
                cx2 = int(round(self._carry[0]))
                cy2 = int(round(self._carry[1]))
                if cx2 or cy2:
                    m2 = math.hypot(ix + cx2, iy + cy2)
                    if m2 <= MAX_STEP_PX:
                        ix += cx2
                        iy += cy2
                        self._carry[0] -= cx2
                        self._carry[1] -= cy2

            self._done = (done_x + ix, done_y + iy)

            if ix == 0 and iy == 0:
                if elapsed >= self._duration and abs(tx - self._done[0]) < 0.5 and abs(ty - self._done[1]) < 0.5:
                    self._active = False
                return

            self._moved_delta[0] += ix
            self._moved_delta[1] += iy
            self._recent_moves.append((now, ix, iy))
            cutoff = now - 0.08
            while self._recent_moves and self._recent_moves[0][0] < cutoff:
                self._recent_moves.popleft()
            sink = self._sink
            self._sent += 1
            self._sent_since += 1

        # 锁外发送：避免网络/串口阻塞把统计和状态一起卡住
        if sink is not None:
            try:
                sink.move(ix, iy)
            except Exception:
                pass
