"""输出通道：真实 kmbox net + 模拟输出（用于无硬件调试）。

两个实现共用同一接口，pipeline 不关心背后是哪个：
    connect() / close() / ready / is_down(key) / move(dx, dy)

SimulatedOutput 的作用：
- 没有盒子也能完整启动，验证截屏/推理/锁定/瞄准全链路
- 位移只累加到内部累加器，不发给任何硬件
- 触发键用「常按」或「本地键盘」模拟，方便看锁定效果

安全设计：模拟模式在日志和 UI 里都会明确标出，避免误以为在打真实输入。
"""

from __future__ import annotations

import ctypes
import queue
import threading
import time
from typing import Optional, Tuple

from . import logging as log

# kmbox 发送队列深度。
#
# 早期是 2，且队列满时「清空积压只留最新」—— 这是个严重缺陷：
#     发射器以 1000Hz 产出位移，而 kmbox 的 enc_move 是一次网络往返，
#     实测 2~5ms（200~500Hz 有效吞吐）。队列长期处于满状态，
#     于是每次 put 都会把前面没发出去的位移全部丢弃。
#     结果：发射器认为「已经走了 46px」，盒子上实际只走了 20px，
#     画面里目标还在原处 → 下一帧再算一次增益 → 累积成大幅晃动。
#     实测 send=3ms 时，一帧 16 步里会丢 16 次中的大部分。
#
# 正确做法是「合并」而不是「丢弃」：
#     队列满时把待发位移累加到同一个槽位（位移是可加的向量），
#     而不是扔掉。这样盒子收到的总位移永远等于发射器产出的总位移，
#     只是时间上被压缩 —— 准心位置不会丢，只是那几毫秒的细分被合并。
QMAX = 64

# 触发键 → 盒子读取函数。
#
# 只放**经过盒子**的按键：鼠标的左右键和侧键。
# 这些信号物理上穿过 KMBox，盒子能直接看到，读取最可靠。
KEY_TO_BOX = {
    "right_mouse": "isdown_right",
    "xbutton1": "isdown_side1",
    "xbutton2": "isdown_side2",
}

# 键盘键 → 本地读取。
#
# ★ 为什么键盘不走盒子：
#   用户的键盘直插电脑，按键信号根本不经过 KMBox，盒子永远回答「没按」。
#   实测 isdown_keyboard() 对 VK(17) / HID(224) 等所有候选码都返回 -1 或 0。
#   所以键盘只能问 Windows 本身：GetAsyncKeyState。
#
# ★ 为什么这不影响 bypass 模式：
#   bypass 只关掉盒子的「主动注入」，不影响盒子监听鼠标。
#   键盘本来就绕开盒子，读它用的是系统 API，与盒子无关。
KEY_TO_HOST = {
    "ctrl": 0x11,       # VK_CONTROL
}

# 键盘轮询间隔（秒）。
#
# 50ms 是权衡结果：
#   · 太小（如每帧 16ms）→ 高频轮询键盘，是反作弊会统计的异常特征
#   · 太大（如 200ms）  → 按下后要等近 0.2 秒才触发，手感明显迟滞
#   · 50ms             → 最坏延迟 50ms，按住即锁的场景完全无感，
#                        调用量从 60Hz 降到 20Hz
HOST_POLL_INTERVAL = 0.05


class KmBoxNet:
    def __init__(self, ip: str, port, uuid: str) -> None:
        self.ip = str(ip)
        self.port = str(port)
        self.uuid = str(uuid)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending_x = 0
        self._pending_y = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._ready = False
        self._last_err_ts = 0.0
        self._dropped = 0
        self._merged = 0
        self._km = None
        # 键盘触发键的本地轮询缓存（见 is_down 的说明）
        self._host_poll_ts = 0.0
        self._host_state = False

    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def label(self) -> str:
        return "kmbox"

    def connect(self) -> None:
        self.close()
        try:
            import kmNet  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "找不到 kmNet 驱动文件（kmNet.cp310-win_amd64.pyd）\n"
                "请把它放到项目根目录（和 main.py 同一层）"
            ) from e

        log.info(f"output: 正在连接 {self.ip}:{self.port} uuid={self.uuid} ...")
        try:
            rc = kmNet.init(self.ip, self.port, self.uuid)
        except Exception as e:
            raise RuntimeError(
                f"kmNet 驱动调用异常：{e}\n"
                f"目标：{self.ip}:{self.port}"
            ) from e

        if rc != 0:
            raise RuntimeError(self._diagnose(rc))

        try:
            kmNet.monitor(1)
        except Exception as e:
            log.warn(f"output: 开启盒子按键监控失败 ({e})")

        self._km = kmNet
        self._ready = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="kmbox-tx", daemon=True)
        self._thread.start()
        log.info(f"output connected: {self.ip}:{self.port} uuid={self.uuid}")

    def _diagnose(self, rc: int) -> str:
        """连接失败时给出可操作的排查建议。"""
        import socket

        lines = [f"KMBox 连接失败（错误码 {rc}）", ""]
        lines.append(f"当前配置：IP={self.ip}  端口={self.port}  UUID={self.uuid}")
        lines.append("")

        try:
            host = socket.gethostbyname(socket.gethostname())
            lines.append(f"本机 IP：{host}")
            if host.rsplit(".", 1)[0] != self.ip.rsplit(".", 1)[0]:
                lines.append(f"  ⚠ 本机与盒子不在同一网段（{host} vs {self.ip}）")
        except Exception:
            pass

        try:
            s = socket.socket()
            s.settimeout(0.6)
            ok = s.connect_ex((self.ip, int(self.port))) == 0
            s.close()
            lines.append(f"端口 {self.port} 探测：{'可连通' if ok else '不通'}")
        except Exception:
            lines.append(f"端口 {self.port} 探测：失败")

        lines.append("")
        lines.append("请依次检查：")
        lines.append("  1. 盒子是否通电、网线是否插好（网口指示灯是否闪烁）")
        lines.append("  2. 电脑网卡 IP 是否与盒子同网段（如盒子 192.168.2.168，电脑设 192.168.2.x）")
        lines.append("  3. config.json 里的 kmbox_ip / kmbox_port / kmbox_uuid 是否与盒子一致")
        lines.append("  4. UUID 在盒子底部标签上，注意大小写")
        lines.append("  5. 防火墙是否拦截了本程序")
        lines.append("")
        lines.append("如果只是想先测试软件功能，把 config.json 的 output_mode 改成 \"simulated\"")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def move(self, dx: int, dy: int) -> None:
        """非阻塞原子累加投递（零队列积压、零丢包）。

        发射器以 1000Hz 产出小步位移，而 km.enc_move 网络往返通常耗时 2~5ms。
        若采用 64 格 FIFO 队列，队列会长期处于满载，凭空引入 130~320ms 的纯滞后，
        直接导致闭环大范围振荡。
        改为单槽位原子累加：发送线程每次醒来一次性取走当前累积的净位移向量，
        既保证总位移 100% 守恒，又把传输延迟严格压在单次网络往返（2~5ms）以内。
        """
        if not self._ready or (dx == 0 and dy == 0):
            return
        dx, dy = int(dx), int(dy)
        with self._lock:
            if self._pending_x != 0 or self._pending_y != 0:
                self._merged += 1
            self._pending_x += dx
            self._pending_y += dy
        self._wake.set()

    def flush(self) -> None:
        """立即清空尚未发出的积压位移（到位/丢锁/松键时调用，防惯性滑行）。"""
        with self._lock:
            self._pending_x = 0
            self._pending_y = 0
            self._wake.clear()

    def _loop(self) -> None:
        km = self._km
        while not self._stop.is_set():
            if not self._wake.wait(timeout=0.05):
                continue
            if self._stop.is_set():
                break
            with self._lock:
                self._wake.clear()
                dx = self._pending_x
                dy = self._pending_y
                self._pending_x = 0
                self._pending_y = 0
            if dx == 0 and dy == 0:
                continue
            try:
                km.enc_move(dx, dy)
            except Exception as e:
                now = time.time()
                if now - self._last_err_ts > 2.0:
                    self._last_err_ts = now
                    log.warn(f"output: 发送位移失败 ({e})")

    # ------------------------------------------------------------------
    def is_down(self, key: str) -> bool:
        """读触发键状态。

        两条路径：
          · 鼠标键（左/右/侧键）→ 问盒子。信号物理经过 KMBox，最可靠。
          · 键盘键（Ctrl）     → 问 Windows。键盘直插电脑，盒子看不到。

        ★ 键盘为什么要降频轮询：
            这是每帧（60Hz）调用的函数，如果每次都走 GetAsyncKeyState，
            就是「持续高频轮询键盘」—— 这是反作弊会统计的异常特征。
            改成每 50ms 查一次并缓存，调用量降到 20Hz。
            「按住才锁」这个场景对 50ms 延迟完全无感，
            但能把这个特征压下去。
        """
        if not self._ready:
            return False

        # ---- 键盘键：本地读取（带降频缓存）----
        vk = KEY_TO_HOST.get(key)
        if vk is not None:
            now = time.perf_counter()
            if now - self._host_poll_ts >= HOST_POLL_INTERVAL:
                self._host_poll_ts = now
                self._host_state = _vk_down(vk)
            return self._host_state

        # ---- 鼠标键：从盒子读 ----
        if self._km is None:
            return False
        spec = KEY_TO_BOX.get(key)
        if spec is None:
            return False
        try:
            if ":" in spec:
                fn, arg = spec.split(":", 1)
                return int(getattr(self._km, fn)(int(arg))) == 1
            return int(getattr(self._km, spec)()) == 1
        except Exception:
            return False

    @property
    def dropped(self) -> int:
        return self._dropped

    # ------------------------------------------------------------------
    def close(self) -> None:
        self._stop.set()
        self.flush()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        self._ready = False
        self._km = None
        log.info("output closed")


# ======================================================================
class SimulatedOutput:
    """模拟输出：不连任何硬件，位移只做累加。

    用途：
    - 没有盒子时验证整条链路（截屏 → 推理 → 锁定 → 瞄准）
    - 调参时观察准心如何跟随目标
    - 自动化测试

    触发键行为：
    - always_pressed=True：触发键常按（锁定逻辑一直生效，方便观察）
    - 否则读本地键盘（GetAsyncKeyState），模拟真实操作
    """

    def __init__(self, trigger_always_on: bool = False) -> None:
        self.trigger_always_on = bool(trigger_always_on)
        self._ready = False
        self._total = [0, 0]          # 累计位移
        self._last_move = (0, 0)
        self._moves = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def label(self) -> str:
        return "simulated"

    @property
    def total_displacement(self) -> Tuple[int, int]:
        with self._lock:
            return (self._total[0], self._total[1])

    @property
    def move_count(self) -> int:
        with self._lock:
            return self._moves

    def connect(self) -> None:
        self._ready = True
        log.warn("output: 模拟模式已启用 —— 位移不会发送到任何设备，仅用于测试")

    def close(self) -> None:
        if self._ready:
            log.info(f"output: 模拟模式结束，累计位移 {tuple(self._total)}，"
                     f"共 {self._moves} 次")
        self._ready = False

    # ------------------------------------------------------------------
    def move(self, dx: int, dy: int) -> None:
        if not self._ready or (dx == 0 and dy == 0):
            return
        with self._lock:
            self._total[0] += int(dx)
            self._total[1] += int(dy)
            self._last_move = (int(dx), int(dy))
            self._moves += 1

    def flush(self) -> None:
        pass

    def is_down(self, key: str) -> bool:
        if not self._ready:
            return False
        if self.trigger_always_on:
            return True
        return _host_key_down(key)

    @property
    def dropped(self) -> int:
        return 0


# ----------------------------------------------------------------------
_VK_MAP = {
    "right_mouse": 0x02,
    "ctrl": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "xbutton1": 0x05,
    "xbutton2": 0x06,
}


def _host_key_down(key: str) -> bool:
    """按「键名」读本地键盘状态（模拟模式用）。"""
    vk = _VK_MAP.get(key)
    if vk is None:
        return False
    return _vk_down(vk)


def _vk_down(vk: int) -> bool:
    """按 VK 码读本地键盘状态。

    用于 KMBox 模式下读取「直插电脑的键盘」：
    键盘不经过盒子，盒子看不到，只能问 Windows。

    GetAsyncKeyState 的最高位（0x8000）表示「当前按着」。
    """
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


# ----------------------------------------------------------------------
def create_output(cfg, state=None):
    """按配置创建输出通道。

    cfg.output_mode:
        "kmbox"     → KmBoxNet（默认，真实硬件）
        "simulated" → SimulatedOutput（无硬件测试）
    """
    mode = getattr(cfg, "output_mode", "kmbox")
    if mode == "simulated":
        sim = SimulatedOutput(trigger_always_on=getattr(cfg, "sim_trigger_always", False))
        if state is not None:
            state.set("simulated", True)
        return sim

    if state is not None:
        state.set("simulated", False)
    return KmBoxNet(cfg.kmbox_ip, cfg.kmbox_port, cfg.kmbox_uuid)
