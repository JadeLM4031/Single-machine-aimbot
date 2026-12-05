"""屏幕捕获：DXGI Desktop Duplication，只负责出帧。

要点：
- 只截屏幕正中心一个正方形区域，尺寸由 capture_size 决定。
- 显示器尺寸用 Win32 EnumDisplayMonitors 查询，不创建 dxcam 实例探测
  （dxcam 会缓存实例，先 create 再 create 会复用旧参数，导致 region 失效）。
- read() 永不抛异常，失败返回 None，调用方不需要 try。
- open() 幂等，close() 幂等。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from . import logging as log

# 单次等帧的最长时间。超时后 read() 返回 None，让 pipeline 有机会检查停止标志。
# 60fps 下一帧 16.7ms，取 0.25s 既能容忍掉帧，又能保证 stop() 在 250ms 内响应。
FRAME_WAIT = 0.25


# ----------------------------------------------------------------------
# 显示器枚举（纯 Win32，不碰 dxcam）
# ----------------------------------------------------------------------
class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", wt.RECT),
        ("rcWork", wt.RECT),
        ("dwFlags", wt.DWORD),
        ("szDevice", wt.WCHAR * 32),
    ]


def _physical_size(device_name: str) -> Optional[Tuple[int, int]]:
    """查显示器的物理像素尺寸（不受 DPI 缩放影响）。"""
    try:
        user32 = ctypes.windll.user32

        class DEVMODE(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", wt.WCHAR * 32),
                ("dmSpecVersion", wt.WORD),
                ("dmDriverVersion", wt.WORD),
                ("dmSize", wt.WORD),
                ("dmDriverExtra", wt.WORD),
                ("dmFields", wt.DWORD),
                ("dmPositionX", ctypes.c_long),
                ("dmPositionY", ctypes.c_long),
                ("dmDisplayOrientation", wt.DWORD),
                ("dmDisplayFixedOutput", wt.DWORD),
                ("dmColor", ctypes.c_short),
                ("dmDuplex", ctypes.c_short),
                ("dmYResolution", ctypes.c_short),
                ("dmTTOption", ctypes.c_short),
                ("dmCollate", ctypes.c_short),
                ("dmFormName", wt.WCHAR * 32),
                ("dmLogPixels", wt.WORD),
                ("dmBitsPerPel", wt.DWORD),
                ("dmPelsWidth", wt.DWORD),
                ("dmPelsHeight", wt.DWORD),
                ("dmDisplayFlags", wt.DWORD),
                ("dmDisplayFrequency", wt.DWORD),
                ("dmICMMethod", wt.DWORD),
                ("dmICMIntent", wt.DWORD),
                ("dmMediaType", wt.DWORD),
                ("dmDitherType", wt.DWORD),
                ("dmReserved1", wt.DWORD),
                ("dmReserved2", wt.DWORD),
                ("dmPanningWidth", wt.DWORD),
                ("dmPanningHeight", wt.DWORD),
            ]

        ENUM_CURRENT_SETTINGS = 0xFFFFFFFF
        dm = DEVMODE()
        dm.dmSize = ctypes.sizeof(DEVMODE)
        if user32.EnumDisplaySettingsW(device_name, ENUM_CURRENT_SETTINGS,
                                       ctypes.byref(dm)):
            return int(dm.dmPelsWidth), int(dm.dmPelsHeight)
    except Exception as e:
        log.warn(f"capture: 查询物理尺寸失败 ({e})")
    return None


def list_monitors() -> List[dict]:
    """枚举所有显示器，按左→右、上→下排序。

    返回 [{index, name, x, y, width, height, primary}]，index 与 dxcam 的
    output_idx 对应（dxcam 也按同一顺序编号）。
    """
    user32 = ctypes.windll.user32
    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)

    found: List[dict] = []

    def _cb(hmon, hdc, lprect, lparam):
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            name = mi.szDevice
            # 优先用物理像素（DPI 缩放下 rcMonitor 是逻辑尺寸）
            phys = _physical_size(name)
            if phys:
                w, h = phys
            else:
                w, h = r.right - r.left, r.bottom - r.top
            found.append({
                "name": name,
                "x": r.left,
                "y": r.top,
                "width": w,
                "height": h,
                "primary": bool(mi.dwFlags & 1),   # MONITORINFOF_PRIMARY
            })
        return True

    try:
        user32.EnumDisplayMonitors(None, None, MONITORENUMPROC(_cb), 0)
    except Exception as e:
        log.warn(f"capture: 枚举显示器失败 ({e})")

    if not found:
        # 兜底：至少给主屏
        try:
            w = user32.GetSystemMetrics(0)
            h = user32.GetSystemMetrics(1)
            found = [{"name": "DISPLAY", "x": 0, "y": 0,
                      "width": int(w), "height": int(h), "primary": True}]
        except Exception:
            found = [{"name": "DISPLAY", "x": 0, "y": 0,
                      "width": 1920, "height": 1080, "primary": True}]

    # 排序：先主屏，再按 x 坐标（左屏在前）
    found.sort(key=lambda m: (not m["primary"], m["x"], m["y"]))
    for i, m in enumerate(found):
        m["index"] = i
    return found


# ----------------------------------------------------------------------
class ScreenCapturer:
    def __init__(self, monitor: int = 0, size: int = 320) -> None:
        self.monitor = int(monitor)
        self.size = int(size)
        self._cam = None
        self._region: Optional[Tuple[int, int, int, int]] = None
        self._monitor_info: Optional[dict] = None
        self._streaming = False
        # close() 时置位，让卡在 read() 里的线程立刻退出。
        # dxcam 的 get_latest_frame() 是无超时阻塞的，没有这个标志就永远叫不醒。
        self._closing = threading.Event()

    # ------------------------------------------------------------------
    @property
    def offset(self) -> Tuple[int, int]:
        """捕获区域在屏幕上的左上角，供后续做屏幕坐标换算。"""
        if self._region is None:
            return (0, 0)
        return (self._region[0], self._region[1])

    @property
    def is_open(self) -> bool:
        return self._cam is not None

    @property
    def monitor_info(self) -> Optional[dict]:
        return self._monitor_info

    # ------------------------------------------------------------------
    def set_monitor(self, monitor: int) -> None:
        """切换显示器：关闭旧流，下次 open() 用新参数。"""
        if int(monitor) == self.monitor and self._cam is not None:
            return
        self.close()
        self.monitor = int(monitor)
        # 强制释放 dxcam 缓存的实例，否则新参数不生效
        self._purge_dxcam_cache()

    @staticmethod
    def _purge_dxcam_cache() -> None:
        """dxcam 内部按 (device, output) 缓存实例，不清理就会复用旧 region。"""
        try:
            import dxcam
            import gc

            gc.collect()
            # dxcam 把实例存在模块级 dict 里，能清就清
            for attr in ("_outputs", "_instance", "camera"):
                cache = getattr(dxcam, attr, None)
                if isinstance(cache, dict):
                    cache.clear()
            gc.collect()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def open(self) -> None:
        import dxcam

        self.close()
        # 重新打开：清掉上一次 close() 留下的中断标志
        self._closing.clear()

        monitors = list_monitors()
        if not monitors:
            raise RuntimeError("没有检测到任何显示器")

        if self.monitor >= len(monitors):
            log.warn(f"capture: 显示器 {self.monitor} 不存在，回退到 0")
            self.monitor = 0

        info = monitors[self.monitor]
        self._monitor_info = info

        full_w, full_h = info["width"], info["height"]
        half = self.size // 2
        cx, cy = full_w // 2, full_h // 2
        left, top = cx - half, cy - half
        left = max(0, min(left, full_w - self.size))
        top = max(0, min(top, full_h - self.size))
        region = (left, top, left + self.size, top + self.size)

        self._purge_dxcam_cache()
        self._cam = dxcam.create(
            output_idx=self.monitor,
            output_color="BGR",
            region=region,
        )
        if self._cam is None:
            raise RuntimeError(f"无法创建捕获流（显示器 {self.monitor}）")

        # 用视频模式（start）而不是 grab：
        # grab() 在没有新帧时返回 None，内容静止时帧率会被拖到十几帧；
        # start() 由 DXGI 持续采集，latest 永远是最近一帧，帧率稳定。
        try:
            self._cam.start(target_fps=90, video_mode=True)
            self._streaming = True
        except Exception as e:
            log.warn(f"capture: 视频模式启动失败，回退到 grab() ({e})")
            self._streaming = False

        self._region = region
        log.info(
            f"capture opened: {info['name']} (idx={self.monitor}) "
            f"{full_w}x{full_h} region={region}"
        )

    # ------------------------------------------------------------------
    def read(self) -> Optional[np.ndarray]:
        """取一帧。可被 close() 立即中断，永不无限阻塞。

        注意：这里不再做「等新帧」的轮询。caller 应该用 read_frame() 拿帧 + 时间戳。
        保留这个入口是为了兼容旧调用（等价于 read_frame()[0]）。
        """
        got = self.read_frame()
        return got[0] if got is not None else None

    def read_frame(self) -> Optional[Tuple[np.ndarray, float]]:
        """取一帧并附带「这一帧在屏幕上产生的时刻」（秒，单调递减的 DXGI 时间域）。

        为什么必须带时间戳：
            旧实现 read() 里用 time.time() 当帧时间，测的是「CPU 拿到帧的时刻」，
            而 dxcam 的 get_latest_frame() 会吃掉可用标志（每次取帧后 clear），
            导致 pipeline 里每两帧只能拿到一帧 —— 实测输出节奏 28.4ms（35Hz）方波。
            用 DXGI 自带的 frame timestamp 才能得到真实帧间隔，也才能让
            输出线程按「屏幕时间」而不是「CPU 时间」做插值。

        返回 None 表示：已关闭 / 等帧超时 / 取帧异常。
        失败永不抛异常，调用方不需要 try。
        """
        cam = self._cam
        if cam is None or self._closing.is_set():
            return None

        frame = None
        ts = 0.0
        if self._streaming:
            frame, ts = self._poll_frame(cam)
        else:
            try:
                frame = cam.grab()
            except Exception as e:
                log.warn(f"capture: 取帧失败 ({e})")
                return None
            ts = time.perf_counter()

        if self._closing.is_set() or frame is None:
            return None

        # 某些驱动会返回全屏帧而不是 region 帧，这里统一裁一次
        if frame.shape[0] != self.size or frame.shape[1] != self.size:
            if self._region is None:
                return None
            left, top = self._region[0], self._region[1]
            try:
                frame = frame[top:top + self.size, left:left + self.size]
            except Exception:
                return None
        if frame.size == 0:
            return None
        return np.ascontiguousarray(frame), float(ts)

    def _poll_frame(self, cam) -> Tuple[Optional[np.ndarray], float]:
        """带超时地等一帧，期间响应 close()。

        实现要点（这是修 35Hz 方波的关键）：
            1. get_latest_frame(copy=False) —— 零拷贝，拿的是 dxcam 内部缓冲视图
            2. get_latest_frame(with_timestamp=True) 拿 DXGI frame timestamp
            3. copy=False 返回的是视图，必须立刻 copy 成自有内存再放出去，
               否则下一帧会覆盖（dxcam 内部会做 early/late release 判定，
               但我们拿在手上的时间可能超过它认为的租期）

        性能：返回的数组直接是「自有的连续内存」，pipeline 拿到后
        可以直接送进 cv2.resize，不需要再 ascontiguousarray 一次。
        早期版本在这里返回 np.array(copy=True) 之后，read_frame 里
        又套了一层 np.ascontiguousarray —— 对已经是连续的数组这是空操作，
        但它会走一遍 flags 检查与可能的拷贝判断，60fps 下累积成可测量的开销。
        """
        deadline = time.perf_counter() + FRAME_WAIT
        while not self._closing.is_set():
            remain = deadline - time.perf_counter()
            if remain <= 0:
                return None, 0.0
            try:
                # copy=True 在 dxcam 内部持锁拷贝，避免零拷贝视图在锁外被采集线程覆写产生撕裂
                got = cam.get_latest_frame(copy=True, with_timestamp=True)
            except TypeError:
                # 兼容不同版本 dxcam 参数签名（无 copy 或无 with_timestamp）
                try:
                    got = cam.get_latest_frame(with_timestamp=True)
                except TypeError:
                    try:
                        raw = cam.get_latest_frame()
                        got = (raw, time.perf_counter()) if raw is not None else None
                    except Exception as e:
                        if not self._closing.is_set():
                            log.warn(f"capture: 取帧失败 ({e})")
                        return None, 0.0
                except Exception as e:
                    if not self._closing.is_set():
                        log.warn(f"capture: 取帧失败 ({e})")
                    return None, 0.0
            except Exception as e:
                if not self._closing.is_set():
                    log.warn(f"capture: 取帧失败 ({e})")
                return None, 0.0

            if got is None:
                self._closing.wait(0.002)
                continue

            frame, ts = got
            if frame is None:
                self._closing.wait(0.002)
                continue
            return np.ascontiguousarray(frame), float(ts)
        return None, 0.0

    # ------------------------------------------------------------------
    def close(self) -> None:
        # 先置位：让卡在 read() 里的线程立刻放手，不再碰 cam
        self._closing.set()
        cam = self._cam
        self._cam = None
        self._streaming = False
        if cam is not None:
            try:
                cam.stop()
            except Exception as e:
                log.warn(f"capture: 停止采集异常 ({e})")
            try:
                cam.release()
            except Exception:
                pass
            log.info("capture closed")

    def __enter__(self) -> "ScreenCapturer":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
