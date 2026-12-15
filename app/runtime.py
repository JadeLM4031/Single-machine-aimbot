"""RuntimeState：跨线程唯一可变状态源。

规则（写死，别破坏）：
- 控制量（UI 写、pipeline 读）走 set/get/update，内部有锁。
- 每帧结果走 publish()，产生一个全新的 frozen Snapshot，读方拿到的永远是完整一致的一份。
- 生命周期 running 单独维护，stop() 之后 pipeline 必须在有限时间内退出。
"""

from __future__ import annotations

import threading
from typing import Any, Dict

from .types import Snapshot


class RuntimeState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot = Snapshot()
        self._running = False
        self._stop_event = threading.Event()
        self._ctl: Dict[str, Any] = {
            "master_enabled": True,
            "aim_part": "head",
            # 与 config.py 的默认值保持一致。
            # 这些是「config 尚未加载完」时的初始值，不一致会导致
            # 启动瞬间用错参数（曾经 smooth 写 0.60 而 config 是 0.50）。
            "trigger_key": "xbutton2",
            "fov": 130.0,
            "smooth": 0.68,
            "speed": 1.0,
            "conf": 0.70,
            "target_mode": "enemy",
            "preview": True,
            "show_boxes": True,
            "show_fov": True,
            "predict_enable": True,
        }

    # ---------------- 控制量 ----------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._ctl.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._ctl[key] = value

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._ctl.update(kwargs)

    def controls(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._ctl)

    # ---------------- 快照 ----------------
    def publish(self, **fields: Any) -> None:
        with self._lock:
            current = self._snapshot.__dict__.copy()
            current.update(fields)
            self._snapshot = Snapshot(**current)

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def report_error(self, message: str) -> None:
        self.publish(last_error=str(message))

    # ---------------- 生命周期 ----------------
    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def start(self) -> None:
        with self._lock:
            self._stop_event.clear()
            self._running = True

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self._stop_event.set()
