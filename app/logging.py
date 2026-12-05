"""统一日志。

两个目标：
1. 全局只有一个出口，UI 挂一个回调即可接管。
2. 默认脱敏：不打印任何敏感词（自瞄/KMBox/YOLO 之类），只留中性模块名。
   需要排查时把 SENSITIVE_OK 打开即可看原文。
"""

from __future__ import annotations

import datetime
import os
import sys
import threading
from typing import Callable, Optional

# 脱敏开关：True 时日志原样输出（仅本地排查用）
SENSITIVE_OK = False

# 对外暴露的敏感词 → 中性词
_REDACT = {
    "aimbot": "engine",
    "自瞄": "engine",
    "kmbox": "input-device",
    "KMBox": "input-device",
    "yolo": "model",
    "YOLO": "model",
    "aim": "track",
    "AIM": "track",
    "熔断": "halt",
    "舔包": "loot",
    "盒子": "device",
    "错插": "mismatch",
}

_lock = threading.Lock()
_callback: Optional[Callable[[str], None]] = None
_enabled = True

# 文件日志：打包成 exe 后 stdout 是无效句柄（--windows-console-mode=disable），
# print 直接失败并被下面的 except 吞掉 —— 结果是用户遇到启动问题时
# 完全没有任何日志可查。这里在 exe 场景下写一份到可执行文件旁边。
_LOG_FILE: Optional[str] = None
_LOG_FILE_INIT = False
_LOG_FILE_MAX = 512 * 1024      # 超过就轮转一次，避免无限增长


def _is_frozen() -> bool:
    """判断是否运行在打包产物里。

    三个信号任一命中即视为 frozen：
      - PyInstaller / cx_Freeze: sys.frozen
      - Nuitka: 编译时把 __compiled__ 注入了模块命名空间
      - 可执行文件目录下没有 main.py（源码运行一定在同目录）
    """
    if getattr(sys, "frozen", False):
        return True
    # Nuitka: 编译模式会定义 __compiled__
    if "__compiled__" in globals():
        return True
    try:
        base = os.path.dirname(os.path.abspath(sys.argv[0]))
        return not os.path.exists(os.path.join(base, "main.py"))
    except Exception:
        return False


def _log_file_path() -> Optional[str]:
    """只有打包产物才写文件；源码运行保持纯 stdout。"""
    global _LOG_FILE, _LOG_FILE_INIT
    if _LOG_FILE_INIT:
        return _LOG_FILE
    _LOG_FILE_INIT = True
    try:
        if not _is_frozen():
            return None
        base = os.path.dirname(os.path.abspath(sys.argv[0]))
        _LOG_FILE = os.path.join(base, "app.log")
    except Exception:
        _LOG_FILE = None
    return _LOG_FILE


def _write_file(line: str) -> None:
    path = _log_file_path()
    if not path:
        return
    try:
        # 轮转：单文件超过上限就改名为 app.log.1
        if os.path.exists(path) and os.path.getsize(path) > _LOG_FILE_MAX:
            bak = path + ".1"
            try:
                if os.path.exists(bak):
                    os.remove(bak)
                os.rename(path, bak)
            except OSError:
                pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def set_callback(cb: Optional[Callable[[str], None]]) -> None:
    """UI 挂回调。回调必须是线程安全的（Qt 侧请用 Signal 转发）。"""
    global _callback
    with _lock:
        _callback = cb


def set_enabled(flag: bool) -> None:
    global _enabled
    _enabled = flag


def redact(text: str) -> str:
    if SENSITIVE_OK:
        return text
    out = text
    for bad, good in _REDACT.items():
        out = out.replace(bad, good)
    return out


def log(msg: str, *, level: str = "INFO") -> None:
    if not _enabled:
        return
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{level}] {redact(str(msg))}"
    with _lock:
        cb = _callback
    try:
        if sys.stdout is not None:
            print(line, file=sys.stdout, flush=True)
    except Exception:
        pass
    _write_file(line)
    if cb is not None:
        try:
            cb(line)
        except Exception:
            pass


def info(msg: str) -> None:
    log(msg, level="INFO")


def warn(msg: str) -> None:
    log(msg, level="WARN")


def error(msg: str) -> None:
    log(msg, level="ERROR")
