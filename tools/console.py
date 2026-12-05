"""控制台输出编码修正：Windows 控制台默认 GBK，打印 ✓/✗ 会抛 UnicodeEncodeError。

在工具脚本最开头 import 一次即可：

    from tools.console import utf8_stdout
    utf8_stdout()
"""

from __future__ import annotations

import sys


def utf8_stdout() -> None:
    """把 stdout/stderr 切成 UTF-8，并让无法编码的字符降级而不是抛异常。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            # 已被重定向到不支持 reconfigure 的对象：忽略即可
            pass
