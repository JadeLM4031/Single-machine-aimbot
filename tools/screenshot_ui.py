"""UI 截图工具：offscreen 渲染主窗口并保存 PNG，用于检查界面美观度。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from app.config import Config
from app.runtime import RuntimeState
from app.types import Detection, Target
from ui.window import MainWindow


def _ensure_cjk_font() -> None:
    """offscreen 模式下 PySide6 不自带字体，从系统字体目录补一个中文字体。"""
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            fid = QFontDatabase.addApplicationFont(path)
            if fid >= 0:
                families = QFontDatabase.applicationFontFamilies(fid)
                if families:
                    QApplication.setFont(QFont(families[0], 9))
                    return


def main() -> int:
    qapp = QApplication.instance() or QApplication([])
    _ensure_cjk_font()

    state = RuntimeState()
    cfg = Config()

    # 用真实模型的类别名推导能力（不加载权重，只读 metadata）
    caps = {"modes": [], "parts": {}}
    try:
        from app.detector import Detector
        from app.modelspec import build_spec
        import onnxruntime as ort

        model = os.path.join(ROOT, "models", "PUBGV8_5w.onnx")
        if os.path.exists(model):
            sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            raw = sess.get_modelmeta().custom_metadata_map.get("names", "{}")
            import ast
            names = {int(k): str(v) for k, v in ast.literal_eval(raw).items()}
            spec = build_spec(names)
            caps = {
                "modes": [{"name": m.name, "label": m.label, "parts": m.parts}
                          for m in spec.modes],
                "parts": {m.name: m.parts for m in spec.modes},
            }
    except Exception as e:
        print(f"(能力读取失败: {e})")

    window = MainWindow(
        state=state, cfg=cfg,
        on_start=lambda: None, on_stop=lambda: None,
        on_save=lambda c: "config.json", on_reload_model=lambda p: None,
        on_capabilities=lambda: caps,
        on_mode_changed=lambda m: None,
    )
    window.resize(1180, 720)

    # 造一帧假预览：中性深灰背景（贴近真实游戏暗部）+ 假目标
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    for y in range(320):
        v = 22 + y // 14
        frame[y, :] = (v, v + 2, v + 4)
    # 画几个假敌人
    for (x, y, w, h) in ((110, 120, 40, 90), (200, 150, 34, 76)):
        frame[y:y + h, x:x + w] = (78, 74, 70)

    targets = (
        Target(tid=1, bbox=(110, 120, 150, 210), head=(130, 108),
               neck=(130, 126), chest=(130, 160), area=3600, conf=0.91, has_head=True),
        Target(tid=2, bbox=(200, 150, 234, 226), head=(217, 140),
               neck=(217, 158), chest=(217, 190), area=2584, conf=0.87, has_head=True),
    )
    state.publish(targets=targets, locked_tid=1, locked=targets[0],
                  fps=142.0, detect_ms=6.8, aim_engaged=True, frame=frame)

    window._running = True
    window._tick()
    window._tick_metrics()
    qapp.processEvents()

    out = os.path.join(ROOT, "ui_preview.png")
    pix = window.grab()
    pix.save(out)
    print(f"saved: {out}  size={pix.width()}x{pix.height()}")
    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
