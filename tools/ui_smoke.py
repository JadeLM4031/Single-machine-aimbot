"""UI 冒烟测试：offscreen 平台下创建窗口、切换状态、关闭。

不启动主循环，不连硬件，不加载模型。
模式/部位下拉框由 mock 的模型能力驱动。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import Config
from app.runtime import RuntimeState
from ui.window import MainWindow

# 模拟三角洲模型（7 类）解析出的能力
CAPS = {
    "modes": [
        {"name": "enemy", "label": "敌人", "parts": ["head", "body"]},
        {"name": "teammate", "label": "队友", "parts": ["body"]},
        {"name": "minion", "label": "小兵", "parts": ["body"]},
        {"name": "downed", "label": "倒地", "parts": ["body"]},
        {"name": "practice", "label": "靶场", "parts": ["head", "body"]},
    ],
    "parts": {},
}


def main() -> int:
    qapp = QApplication.instance() or QApplication([])

    state = RuntimeState()
    cfg = Config()
    started = {"n": 0, "stopped": 0}
    modes_seen = {"v": None}

    window = MainWindow(
        state=state,
        cfg=cfg,
        on_start=lambda: started.__setitem__("n", started["n"] + 1),
        on_stop=lambda: started.__setitem__("stopped", started["stopped"] + 1),
        on_save=lambda c: "config.json",
        on_reload_model=lambda p: None,
        on_capabilities=lambda: CAPS,
        on_mode_changed=lambda m: modes_seen.__setitem__("v", m),
    )

    checks = []

    def check(name, cond, detail=""):
        checks.append((name, cond, detail))

    check("窗口标题", window.windowTitle() == "System Monitor", window.windowTitle())
    check("控制量已同步", state.get("smooth") == cfg.smooth, state.get("smooth"))

    # 滑块联动
    window.slider_smooth.setValue(70)
    check("平滑滑块联动", state.get("smooth") == 0.70, state.get("smooth"))
    window.slider_fov.setValue(200)
    check("FOV 滑块联动", state.get("fov") == 200.0, state.get("fov"))

    # 触发键
    window.combo_trigger.setCurrentIndex(5)
    check("触发键联动", state.get("trigger_key") == "xbutton2", state.get("trigger_key"))

    # ---- 模式/部位由模型能力驱动 ----
    check("模式下拉有 5 项", window.combo_mode.count() == 5, window.combo_mode.count())
    check("模式首项是敌人", window.combo_mode.itemText(0) == "敌人",
          window.combo_mode.itemText(0))

    # 先切到队友再切回敌人（初始已是 0，直接设 0 不触发信号）
    window.combo_mode.setCurrentIndex(1)
    check("队友模式回调", modes_seen["v"] == "teammate", modes_seen["v"])
    check("队友模式部位=1项", window.combo_part.count() == 1, window.combo_part.count())
    check("队友模式部位是身体", window.combo_part.itemText(0) == "身体",
          window.combo_part.itemText(0))
    check("队友模式部位自动纠正", cfg.aim_part == "body", cfg.aim_part)

    # 切回敌人：部位恢复 2 项
    window.combo_mode.setCurrentIndex(0)
    check("敌人模式回调", modes_seen["v"] == "enemy", modes_seen["v"])
    check("切回敌人部位=2项", window.combo_part.count() == 2, window.combo_part.count())

    window.combo_part.setCurrentIndex(1)
    check("部位联动到身体", state.get("aim_part") == "body", state.get("aim_part"))

    # 显示器
    check("显示器下拉已填充", window.combo_monitor.count() >= 1,
          window.combo_monitor.count())

    # 启停
    window._do_start()
    check("启动回调被调用", started["n"] == 1)
    check("启动后按钮文字", "停" in window.btn_toggle.text(), window.btn_toggle.text())

    window._do_stop()
    check("停止回调被调用", started["stopped"] == 1)
    check("停止后按钮文字", "启" in window.btn_toggle.text(), window.btn_toggle.text())

    # 日志跨线程
    window.append_log("hello")
    qapp.processEvents()
    check("日志写入 UI", "hello" in window.log_box.toPlainText())

    window.close()

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"  [{'OK' if ok else 'FAIL'}]   {name}" + (f"  ({detail})" if not ok else ""))

    print(f"\n结果: {len(checks) - len(failed)} 通过 / {len(failed)} 失败")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
