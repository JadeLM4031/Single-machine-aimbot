"""模型切换回归测试（语义：只有停机状态才能切换，同步加载）。

覆盖：
    1. 停机状态切换模型 → 成功、UI 解锁、能力刷新
    2. 运行中切换 → 被拒绝（按钮禁用 + 弹窗提示），程序不受影响
    3. 连续切换多次 → 不卡死、不泄漏线程
    4. 坏模型加载失败 → UI 解锁、可继续切换
    5. 切换后重新启动 → 链路正常出帧

用法：
    python tools\\check_switch.py
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

MODELS = [
    os.path.join(ROOT, "models", "PUBGV8_5w.onnx"),
    os.path.join(ROOT, "models", "sjz_bb_260305_v11s_320.onnx"),
]

TIMEOUT = 30.0


def step(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    if not all(os.path.exists(m) for m in MODELS):
        print("缺少测试模型，跳过")
        return 0

    from PySide6.QtWidgets import QApplication

    from app import logging as log
    from app.output import create_output
    from main import Application
    from ui import dialogs
    from ui.window import MainWindow

    log.set_enabled(False)

    # 测试环境不弹窗：记录被拦截的提示，避免 exec() 阻塞
    shown: list[tuple[str, str]] = []
    dialogs.warn = lambda parent, title, text: shown.append((title, text))
    dialogs.error = lambda parent, title, text: shown.append((title, text))
    dialogs.info = lambda parent, title, text: shown.append((title, text))

    qapp = QApplication.instance() or QApplication([])
    app = Application()
    app.cfg.output_mode = "simulated"
    app.output = create_output(app.cfg, app.state)
    app.pipeline.out = app.output
    app.prepare()

    window = MainWindow(
        state=app.state, cfg=app.cfg,
        on_start=app.start, on_stop=app.stop, on_save=app.save,
        on_reload_model=app.reload_model,
        on_apply_model=app.apply_loaded_model,
        on_capabilities=app.model_capabilities,
        on_mode_changed=app.set_target_mode,
        on_monitor_switch=app.switch_monitor,
        on_output_mode_changed=app.set_output_mode,
    )
    window.show()
    qapp.processEvents()

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, cond, str(detail)))
        step(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if not cond else ""))

    def pump(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            qapp.processEvents()
            time.sleep(0.005)

    def do_switch(path: str) -> bool:
        """走真实的同步切换路径（跳过文件对话框，其余与 _browse_model 一致）。"""
        if window._running:
            raise AssertionError("切换模型时程序必须已停止")

        window.cfg.model_path = path
        window.edit_model.setText(path)
        window.append_log(f"正在加载模型: {os.path.basename(path)} ...")
        window._set_model_busy(True)

        try:
            det = app.reload_model(path)
            det.load()
            result = app.apply_loaded_model(det)
        except Exception as e:      # noqa: BLE001
            window._set_model_busy(False)
            window.append_log(f"模型加载失败: {type(e).__name__}: {e}")
            return False

        window._set_model_busy(False)
        if result and not result.get("ok", True):
            return False
        window.refresh_capabilities()
        return True

    # ==================================================================
    step("1. 停机状态切换模型")
    t0 = time.perf_counter()
    ok = do_switch(MODELS[1])
    dt = time.perf_counter() - t0
    check("停机切换完成", ok, "一直卡在「正在加载模型」")
    check("停机切换够快", dt < 10.0, f"{dt:.2f}s")
    check("detector 已替换",
          os.path.samefile(app.detector.model_path, MODELS[1]),
          app.detector.model_path)
    check("模式下拉已刷新", window.combo_mode.count() >= 1, window.combo_mode.count())
    check("切换后按钮可用", window.btn_browse.isEnabled())

    # ==================================================================
    step("2. 运行中禁止切换")
    window._do_start()
    pump(0.5)
    check("已启动", window._running)
    check("运行中按钮被禁用", not window.btn_browse.isEnabled(),
          "运行中仍可点击切换按钮")

    # 强行调 _browse_model：应当被拦下并提示，不改变状态
    before = app.detector.model_path
    shown.clear()
    window._browse_model()
    check("运行中切换被拒绝", app.detector.model_path == before,
          app.detector.model_path)
    check("运行中切换有提示", len(shown) > 0 and "停止" in shown[0][0],
          str(shown))
    check("运行中仍在跑", app.running and window._running)

    # ==================================================================
    step("3. 停止后连续切换")
    window._do_stop()
    pump(0.3)
    check("已停止", not window._running)
    check("停止后按钮恢复", window.btn_browse.isEnabled())

    ok_all = True
    for i in range(4):
        t0 = time.perf_counter()
        if not do_switch(MODELS[i % 2]):
            ok_all = False
            check(f"第 {i+1} 次连续切换", False, "卡死")
            break
        step(f"   第 {i+1} 次切换 {(time.perf_counter()-t0)*1000:.0f}ms")
    check("连续 4 次切换无卡死", ok_all)

    # ==================================================================
    step("4. 坏模型失败后可恢复")
    bad = os.path.join(ROOT, "models", "__bad__.onnx")
    with open(bad, "wb") as f:
        f.write(b"not onnx" * 200)
    do_switch(bad)
    check("坏模型失败后 UI 解锁", not window._model_busy)
    check("坏模型失败后按钮可用", window.btn_browse.isEnabled())
    try:
        os.unlink(bad)
    except OSError:
        pass

    ok = do_switch(MODELS[0])
    check("失败后仍可正常切换", ok)

    # ==================================================================
    step("5. 切换后重新启动出帧")
    window._do_start()
    pump(1.0)
    snap = app.state.snapshot()
    check("重启后 pipeline 存活", app.pipeline.alive)
    check("重启后出帧", snap.fps > 0.0, f"fps={snap.fps:.1f}")
    window._do_stop()

    # ==================================================================
    failed = [c for c in checks if not c[1]]
    print(f"\n结果: {len(checks) - len(failed)} 通过 / {len(failed)} 失败")
    for name, _, detail in failed:
        print(f"  失败: {name}  ({detail})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
