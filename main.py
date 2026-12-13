"""程序入口：组装依赖、启动 UI、管理生命周期。

职责边界：
    这里是唯一知道所有模块如何拼装的地方。
    app/ 和 ui/ 互不认识对方的实现细节。
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

# 保证以项目根目录为基准解析相对路径
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import logging as log
from app.aim import AimController
from app.capture import ScreenCapturer
from app.config import Config, ConfigError
from app.detector import Detector
from app.output import create_output
from app.pipeline import Pipeline
from app.runtime import RuntimeState
from app.tracker import TargetTracker


class Application:
    """把状态、设备、流水线组装成一个可启停的整体。"""

    def __init__(self) -> None:
        self.cfg = Config.load()
        self.state = RuntimeState()

        self.capturer = ScreenCapturer(self.cfg.monitor, self.cfg.capture_size)
        self.detector = Detector(self.cfg.model_abspath, self.cfg.imgsz)
        self.tracker = TargetTracker(self.cfg, frame_size=self.cfg.capture_size)
        self.aim = AimController()
        self.output = create_output(self.cfg, self.state)
        self.pipeline = Pipeline(
            self.state, self.cfg, self.capturer, self.detector,
            self.tracker, self.aim, self.output,
        )
        # 必须用 RLock：reload_model / set_output_mode / switch_monitor
        # 都在持锁状态下调用 self.stop() / self.start()，而它们内部同样要拿锁。
        # 用普通 Lock 会自锁死。
        self._lock = threading.RLock()
        self._started = False

    # ------------------------------------------------------------------
    def prepare(self) -> None:
        """启动时预加载模型，让 UI 能读到模式和部位列表。

        模型加载失败不致命：UI 会显示"无可用模式"，用户可重新选模型。
        """
        try:
            self._load_model()
            self._normalize_mode_and_part()
        except Exception as e:
            log.warn(f"模型预加载失败: {e}")
            self.state.report_error(f"模型加载失败: {e}")

    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._load_model()
            self.capturer.open()
            try:
                self.output.connect()
            except Exception:
                self.capturer.close()
                raise
            self.pipeline.start()
            self._started = True
            log.info("application started")

    def _load_model(self) -> None:
        if not self.detector.session:
            self.detector.load()
        self.tracker.set_spec(self.detector.spec)
        self.tracker.set_frame_size(self.cfg.capture_size)

    def reload_model(self, path: str) -> Detector:
        """切换模型：构建新 detector（不加载）→ 返回给调用方去后台加载。

        加载 40MB ONNX 要 1~2 秒，必须放到后台线程，否则界面冻结。

        前置条件：程序必须已停止（UI 会拦住运行中的切换）。
        仍然做一次强制兜底，因为 DirectML 会话若在另一个线程正跑
        session.run() 时被析构，那次 run() 会永久阻塞（实测可复现）。
        """
        with self._lock:
            if self._started:
                log.warn("reload_model: 运行中切换模型，先强制停止")
                self.stop()
            if self.pipeline.alive:
                raise RuntimeError("流水线线程未能停止，请稍后重试")

            self.cfg.model_path = path
            self._pending_was_running = False
            det = Detector(self.cfg.model_abspath, self.cfg.imgsz)
            self._pending_model = det
            return det

    def apply_loaded_model(self, det: Detector) -> dict:
        """后台加载完成后调用：应用新模型。

        只做替换，不自动启动——启动由用户点「启动」触发。
        这样切换模型永远发生在停机状态，不存在与推理线程争用会话的问题。
        """
        with self._lock:
            if det.session is None:
                raise RuntimeError("模型尚未加载")

            self.detector = det
            self.pipeline.det = det
            self.tracker.set_spec(det.spec)
            # 换模型后帧尺寸可能变（imgsz 不同），必须同步，否则准心中心算错
            self.tracker.set_frame_size(self.cfg.capture_size)
            self.state.report_error("")     # 清掉旧错误
            self._normalize_mode_and_part()
            caps = self.model_capabilities()
            self._pending_model = None
            self._pending_was_running = False

        log.info(f"model applied: {os.path.basename(det.model_path)}")
        return {"ok": True, "caps": caps}

    def _normalize_mode_and_part(self) -> None:
        """把 target_mode / aim_part 纠正到新模型真实支持的范围内。"""
        spec = self.detector.spec
        if not spec or not spec.modes:
            return

        mode = spec.mode(self.cfg.target_mode) or spec.default_mode()
        if mode is None:
            return
        if mode.name != self.cfg.target_mode:
            log.info(f"目标模式自动纠正: {self.cfg.target_mode} -> {mode.name}")
            self.cfg.target_mode = mode.name
            self.state.set("target_mode", mode.name)

        if self.cfg.aim_part not in mode.parts and mode.parts:
            log.info(f"瞄准部位自动纠正: {self.cfg.aim_part} -> {mode.parts[0]}")
            self.cfg.aim_part = mode.parts[0]
            self.state.set("aim_part", mode.parts[0])

    def set_target_mode(self, mode_name: str) -> None:
        """切换目标模式，并纠正部位到该模式支持的范围内。"""
        spec = self.detector.spec
        if spec is not None:
            m = spec.mode(mode_name)
            if m is None:
                raise ValueError(f"当前模型没有模式: {mode_name}")
            if self.cfg.aim_part not in m.parts and m.parts:
                self.cfg.aim_part = m.parts[0]
                self.state.set("aim_part", m.parts[0])
        self.cfg.target_mode = mode_name
        self.state.set("target_mode", mode_name)

    def model_capabilities(self) -> dict:
        """给 UI 用的模型能力描述。

        模型没加载成功时必须返回空能力，而不是抛异常 ——
        否则 UI 初始化就崩，用户连「换个模型」的机会都没有。
        用 getattr 兜底：即使 Detector 是旧版本/半初始化状态也不会炸。
        """
        spec = getattr(self.detector, "spec", None)
        if spec is None or not getattr(spec, "modes", None):
            return {"modes": [], "parts": {}}
        return {
            "modes": [{"name": m.name, "label": m.label, "parts": m.parts,
                       "head_estimated": getattr(m, "head_estimated", False)}
                      for m in spec.modes],
            "parts": {m.name: m.parts for m in spec.modes},
        }

    def set_output_mode(self, mode: str) -> None:
        """切换输出模式：kmbox / simulated。运行中切换会自动重启链路。"""
        if mode not in ("kmbox", "simulated"):
            raise ValueError(f"未知输出模式: {mode}")
        if mode == self.cfg.output_mode and self._started:
            return

        with self._lock:
            was_running = self._started
            if was_running:
                self.stop()
            self.cfg.output_mode = mode
            self.output = create_output(self.cfg, self.state)
            self.pipeline.set_output(self.output)
            if was_running:
                self.start()
        log.info(f"输出模式 -> {mode}")

    def switch_monitor(self, monitor: int) -> None:
        """运行时切换显示器：停流 → 换屏 → 重启流。"""
        with self._lock:
            if not self._started:
                self.cfg.monitor = monitor
                self.capturer.monitor = monitor
                return
            was_running = self._started
            if was_running:
                self.pipeline.stop()
            self.cfg.monitor = monitor
            self.capturer.set_monitor(monitor)
            self.capturer.open()
            if was_running:
                self.pipeline.start()

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
            self.pipeline.stop()
            self.output.close()
            self.capturer.close()
            log.info("application stopped")

    def save(self, cfg: Config) -> str:
        path = cfg.save()
        log.info(f"config saved: {path}")
        return path

    @property
    def running(self) -> bool:
        return self._started


def _enable_dpi_awareness() -> None:
    """让 Qt 和 dxcam 拿到物理像素，避免 125%/150% 缩放下坐标错位。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main() -> int:
    _enable_dpi_awareness()

    from PySide6.QtWidgets import QApplication

    qapp = QApplication(sys.argv)
    qapp.setStyle("Fusion")
    # QMessageBox 是原生顶层窗口，不继承主窗口的 QSS，必须全局设置，
    # 否则深色文字会落在深色透明背景上，变成「黑底黑字」
    from ui import dialogs, theme

    qapp.setStyleSheet(theme.APP_QSS + theme.DIALOG_QSS)

    try:
        app = Application()
    except ConfigError as e:
        dialogs.error(None, "配置错误", f"config.json 有问题：\n\n{e}")
        return 2

    log.info("application constructed")

    # 预加载模型：UI 需要读取模式和部位列表
    app.prepare()
    log.info("model prepare finished")

    from ui.window import MainWindow

    window = MainWindow(
        state=app.state,
        cfg=app.cfg,
        on_start=app.start,
        on_stop=app.stop,
        on_save=app.save,
        on_reload_model=app.reload_model,
        on_apply_model=app.apply_loaded_model,
        on_capabilities=app.model_capabilities,
        on_mode_changed=app.set_target_mode,
        on_monitor_switch=app.switch_monitor,
        on_output_mode_changed=app.set_output_mode,
    )

    # 日志回灌到 UI（跨线程安全，内部走 Signal）
    log.set_callback(window.append_log)

    window.show()
    log.info("window shown")
    try:
        return qapp.exec()
    finally:
        app.stop()


def _run_guarded() -> int:
    """包一层全局异常兜底。

    打包后 --windows-console-mode=disable 会让未捕获异常彻底静默：
    没有控制台、没有 traceback，只剩一个退出码。用户和开发者都无从下手。
    这里把完整 traceback 写进 exe 同目录的 crash.log，并在可能时弹窗。
    """
    try:
        return main()
    except SystemExit:
        raise
    except BaseException:
        import traceback

        tb = traceback.format_exc()
        try:
            target = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])),
                                  "crash.log")
            with open(target, "a", encoding="utf-8") as f:
                f.write("\n" + "=" * 60 + "\n")
                f.write(tb)
        except Exception:
            pass
        try:
            log.error("未捕获异常:\n" + tb)
        except Exception:
            pass
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None, tb[-1500:], "System Monitor - 启动失败", 0x10)
        except Exception:
            pass
        return 3


if __name__ == "__main__":
    sys.exit(_run_guarded())
