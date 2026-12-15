"""主窗口：深色玻璃风，只做展示和控件绑定。

与 app 层的关系：
    读  ← state.snapshot()           （30fps 定时器）
    写  → state.set(key, value)      （控件信号）
    命令 → 通过注入的回调 start/stop/save/reload_model

布局：
    ┌──────────────────────────────────────────────┐
    │  顶栏：标题 + 状态灯 + 实时指标               │
    ├───────────────────────────┬──────────────────┤
    │  预览画面（视觉重心）      │  设置面板（滚动）│
    │                           │                  │
    ├───────────────────────────┤                  │
    │  日志                     │                  │
    └───────────────────────────┴──────────────────┘
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.config import Config
from app.modelspec import PART_DISPLAY
from app.runtime import RuntimeState
from ui import dialogs, theme
from ui.preview import PreviewWidget

# 触发键下拉框：顺序与 config.TRIGGER_KEYS 一致（2026-12-14 精简为 4 个）。
# 侧键排前面 —— 它们经过 KMBox，读取最稳；右键在游戏里常被开镜占用。
TRIGGER_LABELS = ["鼠标侧键1", "鼠标侧键2", "Ctrl", "鼠标右键"]
TRIGGER_VALUES = ["xbutton1", "xbutton2", "ctrl", "right_mouse"]


class _LogBridge(QObject):
    """把任意线程的日志投递到 UI 线程。"""

    message = Signal(str)


class _StatusDot(QWidget):
    """状态指示灯：一个带柔和光晕的圆点。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._color = theme.TEXT_FAINT

    def set_color(self, color: str) -> None:
        if color != self._color:
            self._color = color
            self.update()

    def paintEvent(self, event) -> None:
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QColor, QPainter, QRadialGradient

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QColor(self._color)
        # 外圈光晕（浅色底上用低透明度，避免发灰）
        grad = QRadialGradient(QPointF(5, 5), 5)
        halo = QColor(c)
        halo.setAlpha(60)
        grad.setColorAt(0, halo)
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setBrush(grad)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QRectF(0, 0, 10, 10))
        # 实心圆
        p.setBrush(c)
        p.drawEllipse(QRectF(2.5, 2.5, 5, 5))
        p.end()


class _Metric(QWidget):
    """一组「标签 + 数值」的紧凑指标块。"""

    def __init__(self, label: str, unit: str = "", parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)

        self._label = QLabel(label)
        self._label.setStyleSheet(theme.LABEL_STYLE)
        self._value = QLabel("--")
        self._value.setStyleSheet(theme.VALUE_STYLE)
        self._unit = unit

        lay.addWidget(self._label)
        lay.addWidget(self._value)

    def set_value(self, text: str) -> None:
        self._value.setText(f"{text} {self._unit}".strip())


class MainWindow(QMainWindow):
    def __init__(
        self,
        state: RuntimeState,
        cfg: Config,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        on_save: Callable[[Config], str],
        on_reload_model: Callable[[str], object],
        on_version_changed: Callable[[str], None] | None = None,
        on_capabilities: Callable[[], dict] | None = None,
        on_mode_changed: Callable[[str], None] | None = None,
        on_monitor_switch: Callable[[int], None] | None = None,
        on_output_mode_changed: Callable[[str], None] | None = None,
        on_apply_model: Callable[[object], dict] | None = None,
    ) -> None:
        super().__init__()
        self.state = state
        self.cfg = cfg
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_save = on_save
        self._on_reload_model = on_reload_model
        self._on_apply_model = on_apply_model
        self._on_version_changed = on_version_changed
        self._on_capabilities = on_capabilities
        self._on_mode_changed = on_mode_changed
        self._on_monitor_switch = on_monitor_switch
        self._on_output_mode_changed = on_output_mode_changed
        self._mode_values: list[str] = []
        self._part_values: list[str] = []
        self._mode_parts: dict[str, list[str]] = {}
        self._monitor_values: list[int] = []
        self._last_drawn_ts: float = 0.0
        self._model_busy = False

        self._running = False
        self._log_lines: list[str] = []
        self._log_bridge = _LogBridge()
        self._log_bridge.message.connect(self._append_log)

        self.setWindowTitle("System Monitor")
        self.setMinimumSize(1080, 660)
        # 对话框样式一起设置：QMessageBox 不继承主窗口 QSS
        self.setStyleSheet(theme.APP_QSS + theme.DIALOG_QSS)

        self._build_ui()
        self._bind_signals()
        self._sync_from_config()
        self._refresh_monitors()
        self.refresh_capabilities()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)     # 与预览帧率对齐（~60fps）

        self._fps_timer = QTimer(self)
        self._fps_timer.timeout.connect(self._tick_metrics)
        self._fps_timer.start(120)

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        central.setStyleSheet(f"background-color: {theme.BG};")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        root.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(14)
        body.setContentsMargins(16, 4, 16, 16)

        body.addWidget(self._build_left(), stretch=1)
        body.addWidget(self._build_right())
        root.addLayout(body, stretch=1)

    # ---- 顶栏 ----
    def _build_header(self) -> QWidget:
        bar = QFrame()
        bar.setFixedHeight(64)
        bar.setStyleSheet(
            f"QFrame {{ background-color: {theme.SURFACE};"
            f" border-bottom: 1px solid {theme.BORDER}; }}"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(20)

        title = QLabel("SYSTEM MONITOR")
        title.setStyleSheet(
            f"color: {theme.TEXT}; font-size: 15px; font-weight: 700; letter-spacing: 3px;"
        )
        lay.addWidget(title)

        # 状态灯 + 文字
        status_box = QHBoxLayout()
        status_box.setSpacing(7)
        self._dot = _StatusDot()
        self.lbl_status = QLabel("未启动")
        self.lbl_status.setStyleSheet(theme.STATUS_IDLE)
        status_box.addWidget(self._dot)
        status_box.addWidget(self.lbl_status)
        lay.addLayout(status_box)

        lay.addStretch()

        # 实时指标
        self.m_fps = _Metric("FPS", "")
        self.m_detect = _Metric("推理", "ms")
        self.m_out = _Metric("输出", "Hz")
        self.m_targets = _Metric("目标", "")
        for m in (self.m_fps, self.m_detect, self.m_out, self.m_targets):
            lay.addWidget(m)

        return bar

    # ---- 左侧：预览 + 日志 ----
    def _build_left(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        self.preview = PreviewWidget()
        lay.addWidget(self.preview, stretch=1)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(84)
        self.log_box.setPlaceholderText("运行日志")
        lay.addWidget(self.log_box)

        return w

    # ---- 右侧：设置面板 ----
    def _build_right(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(330)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        panel = QWidget()
        panel.setFixedWidth(310)
        pl = QVBoxLayout(panel)
        pl.setSpacing(10)
        pl.setContentsMargins(0, 6, 10, 6)

        self.btn_toggle = QPushButton("启 动")
        self.btn_toggle.setFixedHeight(46)
        self.btn_toggle.setStyleSheet(theme.BTN_START_QSS)
        pl.addWidget(self.btn_toggle)

        pl.addWidget(self._build_aim_group())
        pl.addWidget(self._build_behavior_group())
        pl.addWidget(self._build_device_group())
        pl.addWidget(self._build_model_group())
        pl.addWidget(self._build_display_group())

        self.btn_save = QPushButton("保存配置")
        pl.addWidget(self.btn_save)
        pl.addStretch()

        scroll.setWidget(panel)

        for w in panel.findChildren(QComboBox) + panel.findChildren(QSlider):
            w.installEventFilter(self)
        return scroll

    # ---- 分组：瞄准 ----
    def _build_aim_group(self) -> QGroupBox:
        g = QGroupBox("瞄准")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(10)
        grid.setHorizontalSpacing(8)

        row = 0
        grid.addWidget(self._caption("触发键"), row, 0)
        self.combo_trigger = QComboBox()
        self.combo_trigger.addItems(TRIGGER_LABELS)
        grid.addWidget(self.combo_trigger, row, 1)

        row += 1
        grid.addWidget(self._caption("部位"), row, 0)
        self.combo_part = QComboBox()
        grid.addWidget(self.combo_part, row, 1)

        row += 1
        self.slider_smooth, self.lbl_smooth = self._slider_row(grid, row, "平滑", 1, 100)
        row += 1
        self.slider_fov, self.lbl_fov = self._slider_row(grid, row, "视野", 20, 400)
        row += 1
        self.slider_speed, self.lbl_speed = self._slider_row(grid, row, "速度", 20, 200)
        row += 1
        self.slider_conf, self.lbl_conf = self._slider_row(grid, row, "置信", 1, 100)

        return g

    def _slider_row(self, grid: QGridLayout, row: int, caption: str,
                    lo: int, hi: int, show_caption: bool = True):
        """一行滑条：左侧说明（可选）+ 滑条 + 右侧数值。

        原来有 _slider_row / _compact_slider_row 两个函数，代码完全相同，
        只是后者不画 caption。合并成一个 show_caption 参数。
        """
        if show_caption:
            grid.addWidget(self._caption(caption), row, 0)
        wrap = QWidget()
        h = QHBoxLayout(wrap)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        value = QLabel("--")
        value.setFixedWidth(52)
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value.setStyleSheet(theme.VALUE_STYLE)
        h.addWidget(slider, stretch=1)
        h.addWidget(value)
        grid.addWidget(wrap, row, 1)
        return slider, value

    @staticmethod
    def _caption(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(theme.LABEL_STYLE)
        lbl.setFixedWidth(46)
        return lbl

    # ---- 分组：行为 ----
    def _build_behavior_group(self) -> QGroupBox:
        g = QGroupBox("行为")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(8)
        grid.setHorizontalSpacing(14)
        self.chk_reaction = QCheckBox("切换延迟")
        self.chk_engage = QCheckBox("开火延迟")
        self.chk_reaction.setToolTip("目标丢失后一段时间内不锁新目标，消除 0ms 秒切")
        self.chk_engage.setToolTip("新锁定后增益从低到高缓升，模拟认知延迟")
        grid.addWidget(self.chk_reaction, 0, 0)
        grid.addWidget(self.chk_engage, 0, 1)

        self.chk_predict = QCheckBox("时序预测")
        self.chk_predict.setToolTip(
            "按目标速度外推瞄准点，补偿采集+推理+发送的链路延迟。\n"
            "通用实现，不含弹道/下坠。")
        grid.addWidget(self.chk_predict, 1, 0)

        row = 2
        self.slider_lead, self.lbl_lead = self._slider_row(
            grid, row, "提前", 0, 200)
        row += 1
        self.slider_hz, self.lbl_hz = self._slider_row(
            grid, row, "输出", 100, 1000)
        return g

    # ---- 分组：设备 ----
    def _build_device_group(self) -> QGroupBox:
        g = QGroupBox("输入设备")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(9)
        grid.setHorizontalSpacing(8)

        grid.addWidget(self._caption("输出"), 0, 0)
        self.combo_output = QComboBox()
        self.combo_output.addItems(["KMBox（真实）", "模拟（不连盒子）"])
        self.combo_output.setToolTip(
            "模拟模式：不连接任何硬件，位移只在内部累加，用于测试和调参")
        grid.addWidget(self.combo_output, 0, 1)

        self.chk_sim_always = QCheckBox("模拟时常按触发键")
        self.chk_sim_always.setToolTip("勾选后模拟模式下锁定逻辑一直生效，方便观察")
        grid.addWidget(self.chk_sim_always, 1, 1)

        grid.addWidget(self._caption("IP"), 2, 0)
        self.edit_ip = QLineEdit()
        self.edit_ip.setPlaceholderText("192.168.2.168")
        grid.addWidget(self.edit_ip, 2, 1)

        grid.addWidget(self._caption("端口"), 3, 0)
        self.edit_port = QLineEdit()
        self.edit_port.setPlaceholderText("64532")
        grid.addWidget(self.edit_port, 3, 1)

        grid.addWidget(self._caption("UUID"), 4, 0)
        self.edit_uuid = QLineEdit()
        self.edit_uuid.setPlaceholderText("B7510C3D")
        self.edit_uuid.setToolTip(
            "盒子的 MAC / UUID，印在盒子底部标签上（8 位十六进制，如 B7510C3D）。\n"
            "旧项目里这个字段叫 KMBOX_MAC。\n"
            "留空会直接拒绝连接 —— 没有 UUID 时 kmNet.init 不可能成功。")
        grid.addWidget(self.edit_uuid, 4, 1)

        return g

    # ---- 分组：模型 ----
    def _build_model_group(self) -> QGroupBox:
        g = QGroupBox("模型")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(9)
        grid.setHorizontalSpacing(8)

        # 模式列表由模型类别名动态生成，加载模型后填充
        grid.addWidget(self._caption("模式"), 0, 0)
        self.combo_mode = QComboBox()
        self.combo_mode.setToolTip("由模型类别自动生成")
        grid.addWidget(self.combo_mode, 0, 1)

        # 模型文件：只读显示当前路径，点「浏览」自己选
        grid.addWidget(self._caption("文件"), 1, 0)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.edit_model = QLineEdit()
        self.edit_model.setReadOnly(True)
        self.edit_model.setPlaceholderText("点击 … 选择 .onnx 模型")
        self.btn_browse = QPushButton("…")
        self.btn_browse.setFixedWidth(34)
        self.btn_browse.setToolTip("选择模型文件")
        row.addWidget(self.edit_model, stretch=1)
        row.addWidget(self.btn_browse)
        grid.addLayout(row, 1, 1)

        grid.addWidget(self._caption("捕获"), 2, 0)
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.combo_size = QComboBox()
        self.combo_size.addItems(["320", "640"])
        self.combo_monitor = QComboBox()
        self.combo_monitor.setToolTip("选择要捕获的显示器")
        row2.addWidget(self.combo_size, stretch=1)
        row2.addWidget(self.combo_monitor, stretch=2)
        grid.addLayout(row2, 2, 1)

        return g

    # ---- 分组：显示 ----
    def _build_display_group(self) -> QGroupBox:
        g = QGroupBox("显示")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(8)
        grid.setHorizontalSpacing(14)
        self.chk_preview = QCheckBox("预览")
        self.chk_boxes = QCheckBox("检测框")
        self.chk_fov = QCheckBox("视野圈")
        grid.addWidget(self.chk_preview, 0, 0)
        grid.addWidget(self.chk_boxes, 0, 1)
        grid.addWidget(self.chk_fov, 1, 0)
        return g

    # ------------------------------------------------------------------
    # 信号
    # ------------------------------------------------------------------
    def _bind_signals(self) -> None:
        self.btn_toggle.clicked.connect(self._toggle)
        self.btn_save.clicked.connect(self._save)
        self.btn_browse.clicked.connect(self._browse_model)

        self.combo_trigger.currentIndexChanged.connect(self._on_trigger)
        self.combo_part.currentIndexChanged.connect(self._on_part)
        self.combo_mode.currentIndexChanged.connect(self._on_mode)

        self.slider_smooth.valueChanged.connect(self._on_smooth)
        self.slider_fov.valueChanged.connect(self._on_fov)
        self.slider_speed.valueChanged.connect(self._on_speed)
        self.slider_conf.valueChanged.connect(self._on_conf)

        self.chk_reaction.toggled.connect(lambda v: self._set_cfg("reaction_delay", v))
        self.chk_engage.toggled.connect(lambda v: self._set_cfg("engage_delay", v))
        self.chk_predict.toggled.connect(self._on_predict)
        self.slider_lead.valueChanged.connect(self._on_lead)
        self.slider_hz.valueChanged.connect(self._on_hz)
        self.combo_monitor.currentIndexChanged.connect(self._on_monitor_changed)
        self.combo_output.currentIndexChanged.connect(self._on_output_mode)
        self.chk_sim_always.toggled.connect(
            lambda v: self._set_cfg("sim_trigger_always", v))

        self.chk_preview.toggled.connect(lambda v: self.state.set("preview", v))
        self.chk_boxes.toggled.connect(lambda v: self.state.set("show_boxes", v))
        self.chk_fov.toggled.connect(lambda v: self.state.set("show_fov", v))

    def _set_cfg(self, key: str, value) -> None:
        setattr(self.cfg, key, value)

    def _on_trigger(self, idx: int) -> None:
        if 0 <= idx < len(TRIGGER_VALUES):
            self.state.set("trigger_key", TRIGGER_VALUES[idx])
            self.cfg.trigger_key = TRIGGER_VALUES[idx]

    def _on_part(self, idx: int) -> None:
        values = getattr(self, "_part_values", [])
        if 0 <= idx < len(values):
            self.state.set("aim_part", values[idx])
            self.cfg.aim_part = values[idx]

    def _on_mode(self, idx: int) -> None:
        values = getattr(self, "_mode_values", [])
        if not (0 <= idx < len(values)):
            return
        mode_name = values[idx]
        # 交给 Application 处理：切模式时可能要把部位纠正到该模式支持的范围
        if self._on_mode_changed:
            try:
                self._on_mode_changed(mode_name)
            except Exception as e:
                dialogs.warn(self, "切换失败", str(e))
                return
        self.cfg.target_mode = mode_name
        self.state.set("target_mode", mode_name)
        # 模式变了，部位选项也要跟着变
        self._apply_parts_for_mode(mode_name)

    # ---- 由模型能力驱动下拉框 ----
    def refresh_capabilities(self) -> None:
        """从当前模型读能力，重建模式/部位下拉框。"""
        caps = self._on_capabilities() if self._on_capabilities else None
        if not caps or not caps.get("modes"):
            self._mode_values = []
            self._part_values = []
            self.combo_mode.blockSignals(True)
            self.combo_mode.clear()
            self.combo_mode.setEnabled(False)
            self.combo_mode.blockSignals(False)
            self.combo_part.blockSignals(True)
            self.combo_part.clear()
            self.combo_part.setEnabled(False)
            self.combo_part.blockSignals(False)
            return

        modes = caps["modes"]
        self._mode_values = [m["name"] for m in modes]
        self._mode_parts = {m["name"]: m["parts"] for m in modes}
        # 哪些模式的「头」是按人体比例推算的（单类 person 模型）。
        # 用于把下拉项显示成「头部(估算)」，提醒用户精度不如真检测。
        self._mode_head_estimated = {
            m["name"]: bool(m.get("head_estimated", False)) for m in modes
        }

        # 当前模式不存在就回退到第一个
        current_mode = self.cfg.target_mode
        if current_mode not in self._mode_values:
            current_mode = self._mode_values[0]
            self.cfg.target_mode = current_mode

        self.combo_mode.blockSignals(True)
        self.combo_mode.clear()
        self.combo_mode.addItems([m["label"] for m in modes])
        self.combo_mode.setCurrentIndex(self._mode_values.index(current_mode))
        self.combo_mode.setEnabled(True)
        self.combo_mode.blockSignals(False)

        self._apply_parts_for_mode(current_mode)

    def _apply_parts_for_mode(self, mode_name: str) -> None:
        parts = getattr(self, "_mode_parts", {}).get(mode_name, [])
        self._part_values = list(parts)
        head_est = getattr(self, "_mode_head_estimated", {}).get(mode_name, False)

        self.combo_part.blockSignals(True)
        self.combo_part.clear()
        if parts:
            self.combo_part.addItems(
                [self._part_label(p, head_est) for p in parts])
            # 当前部位不在该模式支持范围内 → 回退到第一个
            cur = self.cfg.aim_part
            if cur not in parts:
                cur = parts[0]
                self.cfg.aim_part = cur
                self.state.set("aim_part", cur)
            self.combo_part.setCurrentIndex(parts.index(cur))
            self.combo_part.setEnabled(True)
        else:
            self.combo_part.setEnabled(False)
        self.combo_part.blockSignals(False)

    @staticmethod
    def _part_label(part: str, head_estimated: bool) -> str:
        """部位下拉框的显示名。

        头部是「按人体比例推算」的时候加 (估算) 后缀：
        单类 person 模型没有头框，这个位置是算出来的，不是检测出来的，
        必须让用户看得见差别 —— 否则会以为精度和真头框一样。
        """
        label = PART_DISPLAY.get(part, part)
        if part == "head" and head_estimated:
            label += "(估算)"
        return label

    # ---- 显示器枚举 ----
    def _refresh_monitors(self) -> None:
        """枚举真实显示器，填充下拉框。"""
        try:
            from app.capture import list_monitors

            monitors = list_monitors()
        except Exception as e:
            monitors = []
            self.append_log(f"枚举显示器失败: {e}")

        self._monitor_values = [m["index"] for m in monitors]

        self.combo_monitor.blockSignals(True)
        self.combo_monitor.clear()
        if monitors:
            for m in monitors:
                label = f"{m['width']}x{m['height']}"
                if m["primary"]:
                    label += " 主"
                self.combo_monitor.addItem(label)
            # 选中配置里的显示器
            if self.cfg.monitor in self._monitor_values:
                self.combo_monitor.setCurrentIndex(
                    self._monitor_values.index(self.cfg.monitor))
            else:
                self.combo_monitor.setCurrentIndex(0)
                self.cfg.monitor = self._monitor_values[0]
            self.combo_monitor.setEnabled(len(monitors) > 1)
        else:
            self.combo_monitor.addItem("未检测到")
            self.combo_monitor.setEnabled(False)
        self.combo_monitor.blockSignals(False)

        self.append_log(f"检测到 {len(monitors)} 个显示器")

    def _on_output_mode(self, idx: int) -> None:
        mode = "simulated" if idx == 1 else "kmbox"
        self.cfg.output_mode = mode
        # 模拟模式才允许勾选「常按触发键」
        self.chk_sim_always.setEnabled(mode == "simulated")

        # ★ 切回 KMBox 前必须把输入框里的值同步到 cfg。
        # 否则用的是启动时读进来的旧 IP/端口/UUID —— 用户在框里改了
        # 但没点「保存配置」就直接切模式，连接的还是旧参数，表现就是
        # 「明明填对了却连不上」。空值在这里就该拦下来，而不是等 kmNet.init 报错。
        if mode == "kmbox":
            self.cfg.kmbox_ip = self.edit_ip.text().strip()
            self.cfg.kmbox_port = self.edit_port.text().strip()
            self.cfg.kmbox_uuid = self.edit_uuid.text().strip()
            try:
                self.cfg.validate()
            except Exception as e:
                self.append_log(f"KMBox 参数有误：{e}")
                dialogs.error(self, "KMBox 参数有误", str(e))
                return

        if self._on_output_mode_changed:
            try:
                self._on_output_mode_changed(mode)
                self.append_log(f"输出模式: {'模拟（无硬件）' if mode == 'simulated' else 'KMBox'}")
            except Exception as e:
                dialogs.error(self, "切换输出模式失败", str(e))

    def _on_monitor_changed(self, idx: int) -> None:
        values = getattr(self, "_monitor_values", [])
        if not (0 <= idx < len(values)):
            return
        monitor = values[idx]
        self.cfg.monitor = monitor
        if self._running and self._on_monitor_switch:
            try:
                self._on_monitor_switch(monitor)
                self.append_log(f"已切换到显示器 {monitor}")
            except Exception as e:
                dialogs.error(self, "切换显示器失败", str(e))

    def _on_smooth(self, val: int) -> None:
        v = round(val / 100.0, 2)
        self.state.set("smooth", v)
        self.cfg.smooth = v
        self.lbl_smooth.setText(f"{v:.2f}")

    def _on_fov(self, val: int) -> None:
        self.state.set("fov", float(val))
        self.cfg.fov = float(val)
        self.lbl_fov.setText(f"{val}px")

    def _on_speed(self, val: int) -> None:
        v = round(val / 100.0, 2)
        self.state.set("speed", v)
        self.cfg.speed = v
        self.lbl_speed.setText(f"{v:.2f}")

    def _on_conf(self, val: int) -> None:
        v = round(val / 100.0, 2)
        self.state.set("conf", v)
        self.cfg.conf = v
        self.lbl_conf.setText(f"{v:.2f}")

    def _on_predict(self, on: bool) -> None:
        self.cfg.predict_enable = bool(on)
        self.state.set("predict_enable", bool(on))

    def _on_lead(self, val: int) -> None:
        self.cfg.lead_ms = int(val)
        self.lbl_lead.setText(f"{val}ms")

    def _on_hz(self, val: int) -> None:
        # 滑条是 100~1000，步进 50ms 量级；实际写入时就近取整到 10Hz
        hz = int(round(val / 10.0)) * 10
        self.cfg.output_hz = max(60, min(2000, hz))
        self.lbl_hz.setText(f"{self.cfg.output_hz}Hz")

    def _browse_model(self) -> None:
        """选模型文件并切换（同步执行）。

        安全约束：只有程序完全停止时才能换模型。
        运行中切换需要销毁正在被推理线程使用的 DirectML 会话，
        这会让那次 session.run() 永久阻塞（实测可稳定复现）。

        为什么同步：切换只会发生在停机状态，此时没有任何推理线程，
        加载 40MB ONNX 约 0.3~0.5s，用户点完按钮正好有个自然的停顿。
        异步要维护信号往返、busy 状态、失败兜底三条路径，
        任何一条漏掉就会永远停在「正在加载模型」，得不偿失。
        """
        from app.config import PROJECT_ROOT

        if self._running:
            dialogs.warn(
                self, "请先停止",
                "切换模型前请先点击「停 止」。\n\n"
                "运行中更换模型需要销毁正在推理的 DirectML 会话，"
                "会导致程序卡死。",
            )
            return

        current = self.cfg.model_abspath
        start_dir = os.path.dirname(current) if os.path.isfile(current) else os.path.join(
            PROJECT_ROOT, "models")

        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", start_dir, "ONNX 模型 (*.onnx);;所有文件 (*)"
        )
        if not path:
            return

        path = path.replace("\\", "/")
        # 项目内的用相对路径，项目外保留绝对路径
        try:
            rel = os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
            chosen = rel if not rel.startswith("..") else path
        except ValueError:
            chosen = path

        self.cfg.model_path = chosen
        self.edit_model.setText(chosen)

        if not self._on_reload_model:
            return

        self.append_log(f"正在加载模型: {os.path.basename(path)} ...")
        self._set_model_busy(True)
        # 同步加载期间界面不重绘，先强制刷一次日志，让用户看到进度
        QApplication.processEvents()

        try:
            det = self._on_reload_model(chosen)       # 构建 detector
            det.load()                                 # 耗时在这里
            if self._on_apply_model is not None:
                result = self._on_apply_model(det)     # 应用
            else:
                result = {"ok": True, "caps": None}
        except Exception as e:
            self._set_model_busy(False)
            info = f"{type(e).__name__}: {e}"
            self.append_log(f"模型加载失败: {info}")
            dialogs.error(self, "模型加载失败", info)
            return

        self._set_model_busy(False)

        if result and not result.get("ok", True):
            info = result.get("error", "未知错误")
            self.append_log(f"模型加载失败: {info}")
            dialogs.error(self, "模型加载失败", info)
            return

        self.append_log(f"模型已切换: {os.path.basename(path)}")
        self.refresh_capabilities()

    def _set_model_busy(self, busy: bool) -> None:
        self._model_busy = busy
        # 运行中或加载中都禁止点「选模型」：运行中换模型会卡死
        self.btn_browse.setEnabled(not busy and not self._running)
        self.btn_model_ready = not busy

    # ------------------------------------------------------------------
    # 配置同步
    # ------------------------------------------------------------------
    def _sync_from_config(self) -> None:
        c = self.cfg
        self.edit_ip.setText(c.kmbox_ip)
        self.edit_port.setText(str(c.kmbox_port))
        self.edit_uuid.setText(c.kmbox_uuid)
        self.edit_model.setText(c.model_path)

        out_idx = 1 if getattr(c, "output_mode", "kmbox") == "simulated" else 0
        self.combo_output.blockSignals(True)
        self.combo_output.setCurrentIndex(out_idx)
        self.combo_output.blockSignals(False)
        self.chk_sim_always.blockSignals(True)
        self.chk_sim_always.setChecked(getattr(c, "sim_trigger_always", False))
        self.chk_sim_always.setEnabled(out_idx == 1)
        self.chk_sim_always.blockSignals(False)

        self.combo_trigger.setCurrentIndex(
            TRIGGER_VALUES.index(c.trigger_key) if c.trigger_key in TRIGGER_VALUES else 0
        )
        # 模式/部位下拉框由 refresh_capabilities() 按模型能力填充，这里不写死
        self.combo_size.setCurrentIndex(0 if c.capture_size == 320 else 1)

        self.slider_smooth.setValue(int(c.smooth * 100))
        self.slider_fov.setValue(int(c.fov))
        self.slider_speed.setValue(int(c.speed * 100))
        self.slider_conf.setValue(int(c.conf * 100))
        self.lbl_smooth.setText(f"{c.smooth:.2f}")
        self.lbl_fov.setText(f"{int(c.fov)}px")
        self.lbl_speed.setText(f"{c.speed:.2f}")
        self.lbl_conf.setText(f"{c.conf:.2f}")

        self.chk_reaction.setChecked(c.reaction_delay)
        self.chk_engage.setChecked(c.engage_delay)

        self.chk_predict.blockSignals(True)
        self.chk_predict.setChecked(getattr(c, "predict_enable", True))
        self.chk_predict.blockSignals(False)

        self.slider_lead.blockSignals(True)
        self.slider_lead.setValue(int(getattr(c, "lead_ms", 40)))
        self.slider_lead.blockSignals(False)
        self.lbl_lead.setText(f"{int(getattr(c, 'lead_ms', 40))}ms")

        self.slider_hz.blockSignals(True)
        self.slider_hz.setRange(100, 1000)
        self.slider_hz.setValue(int(getattr(c, "output_hz", 1000)))
        self.slider_hz.blockSignals(False)
        self.lbl_hz.setText(f"{int(getattr(c, 'output_hz', 1000))}Hz")

        self.chk_preview.setChecked(c.preview)
        self.chk_boxes.setChecked(c.show_boxes)
        self.chk_fov.setChecked(c.show_fov)

        self.state.update(
            trigger_key=c.trigger_key,
            aim_part=c.aim_part,
            target_mode=c.target_mode,
            smooth=c.smooth,
            fov=float(c.fov),
            speed=c.speed,
            conf=c.conf,
            preview=c.preview,
            show_boxes=c.show_boxes,
            show_fov=c.show_fov,
            predict_enable=getattr(c, "predict_enable", True),
        )

    def _current_monitor(self) -> int:
        idx = self.combo_monitor.currentIndex()
        values = getattr(self, "_monitor_values", [])
        if 0 <= idx < len(values):
            return values[idx]
        return 0

    def _collect_config(self) -> Config:
        self.cfg.kmbox_ip = self.edit_ip.text().strip()
        self.cfg.kmbox_port = self.edit_port.text().strip()
        self.cfg.kmbox_uuid = self.edit_uuid.text().strip()
        # model_path 已在选择文件时写入 cfg，这里不覆盖
        self.cfg.capture_size = 320 if self.combo_size.currentIndex() == 0 else 640
        self.cfg.monitor = self._current_monitor()
        self.cfg.output_mode = "simulated" if self.combo_output.currentIndex() == 1 else "kmbox"
        self.cfg.sim_trigger_always = self.chk_sim_always.isChecked()
        self.cfg.validate()
        return self.cfg

    # ------------------------------------------------------------------
    # 启停
    # ------------------------------------------------------------------
    def _toggle(self) -> None:
        if self._running:
            self._do_stop()
        else:
            self._do_start()

    def _do_start(self) -> None:
        try:
            self._collect_config()
        except Exception as e:
            dialogs.error(self, "配置错误", str(e))
            return

        try:
            self._on_start()
        except Exception as e:
            self._on_stop()
            dialogs.error(self, "启动失败", str(e))
            return

        self._running = True
        self.btn_toggle.setText("停 止")
        self.btn_toggle.setStyleSheet(theme.BTN_STOP_QSS)
        # 运行中禁止换模型（会销毁正在推理的会话 → 卡死）
        self.btn_browse.setEnabled(False)
        self.lbl_status.setText("运行中")
        self.lbl_status.setStyleSheet(theme.STATUS_OK)
        self._dot.set_color(theme.SUCCESS)

    def _do_stop(self) -> None:
        try:
            self._on_stop()
        except Exception:
            pass
        self._running = False
        self.btn_toggle.setText("启 动")
        self.btn_toggle.setStyleSheet(theme.BTN_START_QSS)
        # 停止后恢复换模型
        self.btn_browse.setEnabled(not self._model_busy)
        self.lbl_status.setText("已停止")
        self.lbl_status.setStyleSheet(theme.STATUS_IDLE)
        self._dot.set_color(theme.TEXT_FAINT)
        self.m_fps.set_value("--")
        self.m_detect.set_value("--")
        self.m_out.set_value("--")
        self.m_targets.set_value("0")
        self.preview.reset_placeholder()

    def _save(self) -> None:
        try:
            path = self._on_save(self._collect_config())
        except Exception as e:
            dialogs.error(self, "保存失败", str(e))
            return
        self.append_log(f"配置已保存: {path}")

    # ------------------------------------------------------------------
    # 定时刷新
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if not self._running:
            return
        snap = self.state.snapshot()
        if snap.last_error:
            self.lbl_status.setText("异常")
            self.lbl_status.setStyleSheet(theme.STATUS_ERR)
            self._dot.set_color(theme.DANGER)
            self.preview.show_message(f"运行异常\n{snap.last_error}")
            return

        ctl = self.state.controls()
        # 只在「有新预览帧」时重绘：state.publish 会沿用上一次的 frame，
        # 若每 tick 都重绘，等于每 33ms 白白做一遍 cvtColor + copy + scaled，
        # 把 Qt 绘制队列塞满，肉眼就是卡顿。
        if snap.frame is not None and snap.frame_ts != self._last_drawn_ts:
            self._last_drawn_ts = snap.frame_ts
            self.preview.show_frame(
                snap.frame,
                targets=snap.targets,
                fps=snap.fps,
                detect_ms=snap.detect_ms,
                show_boxes=ctl.get("show_boxes", True),
                show_fov=ctl.get("show_fov", True),
                fov=ctl.get("fov", 120.0),
                locked_tid=snap.locked_tid,
                aim_point=snap.aim_point,
                aim_part=snap.aim_part,
            )

        master = ctl.get("master_enabled", True)
        simulated = ctl.get("simulated", False)
        if simulated:
            # 模拟模式明确标出，避免误以为在打真实输入
            self.lbl_status.setText("模拟运行" if master else "模拟·暂停")
            self.lbl_status.setStyleSheet(theme.STATUS_WARN)
            self._dot.set_color(theme.WARN)
        else:
            self.lbl_status.setText("运行中" if master else "已暂停")
            self.lbl_status.setStyleSheet(theme.STATUS_OK if master else theme.STATUS_WARN)
            self._dot.set_color(theme.SUCCESS if master else theme.WARN)

    def _tick_metrics(self) -> None:
        if not self._running:
            return
        snap = self.state.snapshot()
        self.m_fps.set_value(f"{snap.fps:.0f}")
        self.m_detect.set_value(f"{snap.detect_ms:.1f}")
        self.m_out.set_value(f"{snap.out_hz:.0f}")
        self.m_targets.set_value(str(len(snap.targets)))

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def append_log(self, line: str) -> None:
        """线程安全：任何线程都可调用，内部走 Signal 投递到 UI 线程。"""
        self._log_bridge.message.emit(line)

    def _append_log(self, line: str) -> None:
        self._log_lines.append(line)
        if len(self._log_lines) > 100:
            self._log_lines = self._log_lines[-100:]
        self.log_box.setText("\n".join(self._log_lines))
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        if isinstance(obj, (QComboBox, QSlider)) and event.type() == QEvent.Type.Wheel:
            return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._fps_timer.stop()
        if self._running:
            self._do_stop()
        event.accept()

