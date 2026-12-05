"""浅色玻璃风主题。

设计语言：
    底   #f1f3f7  极浅灰蓝，让白色卡片自然浮起
    面   #ffffff  卡片底，1px 淡边 + 12px 圆角，靠阴影感分层
    边   #e3e8ef  极淡边框
    主   #4f46e5  靛蓝，只用于强调和当前值
    成功 #10b981  绿
    警告 #f59e0b  琥珀
    危险 #ef4444  红
    文字 #0f172a 主文本；#64748b 次要；#94a3b8 占位

原则：
    - 不用纯黑，用 #0f172a 的墨蓝
    - 强调色只出现在「当前值」「选中态」「状态点」
    - 所有控件统一 8px 圆角，卡片 12px
    - 预览区用深色（游戏画面本身偏暗），形成强烈对比
"""

# 颜色常量，供 Python 侧绘制使用
BG = "#f1f3f7"
SURFACE = "#ffffff"
SURFACE_HI = "#f8fafc"
BORDER = "#e3e8ef"
BORDER_HI = "#cbd5e1"
TEXT = "#0f172a"
TEXT_DIM = "#64748b"
TEXT_FAINT = "#94a3b8"
ACCENT = "#4f46e5"
ACCENT_HI = "#6366f1"
SUCCESS = "#10b981"
WARN = "#f59e0b"
DANGER = "#ef4444"

# 预览区专用（保持深色，和游戏画面一致）
PREVIEW_BG = "#0f1419"

APP_QSS = f"""
QWidget {{
    background: transparent;
    color: {TEXT};
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 12px;
}}

QMainWindow {{
    background-color: {BG};
}}

/* ---------- 卡片 ---------- */
QGroupBox {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    margin-top: 16px;
    padding: 14px 12px 10px 12px;
    font-size: 11px;
    font-weight: 600;
    color: {TEXT_DIM};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 2px;
    padding: 0 6px;
    color: {TEXT_FAINT};
    letter-spacing: 1px;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {SURFACE_HI};
    border-color: {ACCENT};
    color: {ACCENT};
}}
QPushButton:pressed {{
    background-color: {BORDER};
}}
QPushButton:disabled {{
    color: {TEXT_FAINT};
    border-color: {BORDER};
    background-color: {SURFACE_HI};
}}

/* ---------- 输入 ---------- */
QComboBox, QLineEdit {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 10px;
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
}}
QComboBox:hover, QLineEdit:hover {{
    border-color: {BORDER_HI};
}}
QComboBox:focus, QLineEdit:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: {SURFACE_HI};
    selection-color: {ACCENT};
}}

/* ---------- 滑块 ---------- */
QSlider::groove:horizontal {{
    background: {BORDER};
    height: 4px;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {SURFACE};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
    border: 2px solid {ACCENT};
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT};
    border-color: {ACCENT};
}}

/* ---------- 复选 ---------- */
QCheckBox {{
    color: {TEXT_DIM};
    spacing: 9px;
    font-size: 12px;
}}
QCheckBox:hover {{
    color: {TEXT};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER_HI};
    background-color: {SURFACE};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}

/* ---------- 日志 ---------- */
QTextEdit {{
    background-color: {SURFACE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px 12px;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
    selection-background-color: {BORDER};
}}

/* ---------- 滚动 ---------- */
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0;
    border: none;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_HI};
    min-height: 24px;
    border-radius: 3px;
}}
QScrollBar::handle:vertical:hover {{
    background: {TEXT_FAINT};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
    background: none;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
}}

/* ---------- 标签 ---------- */
QLabel {{
    background: transparent;
    color: {TEXT};
}}
"""

# 开始按钮：靛蓝实心白字
BTN_START_QSS = f"""
QPushButton {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    background-color: {ACCENT};
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 12px;
}}
QPushButton:hover {{
    background-color: {ACCENT_HI};
}}
QPushButton:pressed {{
    background-color: #4338ca;
}}
"""

# 停止按钮：白底红字描边
BTN_STOP_QSS = f"""
QPushButton {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    background-color: {SURFACE};
    color: {DANGER};
    border: 1px solid {DANGER};
    border-radius: 10px;
    padding: 12px;
}}
QPushButton:hover {{
    background-color: #fef2f2;
}}
QPushButton:pressed {{
    background-color: #fee2e2;
}}
"""

# 状态文字
STATUS_OK = f"color: {SUCCESS}; font-size: 11px; font-weight: 600;"
STATUS_WARN = f"color: {WARN}; font-size: 11px; font-weight: 600;"
STATUS_IDLE = f"color: {TEXT_FAINT}; font-size: 11px; font-weight: 600;"
STATUS_ERR = f"color: {DANGER}; font-size: 11px; font-weight: 600;"

# 数值强调
VALUE_STYLE = f"color: {ACCENT}; font-size: 11px; font-weight: 700;"
LABEL_STYLE = f"color: {TEXT_FAINT}; font-size: 10px; font-weight: 600; letter-spacing: 0.5px;"

# ----------------------------------------------------------------------
# 对话框样式：QMessageBox 走系统原生窗口，不会自动继承 APP_QSS，
# 必须单独设置，否则会出现「黑底黑字」看不清。
DIALOG_QSS = f"""
QMessageBox {{
    background-color: {SURFACE};
}}
QMessageBox QLabel {{
    color: {TEXT};
    background: transparent;
    font-size: 12px;
    min-width: 320px;
}}
QMessageBox QPushButton {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 6px 20px;
    min-width: 72px;
    font-size: 12px;
    font-weight: 600;
}}
QMessageBox QPushButton:hover {{
    background-color: {SURFACE_HI};
    border-color: {ACCENT};
    color: {ACCENT};
}}
QMessageBox QPushButton:pressed {{
    background-color: {BORDER};
}}
QMessageBox QPushButton:default {{
    background-color: {ACCENT};
    color: #ffffff;
    border-color: {ACCENT};
}}
QMessageBox QPushButton:default:hover {{
    background-color: {ACCENT_HI};
}}
"""

# 详情文本框（长错误信息用）
DIALOG_DETAIL_QSS = f"""
QTextEdit {{
    background-color: {SURFACE_HI};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
}}
"""
