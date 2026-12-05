"""统一的对话框工具。

为什么需要：QMessageBox 是顶层原生窗口，**不会自动继承主窗口的 QSS**。
直接调用 QMessageBox.critical(...) 时，文字颜色可能来自系统主题，
而我们主窗口设了深色文字 + 透明背景，结果就是「黑底黑字」看不清。

设计：
- 简单的用 QMessageBox（带样式）
- 长文本用自绘对话框：正文放进只读 QTextEdit，内容多就滚动，
  不做"显示详情"折叠，一次性全列出来
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui import theme

# 超过这个长度就用可滚动对话框
SCROLL_THRESHOLD = 120


def _style(box: QMessageBox) -> QMessageBox:
    box.setStyleSheet(theme.DIALOG_QSS)
    return box


# ======================================================================
class TextDialog(QDialog):
    """可滚动的只读文本对话框：一次列全，不折叠。"""

    def __init__(self, parent: Optional[QWidget], title: str,
                 heading: str, body: str, icon: str = "error") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(520)
        self.setStyleSheet(theme.DIALOG_QSS + theme.DIALOG_DETAIL_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)

        head = QLabel(heading)
        head.setWordWrap(True)
        color = {"error": theme.DANGER, "warn": theme.WARN,
                 "info": theme.ACCENT}.get(icon, theme.TEXT)
        head.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 700;")
        lay.addWidget(head)

        view = QTextEdit()
        view.setReadOnly(True)
        view.setPlainText(body)
        view.setMinimumHeight(200)
        view.setStyleSheet(
            f"background-color: {theme.SURFACE_HI}; color: {theme.TEXT};"
            f"border: 1px solid {theme.BORDER}; border-radius: 8px;"
            f"padding: 10px; font-family: 'Cascadia Mono', Consolas, monospace;"
            f"font-size: 12px;"
        )
        lay.addWidget(view, stretch=1)

        row = QHBoxLayout()
        row.addStretch()
        btn = QPushButton("确定")
        btn.setDefault(True)
        btn.setFixedWidth(90)
        btn.setStyleSheet(theme.BTN_START_QSS)
        btn.clicked.connect(self.accept)
        row.addWidget(btn)
        lay.addLayout(row)

    @staticmethod
    def show_text(parent, title, heading, body, icon="error") -> None:
        dlg = TextDialog(parent, title, heading, body, icon)
        dlg.exec()


# ======================================================================
def _show(parent, title: str, text: str, kind: str) -> None:
    """kind: info / warn / error"""
    if len(text) <= SCROLL_THRESHOLD and "\n" not in text.strip():
        # 短消息：普通 QMessageBox（带样式）
        box = _style(QMessageBox(parent))
        box.setIcon({"info": QMessageBox.Information,
                     "warn": QMessageBox.Warning,
                     "error": QMessageBox.Critical}.get(kind, QMessageBox.Information))
        box.setWindowTitle(title)
        box.setText(text)
        box.setStandardButtons(QMessageBox.Ok)
        box.exec()
        return

    # 长消息：可滚动对话框，全部列出
    lines = text.splitlines()
    heading = lines[0] if lines else title
    body = "\n".join(lines[1:]).strip() or text
    TextDialog.show_text(parent, title, heading, body, kind)


def info(parent: Optional[QWidget], title: str, text: str) -> None:
    _show(parent, title, text, "info")


def warn(parent: Optional[QWidget], title: str, text: str) -> None:
    _show(parent, title, text, "warn")


def error(parent: Optional[QWidget], title: str, text: str) -> None:
    _show(parent, title, text, "error")


def confirm(parent: Optional[QWidget], title: str, text: str) -> bool:
    box = _style(QMessageBox(parent))
    box.setIcon(QMessageBox.Question)
    box.setWindowTitle(title)
    box.setText(text)
    box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    box.setDefaultButton(QMessageBox.No)
    return box.exec() == QMessageBox.Yes
