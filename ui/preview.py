"""预览控件：深色主题下的画面渲染。

关键点：
- QImage 不复制 numpy 内存，统一 .copy() 避免 use-after-free。
- 画面四周留 1px 描边 + 圆角，融入深色卡片。
- 绘制颜色与主题一致：目标框用青、锁定目标用琥珀、头部点用白。
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

from app.types import Target
from ui import theme

BOX_COLOR = (238, 211, 34)      # BGR：青 #22d3ee
LOCK_COLOR = (36, 191, 251)     # BGR：琥珀 #fbbf24
HEAD_COLOR = (247, 237, 229)    # BGR：近白
CROSS_COLOR = (238, 211, 34)
FOV_COLOR = (61, 42, 31)        # BGR：暗蓝边框 #1f2a3d

# 瞄准点：亮洋红，与目标框（青/琥珀）、头部点（白）都不撞色，
# 在任何背景上都能一眼区分出来。
AIM_COLOR = (255, 0, 255)       # BGR：洋红 #ff00ff
AIM_LINE_COLOR = (200, 0, 200)  # 连线略暗，避免抢视觉
AIM_PART_LABEL = {"head": "头", "neck": "颈", "chest": "胸"}


class PreviewWidget(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet(
            f"background-color: {theme.PREVIEW_BG};"
            f"border: 1px solid {theme.BORDER};"
            f"border-radius: 12px;"
            f"color: {theme.TEXT_FAINT};"
            f"font-size: 13px;"
        )
        self._placeholder = "待机中"
        self.setText(self._placeholder)

    # ------------------------------------------------------------------
    def show_frame(
        self,
        frame: np.ndarray,
        targets: Sequence[Target] = (),
        fps: float = 0.0,
        detect_ms: float = 0.0,
        show_boxes: bool = True,
        show_fov: bool = True,
        fov: float = 120.0,
        locked_tid: int | None = None,
        aim_point: tuple[float, float] | None = None,
        aim_part: str = "",
    ) -> None:
        if frame is None or frame.size == 0:
            return

        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2

        if show_boxes:
            self._draw_targets(canvas, targets, locked_tid)

        # 准心
        cv2.line(canvas, (cx - 9, cy), (cx + 9, cy), CROSS_COLOR, 1)
        cv2.line(canvas, (cx, cy - 9), (cx, cy + 9), CROSS_COLOR, 1)

        if show_fov:
            cv2.circle(canvas, (cx, cy), int(fov), FOV_COLOR, 1, cv2.LINE_AA)

        # 瞄准点：这一帧准心正被拉向的位置
        if aim_point is not None:
            self._draw_aim_point(canvas, aim_point, aim_part, cx, cy)

        cv2.putText(canvas, f"{fps:.0f} FPS", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (61, 147, 52), 1)
        cv2.putText(canvas, f"{detect_ms:.1f} MS", (10, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (61, 147, 52), 1)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        hh, ww, ch = rgb.shape
        # copy() 必须加：QImage 不持有 numpy 内存所有权
        qimg = QImage(rgb.data, ww, hh, ch * ww, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(pix)

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_aim_point(canvas, pt, part: str, cx: int, cy: int) -> None:
        """画瞄准点：十字 + 圆圈 + 到准心的连线。

        为什么三个元素都要：
            圆点   —— 精确位置（1~2px 的偏差靠它看）
            十字   —— 在杂乱背景里也能一眼找到
            连线   —— 直接显示「准心还差多远」，这是判断是否收敛最快的方式
        """
        ax, ay = int(round(pt[0])), int(round(pt[1]))
        h, w = canvas.shape[:2]
        if not (0 <= ax < w and 0 <= ay < h):
            return

        # 连线：准心 → 瞄准点（虚线感：只画中点附近一小段，避免遮挡画面）
        dist = int(round(((ax - cx) ** 2 + (ay - cy) ** 2) ** 0.5))
        if dist > 12:
            cv2.line(canvas, (cx, cy), (ax, ay), AIM_LINE_COLOR, 1, cv2.LINE_AA)

        # 圆圈
        cv2.circle(canvas, (ax, ay), 6, AIM_COLOR, 1, cv2.LINE_AA)
        # 十字
        cv2.line(canvas, (ax - 9, ay), (ax + 9, ay), AIM_COLOR, 1, cv2.LINE_AA)
        cv2.line(canvas, (ax, ay - 9), (ax, ay + 9), AIM_COLOR, 1, cv2.LINE_AA)
        # 中心实点
        cv2.circle(canvas, (ax, ay), 1, AIM_COLOR, -1)

        # 部位名 + 剩余距离
        # 放在瞄准点下方而不是右上：上方是头部框和置信度数字的地盘，
        # 挤在一起会互相遮挡，看不清到底瞄的是哪。
        label = AIM_PART_LABEL.get(part, part or "aim")
        text = f"{label} {dist}px"
        tx, ty = ax - 14, ay + 22
        # 保证不画出画面外
        if ty > h - 4:
            ty = ay - 14
        if tx < 2:
            tx = 2
        if tx > w - 60:
            tx = w - 60
        # 先画黑底，保证任何背景上都读得清
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.rectangle(canvas, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 3),
                      (20, 20, 20), -1)
        cv2.putText(canvas, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, AIM_COLOR, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_targets(canvas: np.ndarray, targets: Sequence[Target], locked_tid) -> None:
        for t in targets:
            locked = t.tid == locked_tid
            color = LOCK_COLOR if locked else BOX_COLOR
            thickness = 2 if locked else 1

            x1, y1, x2, y2 = (int(v) for v in t.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            # 四角加粗，视觉更利落
            if locked:
                arm = max(4, (x2 - x1) // 5)
                for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                                       (x1, y2, 1, -1), (x2, y2, -1, -1)):
                    cv2.line(canvas, (px, py), (px + dx * arm, py), color, 2)
                    cv2.line(canvas, (px, py), (px, py + dy * arm), color, 2)

            if t.has_head:
                hx, hy = (int(v) for v in t.head)
                cv2.circle(canvas, (hx, hy), 3, HEAD_COLOR, -1)

            label = f"{t.conf:.2f}"
            cv2.putText(canvas, label, (x1, max(11, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)

    # ------------------------------------------------------------------
    def show_message(self, text: str) -> None:
        self.setPixmap(QPixmap())
        self.setText(text)

    def reset_placeholder(self) -> None:
        self.show_message(self._placeholder)
