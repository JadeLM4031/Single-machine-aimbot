"""共享数据类型。

全部是不可变语义（frozen dataclass），跨线程传递安全。
坐标一律为「捕获画面本地坐标」（左上角为原点），不是屏幕绝对坐标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

Box = Tuple[float, float, float, float]   # x1, y1, x2, y2
Point = Tuple[float, float]               # x, y


@dataclass(frozen=True)
class Detection:
    """检测器输出的原始框。"""

    box: Box
    conf: float
    cls: int

    @property
    def center(self) -> Point:
        return ((self.box[0] + self.box[2]) * 0.5, (self.box[1] + self.box[3]) * 0.5)

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class Target:
    """配对后的完整目标（头 + 身），含三个瞄准点。"""

    tid: int
    bbox: Box
    head: Point
    neck: Point
    chest: Point
    area: int
    conf: float
    has_head: bool
    # 各瞄准部位自身的尺寸（宽度），用于 aim 的精度因子。
    # 头部 20px 和身体 40px 需要不同的增益：小目标必须降增益防过冲。
    # 单独存一份，避免用整体 bbox 宽度去近似。
    head_w: float = 0.0
    body_w: float = 0.0
    # 头部位置是「模型检测出来的」还是「按人体比例推算的」。
    #
    # 单类模型（person）只有一个整个人框，没有头框。为了让打狙能瞄头，
    # tracker 按解剖比例从整个人框反推头部位置 —— 这是猜的。
    # True 表示 head 点是推算值，精度远不如真检测：
    #   - UI 显示「头部(估算)」
    #   - 下游可以据此收紧平滑（目前未用，留作后续调优）
    # 注意：has_head 仍为 False（模型确实没检出头），
    # 所以「头部漏检保持」逻辑不受影响。
    head_estimated: bool = False

    @property
    def center(self) -> Point:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def point(self, part: str) -> Point:
        """按部位取瞄准点。

        ★ 部位命名必须与 config.AIM_PARTS 一致：只有 "head" / "body"。

        历史 bug：这里曾经只认 "head"/"neck"/"chest"，而 UI 下拉框和
        config 传的是 "head"/"body"。于是选「身体」时 "body" 不在字典里，
        被 .get() 的默认值**静默回退到 head** —— 表现就是
        「部位选头和选身体，准心都瞄头」。用户实测发现过这个问题。

        现在把 "body" 显式映射到胸部（人体躯干中心），
        同时保留 neck/chest 作为内部别名（部分工具脚本在用）。
        """
        if part == "body":
            return self.chest
        return {"head": self.head, "neck": self.neck, "chest": self.chest}.get(
            part, self.head)

    def part_size(self, part: str) -> float:
        """按部位取「该部位自身的宽度」，供 aim 的精度因子使用。

        head 用头部框宽度（小目标，需要更强防过冲）；
        body / neck / chest 落在身体上，用身体框宽度。
        纯身体模式没有头部框时，head 也回退到身体宽度。

        ★ 历史 bug：旧实现只判断 part == "head"，其余一律走 body_w。
        但 body_w 为 0 时（只有头框、没身体框）会回退到 self.width，
        而 self.width 是整体 bbox 宽度 —— 瞄身体时算出的精度因子偏小，
        收敛被过度压制。现在 body 显式走 body_w，没有身体框才回退。
        """
        if part == "head" and self.head_w > 0.0:
            return self.head_w
        if self.body_w > 0.0:
            return self.body_w
        if self.head_w > 0.0:
            return self.head_w
        return self.width


@dataclass(frozen=True)
class Snapshot:
    """每帧发布的只读快照，UI 只消费这个。"""

    targets: Tuple[Target, ...] = ()
    locked_tid: Optional[int] = None
    locked: Optional[Target] = None
    fps: float = 0.0
    detect_ms: float = 0.0
    out_hz: float = 0.0          # 发射器实际发包速率（Hz）
    aim_engaged: bool = False
    # 本帧真正下发的瞄准点（画面本地坐标）。
    # 与 locked.point(part) 可能不同：开启时序预测后它会带提前量。
    # 预览用它画出「准心正被拉向哪里」，None 表示本帧没有瞄准。
    aim_point: Optional[Point] = None
    aim_part: str = ""            # 当前瞄准部位（head / neck / chest）
    frame: object = None          # numpy BGR，仅预览帧非 None
    frame_ts: float = 0.0         # 预览帧时间戳（秒），0 表示本帧无新画面
    offset: Tuple[int, int] = (0, 0)   # 捕获区域在屏幕上的左上角
    last_error: str = ""
