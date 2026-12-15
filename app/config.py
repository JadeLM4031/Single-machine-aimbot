"""配置：dataclass + 白名单 + 类型校验 + 原子写。

设计原则：
- 只有这里定义过的字段才会被读取，json 里多出来的 key 直接忽略。
- 类型不符立即抛 ConfigError，不带病运行。
- 保存走 tempfile + os.replace，断电不会写坏文件。
- 模型路径支持相对路径（相对项目根目录），换机器不崩。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional

# 项目根目录（本文件在 <root>/app/config.py）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 可选的触发热键。
#
# 2026-12-14 精简为 4 个：侧键1 / 侧键2 / Ctrl / 右键。
#   · 侧键 1/2  —— 鼠标经过 KMBox，盒子能直接读到，最稳
#   · 右键       —— 同样经过盒子；注意游戏里常被用作开镜，慎用
#   · Ctrl       —— 键盘直插电脑，盒子读不到，走本地 GetAsyncKeyState
#                   （见 output.py 的 _host_key_down 分支）
#
# 移除了 shift / alt：
#   它们和 ctrl 一样是键盘键，但用户不需要，留着只会让 UI 多两个无效选项。
TRIGGER_KEYS = ("xbutton1", "xbutton2", "ctrl", "right_mouse")
AIM_PARTS = ("head", "body")
TARGET_MODES = ("enemy", "teammate", "minion", "downed", "practice")
CAPTURE_SIZES = (320, 640)


class ConfigError(ValueError):
    """配置文件非法。"""


@dataclass
class Config:
    # ---- 捕获 ----
    monitor: int = 0
    capture_size: int = 320

    # ---- 模型 ----
    # 空字符串 = 自动挑 models/ 下的第一个 .onnx。
    # 模式与部位完全由模型类别名推导，没有「手动指定版本」的开关。
    model_path: str = ""
    imgsz: int = 320
    conf: float = 0.70
    # 默认目标模式：enemy。
    # 用户实测后改成 enemy（敌人），配合 和平精英.onnx 使用。
    target_mode: str = "enemy"

    # ---- 瞄准 ----
    # smooth: 平滑系数。语义与 6.6 版一致 —— **越大越快**（它是增益乘数）。
    #
    # 0.5 是 6.6 版的原值（config.json 的 SMOOTH_FACTOR）。
    # 实测该值下移植版与 6.6 零差异：到位 433~550ms、过冲 1.0px、微动 24~26 次。
    #
    # 调到 0.6 → 到位快一倍（217~300ms），但过冲升到 3px；
    # 调到 0.45 → 更稳，但明显变慢。
    #
    # ★ 当前默认 0.68 是用户实机调出来的值，比 6.6 原值快不少。
    #   代价是过冲会明显大于 1px（实测 0.6 时已 3px，0.68 更高）。
    #   用户已知晓并选择这个手感，不要再改回去。
    smooth: float = 0.68
    speed: float = 1.0
    aim_part: str = "head"
    # 默认触发键：xbutton2（鼠标侧键）。
    # 用侧键而不是右键：右键在游戏里通常是开镜，冲突；
    # 侧键平时不用，按住即锁，松开即停，不会误触。
    trigger_key: str = "xbutton2"
    fov: float = 130.0

    # ---- 时序预测（通用，不做弹道/下坠）----
    # lead_ms: 从「画面这一帧」到「位移真正生效」的链路延迟。
    #          6.6 实测最优 30ms（300px/s 横移稳态误差 0.74px）；
    #          当前默认 49ms 是用户实机调出的值，链路延迟比 6.6 环境更大。
    # lead_deadband: 速度低于此值视为静止，不外推（防抖）
    # max_lead_px: 外推量绝对上限（还会按部位宽度自适应收紧）
    # predict_alpha: EMA 速度估计的平滑系数
    predict_enable: bool = True
    lead_ms: int = 49
    lead_deadband: float = 12.0
    max_lead_px: float = 28.0
    predict_alpha: float = 0.25

    # ---- 瞄准点稳定（「死死锁住不乱动」的核心）----
    # aim_hold_px: 瞄准点偏离小于此值时完全不动，越界才更新（滞回）。
    #
    # 为什么需要它：YOLO 框中心在静止目标上仍有 σ=2~4px 的白噪声，
    # 噪声**方向每帧翻转**（实测 78%）。一阶低通只缩小幅度，消不掉方向翻转，
    # 准心会以 10~15px 幅度在目标点上高频画线 —— 这就是「乱晃」。
    #
    # 实测（单目标，σ=3px，180 帧）：
    #     aim_hold_px=0 → 方向翻转 78%，准心 x 范围 15.8px
    #     aim_hold_px=6 → 翻转  0%，范围 3.2px
    #
    # 阈值自动按目标宽度收紧：thr = min(aim_hold_px, max(3, w*0.22))。
    # 设 0 = 关闭滞回（回到纯低通，会恢复乱晃）。
    aim_hold_px: float = 6.0
    # aim_smooth: 越界后推进时的一阶低通 alpha（1.0 = 直接采用）。
    # 实测闭环下这个参数几乎无效（噪声被滞回挡住了），保留作微调用。
    aim_smooth: float = 1.0

    # ---- 落点控制（「0 过冲 + 恰好停住」的核心）----
    # brake_px: 保留字段，本版不再使用「减速区」机制。
    #           减速由 aim.py 的 EMIT_BUDGET_PX（单帧分摊）与
    #           观测刷新闸门（LATENCY_FRAMES）负责，语义更精确。
    #           留这个字段是为了兼容旧 config.json，读入后不影响行为。
    brake_px: float = 0.0

    # ---- 输出 ----
    # output_hz: 发射器频率。1000 = 与游戏鼠标采样率同频。
    # 帧内用 Ease-Out 二次曲线摊开：ratio(u) = 2u - u²。
    output_hz: int = 1000
    output_mode: str = "kmbox"
    # 模拟模式：不连硬件，位移只在内部累加。
    # sim_trigger_always: 模拟时「常按」触发键，方便观察锁定。
    sim_trigger_always: bool = False

    # ---- 行为（只保留实测有效的两项）----
    # reaction_delay: 目标丢失后多久不锁新目标（消除 0ms 秒切）
    # engage_delay: 新锁定后增益从 engage_gain_min 缓升到 1.0
    reaction_delay: bool = True
    reaction_ms_min: int = 40
    reaction_ms_max: int = 80
    engage_delay: bool = True
    engage_ms_min: int = 80
    engage_ms_max: int = 140
    engage_gain_min: float = 0.75

    # ---- KMBox ----
    # kmbox_uuid 就是盒子的 MAC/UUID（旧项目里叫 KMBOX_MAC），在盒子底部标签上。
    # 默认值与旧项目保持一致，不要改成空串 —— 空 UUID 会被校验放行，
    # 但要到真正连盒子时才报错，排查成本高得多。
    kmbox_ip: str = "192.168.2.168"
    kmbox_port: str = "64532"
    kmbox_uuid: str = "B7510C3D"

    # ---- 显示 ----
    preview: bool = True
    show_boxes: bool = True
    show_fov: bool = True

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.capture_size not in CAPTURE_SIZES:
            raise ConfigError(f"capture_size 只能是 {CAPTURE_SIZES}")
        if self.imgsz not in (320, 640):
            raise ConfigError("imgsz 只能是 320 / 640")
        if not (0.01 <= self.conf <= 1.0):
            raise ConfigError("conf 必须在 0.01 ~ 1.0")
        if self.target_mode not in TARGET_MODES:
            raise ConfigError(f"target_mode 只能是 {TARGET_MODES}（实际是否可用由模型决定）")
        if self.aim_part not in AIM_PARTS:
            raise ConfigError(f"aim_part 只能是 {AIM_PARTS}")
        if self.trigger_key not in TRIGGER_KEYS:
            raise ConfigError(f"trigger_key 只能是 {TRIGGER_KEYS}")
        if not (1.0 <= self.fov <= 400.0):
            raise ConfigError("fov 必须在 1 ~ 400")
        if not (0.0 < self.smooth <= 1.0):
            raise ConfigError("smooth 必须在 (0, 1]")
        if not (0.1 <= self.speed <= 5.0):
            raise ConfigError("speed 必须在 0.1 ~ 5.0")

        # ---- 时序预测 ----
        if not (0 <= self.lead_ms <= 500):
            raise ConfigError("lead_ms 必须在 0 ~ 500")
        if not (0.0 <= self.lead_deadband <= 500.0):
            raise ConfigError("lead_deadband 必须在 0 ~ 500 px/s")
        if not (0.0 <= self.max_lead_px <= 400.0):
            raise ConfigError("max_lead_px 必须在 0 ~ 400")
        if not (0.02 <= self.predict_alpha <= 1.0):
            raise ConfigError("predict_alpha 必须在 0.02 ~ 1.0")

        # ---- 瞄准点稳定 ----
        if not (0.0 <= self.aim_hold_px <= 40.0):
            raise ConfigError("aim_hold_px 必须在 0 ~ 40（0 = 关闭滞回）")
        if not (0.02 <= self.aim_smooth <= 1.0):
            raise ConfigError("aim_smooth 必须在 0.02 ~ 1.0（1.0 = 关闭平滑）")
        if not (0.0 <= self.brake_px <= 200.0):
            raise ConfigError("brake_px 必须在 0 ~ 200（0 = 关闭刹车区）")

        # ---- 输出 ----
        if not (60 <= self.output_hz <= 2000):
            raise ConfigError("output_hz 必须在 60 ~ 2000")
        if self.output_mode not in ("kmbox", "simulated"):
            raise ConfigError("output_mode 只能是 kmbox / simulated")
        if self.output_mode == "kmbox":
            if not self.kmbox_ip:
                raise ConfigError("kmbox_ip 不能为空")
            port = str(self.kmbox_port)
            if not port.isdigit() or not (1 <= int(port) <= 65535):
                raise ConfigError("kmbox_port 必须是 1 ~ 65535 的端口号")
            # UUID 为空以前会被放行，直到连盒子时才失败 —— 现在启动即报错。
            # 它是盒子的 MAC，在盒子底部标签上，长度为 8 位十六进制。
            if not self.kmbox_uuid:
                raise ConfigError(
                    "kmbox_uuid 不能为空（盒子底部的 MAC，如 B7510C3D）")

        # ---- 行为区间 ----
        if self.reaction_ms_min > self.reaction_ms_max:
            raise ConfigError("reaction_ms_min 不能大于 reaction_ms_max")
        if self.engage_ms_min > self.engage_ms_max:
            raise ConfigError("engage_ms_min 不能大于 engage_ms_max")
        if not (0.0 <= self.engage_gain_min <= 1.0):
            raise ConfigError("engage_gain_min 必须在 0 ~ 1")

    # ------------------------------------------------------------------
    @property
    def model_abspath(self) -> str:
        """模型绝对路径。相对路径按项目根目录解析；空则自动找 models/。"""
        p = (self.model_path or "").strip()
        if not p:
            return self._auto_model_path()
        if os.path.isabs(p):
            return p
        return os.path.normpath(os.path.join(PROJECT_ROOT, p))

    # 自动挑选时的优先模型（按顺序找第一个存在的）。
    # 用户当前主力是 和平精英.onnx（头/身两类，实测最准），所以排第一；
    # 找不到才退回「按文件名排序取第一个」。
    AUTO_MODEL_PREFER = (
        "和平精英.onnx",
        "sjz_bb_260305_v11s_320.onnx",
        "wa紫色.onnx",
        "PUBGV8_5w.onnx",
    )

    @staticmethod
    def _auto_model_path() -> str:
        """models/ 下的 .onnx。

        先按 AUTO_MODEL_PREFER 的顺序找，找到就用；
        都不存在时退回「按文件名排序取第一个」；
        一个都没有返回空串（上层当「无可用模式」处理）。
        """
        d = os.path.join(PROJECT_ROOT, "models")
        try:
            present = {n.lower(): n for n in os.listdir(d)
                       if n.lower().endswith(".onnx")}
        except OSError:
            return ""
        if not present:
            return ""
        for want in Config.AUTO_MODEL_PREFER:
            if want.lower() in present:
                return os.path.join(d, present[want.lower()])
        return os.path.join(d, sorted(present.values())[0])

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        """从 json 读取。未知 key 忽略，类型不符抛 ConfigError 并指明字段名。"""
        path = path or os.path.join(PROJECT_ROOT, "config.json")
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ConfigError(f"读取 {os.path.basename(path)} 失败: {e}") from e
        if not isinstance(data, dict):
            raise ConfigError("config.json 顶层必须是对象")

        known = {f.name: f for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for k, v in data.items():
            if k not in known:
                continue          # 未知 key 直接忽略（旧配置兼容）
            want = known[k].type
            kwargs[k] = cls._coerce(k, v, want)
        return cls(**kwargs)

    @staticmethod
    def _coerce(name: str, value: Any, want: Any) -> Any:
        """按 dataclass 字段类型严格校验。

        json 里写 "0.5"（字符串）一律当类型错误，不做字符串→数字的宽容转换 ——
        「带病运行」比启动时报错难查得多。唯一例外是 bool：接受 0/1。
        """
        if want in (bool, "bool"):
            if not isinstance(value, bool):
                raise ConfigError(f"字段 {name} 类型不符（期望 bool，实际 {type(value).__name__}）")
            return value
        if want in (int, "int"):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"字段 {name} 类型不符（期望 int，实际 {type(value).__name__}）")
            return value
        if want in (float, "float"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"字段 {name} 类型不符（期望 float，实际 {type(value).__name__}）")
            return float(value)
        if want in (str, "str"):
            if not isinstance(value, str):
                raise ConfigError(f"字段 {name} 类型不符（期望 str，实际 {type(value).__name__}）")
            return value
        return value

    def save(self, path: Optional[str] = None) -> str:
        """原子写：先写临时文件再 os.replace，断电不会留下半个文件。"""
        path = path or os.path.join(PROJECT_ROOT, "config.json")
        data = asdict(self)
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return path
