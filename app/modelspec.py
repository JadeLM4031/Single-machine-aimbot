"""从模型的类别名推导出「目标模式」和「瞄准部位」。

不硬编码任何模式列表：模型里有什么类，UI 就显示什么。

类别名解析规则（按子串匹配，中英文都认）：
    主体（谁）：diren/enemy/敌 → enemy
               duiyou/teammate/队友 → teammate
               xiaobing/minion/小兵 → minion
               daodi/downed/倒地 → downed
               bachang/practice/靶/靶场 → practice
               都匹配不上 → 默认 enemy（单主体模型，如 PUBG 的 head/body）
    部位（哪）：toubu/head/头 → head
               body/shen/身 → body

例：
    {0: 'head', 1: 'body'}
        → 单一主体 enemy，部位 [head, body]
    {0: 'diren', 1: 'direntoubu', 2: 'duiyou', 3: 'xiaobing',
     4: 'daodi', 5: 'bachan', 6: 'bachangtou'}
        → enemy(head=1, body=0), teammate(body=2),
          minion(body=3), downed(body=4), practice(head=6, body=5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---- 主体关键词 → 标准模式名 ----
SUBJECT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("enemy",    ("diren", "enemy", "敌人", "敌方")),
    ("teammate", ("duiyou", "teammate", "队友", "friend")),
    ("minion",   ("xiaobing", "minion", "小兵", "小怪")),
    ("downed",   ("daodi", "downed", "倒地", "knock")),
    ("practice", ("bachan", "bachang", "practice", "靶场", "靶子", "靶")),
]

# ---- 单类「人形」模型 ----
# 只框整个人、不区分头身的模型（类别名是 person/player 之类）。
# 这些类归到 enemy，身体部位来自检测框本身；
# 头部只能按人体比例估算（见 tracker 的 EST_HEAD_*）。
#
# 注意：这里只加 person 系关键词，不动 SUBJECT_RULES，
# 所以 sjz（diren/direntoubu/...）和 PUBG（head/body）的解析完全不受影响。
PERSON_RULES: Tuple[str, ...] = ("person", "people", "human", "player", "人物", "人形")

# ---- 部位关键词 → 标准部位名 ----
# 注意顺序：长词在前，避免 'tou' 抢先匹配掉 'toubu' 之外的情况
PART_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("head", ("toubu", "head", "tou", "头")),
    ("body", ("body", "shen", "身")),
]

# 模式显示名
MODE_DISPLAY = {
    "enemy":    "敌人",
    "teammate": "队友",
    "minion":   "小兵",
    "downed":   "倒地",
    "practice": "靶场",
}

PART_DISPLAY = {
    "head": "头部",
    "body": "身体",
}


@dataclass(frozen=True)
class ModeSpec:
    """一个目标模式的完整定义。"""
    name: str                      # enemy / teammate / ...
    label: str                     # 显示名（敌人 / 队友 / ...）
    head_class: Optional[int]      # 头部类别 id，没有则为 None
    body_class: Optional[int]      # 身体类别 id，没有则为 None
    # 头部是「模型真的框出来的」还是「按人体比例算出来的」。
    #
    # 单类模型（person）只有一个整个人框，没有头框。为了让打狙能瞄头，
    # 按解剖比例从整个人框反推头部位置 —— 但这是**猜**的，不是检测的。
    # 标出来是为了：
    #   1) UI 上显示「头部(估算)」，让用户知道精度不如真检测
    #   2) 追踪器据此走更保守的平滑参数（估算点噪声更大）
    head_estimated: bool = False

    @property
    def classes(self) -> List[int]:
        """该模式需要检测的类别 id 列表。"""
        return [c for c in (self.head_class, self.body_class) if c is not None]

    @property
    def parts(self) -> List[str]:
        """该模式可选的瞄准部位。"""
        out = []
        if self.head_class is not None or self.head_estimated:
            out.append("head")
        if self.body_class is not None:
            out.append("body")
        return out


@dataclass
class ModelSpec:
    """一个模型的完整能力描述，由类别名推导而来。"""
    names: Dict[int, str]
    modes: List[ModeSpec] = field(default_factory=list)

    # ------------------------------------------------------------------
    def mode(self, name: str) -> Optional[ModeSpec]:
        for m in self.modes:
            if m.name == name:
                return m
        return None

    def mode_names(self) -> List[str]:
        return [m.name for m in self.modes]

    def mode_labels(self) -> List[str]:
        return [m.label for m in self.modes]

    def default_mode(self) -> Optional[ModeSpec]:
        """优先敌人，其次第一个可用模式。"""
        return self.mode("enemy") or (self.modes[0] if self.modes else None)


# ----------------------------------------------------------------------
def _match(text: str, rules: List[Tuple[str, Tuple[str, ...]]]) -> Optional[str]:
    """按规则表匹配，返回标准名。"""
    low = str(text).lower()
    for canon, keywords in rules:
        for kw in keywords:
            if kw in low:
                return canon
    return None


def _subject_of(cls_name: str) -> Optional[str]:
    """提取主体。先去掉部位词，避免 'direntoubu' 被 body 规则干扰。"""
    low = str(cls_name).lower()
    # 先移除部位关键词，剩下的用来判主体
    for _, keywords in PART_RULES:
        for kw in keywords:
            if kw in low:
                low = low.replace(kw, "")
    return _match(low, SUBJECT_RULES)


def _part_of(cls_name: str) -> Optional[str]:
    return _match(cls_name, PART_RULES)


def _subject_of_person(cls_name: str) -> Optional[str]:
    """人形类（person/player/...）归到 enemy。

    这类模型只框整个人，不区分头身。返回 None 表示不是人形类。
    """
    low = str(cls_name).lower()
    # 含部位词的不算纯人形类（比如 person_head）
    for _, keywords in PART_RULES:
        for kw in keywords:
            if kw in low:
                return None
    for kw in PERSON_RULES:
        if kw in low:
            return "enemy"
    return None


def _is_body_default(cls_name: str) -> bool:
    """没有部位词的类默认是身体。

    包括两类：
      1. 纯主体类（diren/duiyou/xiaobing/daodi/bachan）
      2. 人形类（person/player/...）—— 只框整个人，没有头框

    这些类名只描述了「谁」，没描述「哪」，在检测模型里它们框的就是整个人。
    """
    low = str(cls_name).lower()
    # 含任何部位词就不是「纯主体」类
    for _, keywords in PART_RULES:
        for kw in keywords:
            if kw in low:
                return False
    # 已知主体，或人形类
    if _match(low, SUBJECT_RULES) is not None:
        return True
    return any(kw in low for kw in PERSON_RULES)


def build_spec(names: Dict[int, str]) -> ModelSpec:
    """从类别名构建模型能力描述。"""
    spec = ModelSpec(names=dict(names))
    if not names:
        # 没有元数据：按双分类兜底（0=头, 1=身）
        spec.modes = [ModeSpec("enemy", MODE_DISPLAY["enemy"], 0, 1)]
        return spec

    # 按主体分组：(subject) -> {part: cls_id}
    grouped: Dict[str, Dict[str, int]] = {}
    subjects_seen: List[str] = []
    # 来自人形类（person/player/...）的主体：头部靠比例推算，不是检测出来的
    person_subjects: set = set()

    for cls_id in sorted(names.keys()):
        raw = names[cls_id]
        part_name = _part_of(raw)          # 显式部位词（None = 类名里没写部位）
        part = part_name
        subject = _subject_of(raw)

        # 纯主体类（diren/duiyou/...）→ 默认身体
        if part is None and _is_body_default(raw):
            part = "body"

        # 既不是部位类也不是主体类（比如 person/car），跳过
        if part is None:
            continue

        # 有部位但没主体（PUBG 的 head/body）→ 归到 enemy
        if subject is None:
            subject = "enemy"

        grouped.setdefault(subject, {})
        # ---- 同一主体同一部位出现两次时，显式部位类优先 ----
        #
        # 典型冲突：模型同时有 `bachang`（纯主体，默认归为 body）
        # 和 `bachang_body`（显式身体类）。旧规则「保留 id 较小的」
        # 会选中 bachang(4)，把 bachang_body(5) 丢掉 —— 结果是
        # 靶场模式的身体框来自「整个人」的检测框，而不是真正的身体框，
        # 导致身体瞄准点仍然偏向头部（用户实测反馈过）。
        #
        # 正确规则：
        #   1) 显式部位类（类名里带 body/head/... 词）永远优先于纯主体类
        #   2) 两者都是显式（或都是纯主体）时，才保留 id 较小的
        prev = grouped[subject].get(part)
        if prev is None:
            grouped[subject][part] = int(cls_id)
        else:
            prev_raw = str(names.get(prev, ""))
            prev_explicit = _part_of(prev_raw) is not None
            cur_explicit = part_name is not None
            if cur_explicit and not prev_explicit:
                grouped[subject][part] = int(cls_id)
            elif cur_explicit == prev_explicit and int(cls_id) < prev:
                grouped[subject][part] = int(cls_id)
        if subject not in subjects_seen:
            subjects_seen.append(subject)
        # 记录该主体是否来自「人形类」（person/player/...）。
        # 人形类只有一个整个人框，没有独立的头框，头部只能按比例推算。
        if _subject_of_person(raw) is not None:
            person_subjects.add(subject)

    # 按固定优先级排序，敌人永远排第一
    priority = ["enemy", "teammate", "minion", "downed", "practice"]
    ordered = [s for s in priority if s in grouped]
    ordered += [s for s in subjects_seen if s not in ordered]

    for subject in ordered:
        parts = grouped[subject]
        # 人形类（person）：模型只有一个整个人框，没有独立头框。
        # 这里标记 head_estimated=True，让下游知道「头部位置是按比例算的」：
        #   - parts 里会出现 "head"，但 UI 显示成「头部(估算)」
        #   - tracker 用更保守的平滑，因为估算点的噪声比检测点大
        is_person = subject in person_subjects and parts.get("head") is None
        spec.modes.append(ModeSpec(
            name=subject,
            label=MODE_DISPLAY.get(subject, subject),
            head_class=parts.get("head"),
            body_class=parts.get("body"),
            head_estimated=is_person,
        ))

    # 一个模式都没解析出来（比如 COCO 模型）→ 返回空列表，由调用方报错
    # 不造假模式：宁可让用户看到"这个模型不可用"，也不要静默锁不到人
    return spec
