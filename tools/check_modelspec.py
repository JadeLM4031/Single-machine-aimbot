"""验证模型能力解析：从类别名推导模式和部位。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

from app.modelspec import build_spec   # noqa: E402

CASES = [
    ("PUBG（head/body）", {0: "head", 1: "body"}),
    ("三角洲（7 类）", {
        0: "diren", 1: "direntoubu", 2: "duiyou", 3: "xiaobing",
        4: "daodi", 5: "bachan", 6: "bachangtou",
    }),
    ("纯身体模型", {0: "body"}),
    ("纯头模型", {0: "head"}),
    ("空元数据", {}),
    ("COCO（应全部跳过）", {0: "person", 1: "car", 2: "dog"}),
]

ok = True
for label, names in CASES:
    spec = build_spec(names)
    print(f"\n{'=' * 66}")
    print(f"{label}  类别={names}")
    print(f"{'=' * 66}")
    print(f"  可用模式: {spec.mode_labels()}  ({spec.mode_names()})")
    for m in spec.modes:
        print(f"    {m.label:4s} ({m.name:9s})  "
              f"头={m.head_class}  身={m.body_class}  "
              f"类别={m.classes}  部位={[p for p in m.parts]}")

    # 校验
    if not spec.modes:
        if label.startswith("COCO"):
            print("  ✓ 无可识别部位类 → 返回空模式列表（调用方会报错）")
        else:
            print("  ✗ 没有解析出任何模式")
            ok = False
        continue

    for m in spec.modes:
        if m.head_class is None and m.body_class is None:
            print(f"  ✗ 模式 {m.name} 没有任何类别")
            ok = False
        # 部位必须与类别一致。
        # 例外：估算头（单类 person 模型）没有 head_class，
        # 但 head 部位是合法可选的 —— 位置按人体比例推算。
        has_head_part = "head" in m.parts
        if has_head_part != (m.head_class is not None):
            if not (has_head_part and getattr(m, "head_estimated", False)):
                print(f"  ✗ 模式 {m.name} 部位与类别不一致")
                ok = False

# 关键断言
print("\n" + "=" * 66)
print("关键断言")
print("=" * 66)

pubg = build_spec({0: "head", 1: "body"})
assert pubg.mode_names() == ["enemy"], pubg.mode_names()
assert pubg.mode("enemy").head_class == 0
assert pubg.mode("enemy").body_class == 1
assert pubg.mode("enemy").parts == ["head", "body"]
print("  ✓ PUBG: 只有敌人模式，头=0 身=1，部位=[head, body]")

sjz_names = {0: "diren", 1: "direntoubu", 2: "duiyou", 3: "xiaobing",
             4: "daodi", 5: "bachan", 6: "bachangtou"}
sjz = build_spec(sjz_names)
assert sjz.mode_names() == ["enemy", "teammate", "minion", "downed", "practice"], \
    sjz.mode_names()
assert sjz.mode("enemy").head_class == 1 and sjz.mode("enemy").body_class == 0
assert sjz.mode("teammate").head_class is None and sjz.mode("teammate").body_class == 2
assert sjz.mode("practice").head_class == 6 and sjz.mode("practice").body_class == 5
print("  ✓ 三角洲: 5 个模式，敌人头=1 身=0，队友只有身=2，靶场头=6 身=5")

body_only = build_spec({0: "body"})
assert body_only.mode("enemy").parts == ["body"]
assert body_only.mode("enemy").head_class is None
print("  ✓ 纯身体模型: 部位只有 [body]，不会显示头部")

coco = build_spec({0: "person", 1: "car"})
print(f"  ✓ COCO 模型: 解析结果 {coco.mode_names()}（无有效部位类，走兜底）")

print("\n" + "=" * 66)
print("结论:", "全部通过" if ok else "有问题")
print("=" * 66)
sys.exit(0 if ok else 1)
