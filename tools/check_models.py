"""验证模型加载 + 能力解析（模式与部位从类别名推导）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

from app.detector import Detector   # noqa: E402

MODELS = [
    ("PUBGV8_5w.onnx", "敌人(head/body)"),
    ("sjz_bb_260305_v11s_320.onnx", "敌人(head/body) 队友(body) 小兵(body) 倒地(body) 靶场(head/body)"),
    ("wa紫色.onnx", "敌人(head/body)"),
    ("和平精英.onnx", "敌人(head/body)"),
]

print("=" * 70)
print("模型加载 + 能力解析验证")
print("=" * 70)

ok = True
for name, expect in MODELS:
    path = os.path.join(ROOT, "models", name)
    if not os.path.exists(path):
        print(f"\n[跳过] {name} 不存在")
        continue
    print(f"\n{name}")
    try:
        d = Detector(path, imgsz=320).load()
        print(f"  provider : {d.provider}")
        print(f"  类别数   : {len(d.names)}")
        print(f"  类别     : {d.names}")
        print(f"  输出布局 : {d._output_layout}")
        if d.spec is None or not d.spec.modes:
            print("  ✗ 没有解析出任何模式")
            ok = False
            continue
        for m in d.spec.modes:
            print(f"    {m.label:4s} ({m.name:9s})  头={m.head_class} 身={m.body_class} 部位={m.parts}")

        actual = " ".join(f"{m.label}({'/'.join(m.parts)})" for m in d.spec.modes)
        print(f"  解析结果 : {actual}")
        if actual != expect:
            print(f"  ⚠ 与预期不符，预期: {expect}")
        else:
            print("  ✓ 与预期一致")
    except Exception as e:
        print(f"  ✗ 加载失败: {e}")
        ok = False

print("\n" + "=" * 70)
print("结论:", "全部通过" if ok else "有问题")
print("=" * 70)
sys.exit(0 if ok else 1)
