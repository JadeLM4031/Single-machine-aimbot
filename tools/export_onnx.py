"""把 .pt 导出为 .onnx，用于一致性验证。

导出参数与训练时保持一致：
    imgsz=320, opset=12, simplify=True, dynamic=False
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    src = os.path.normpath(os.path.join(ROOT, "..", "aimbot", "models", "PUBGV8_5w.pt"))
    out_dir = os.path.join(ROOT, "models")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(src):
        print(f"源模型不存在: {src}")
        return 2

    print(f"导出: {src}")
    from ultralytics import YOLO

    model = YOLO(src)
    path = model.export(
        format="onnx",
        imgsz=320,
        opset=12,
        simplify=True,
        dynamic=False,
        half=False,
    )
    print(f"导出完成: {path}")

    # 移到项目 models 目录
    import shutil

    dst = os.path.join(out_dir, "PUBGV8_5w.onnx")
    if os.path.abspath(path) != os.path.abspath(dst):
        shutil.move(path, dst)
    size = os.path.getsize(dst) / 1024 / 1024
    print(f"已保存: {dst}  ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
