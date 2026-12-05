"""检测能力回归验证：确保模型在真实画面上确实能检出目标。

这个测试专门防一类 bug：预处理/解码/类别过滤写错，
导致「明明目标在框里却检不出来」。之前就出过类别索引写错
（用 b[3] 坐标当类别）导致全部框被过滤的问题。

用法：
    python tools/check_detection.py            # 用视频扫描
    python tools/check_detection.py <图片>      # 用指定图片
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

VIDEO = os.path.normpath(os.path.join(ROOT, "..", "aimbot",
                                      "cdc1f9819e8b3f337da7f8c19e9fb049.mp4"))


def scan_video(limit: int = 200):
    """扫描视频，找出一帧含目标的图。"""
    if not os.path.exists(VIDEO):
        return None
    cap = cv2.VideoCapture(VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // limit)
    frames = []
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w > 640:
            s = 640.0 / w
            f = cv2.resize(f, (640, int(h * s)), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    return frames


def main() -> int:
    img_path = sys.argv[1] if len(sys.argv) > 1 else None

    model = os.path.join(ROOT, "models", "PUBGV8_5w.onnx")
    if not os.path.exists(model):
        print(f"模型不存在: {model}")
        return 2

    from app.detector import Detector

    det = Detector(model, imgsz=320).load()
    print(f"模型: {os.path.basename(model)}")
    print(f"类别: {det.names}")
    print(f"模式: {[(m.name, m.head_class, m.body_class) for m in det.spec.modes]}")

    frames = []
    if img_path:
        f = cv2.imread(img_path)
        if f is None:
            print(f"读不到图片: {img_path}")
            return 2
        frames = [f]
    else:
        frames = scan_video() or []
        if not frames:
            print("没有测试素材（视频不存在）")
            return 2

    print(f"\n扫描 {len(frames)} 帧 ...")
    hit_frames = 0
    total_boxes = 0
    max_conf = 0.0
    best = None

    for idx, f in enumerate(frames):
        dets = det.detect(f, 0.3, [0, 1])
        if dets:
            hit_frames += 1
            total_boxes += len(dets)
            c = max(d.conf for d in dets)
            if c > max_conf:
                max_conf = c
                best = (idx, f, dets)

    print(f"\n{'=' * 56}")
    print(f"检出帧数: {hit_frames} / {len(frames)}")
    print(f"检出框总数: {total_boxes}")
    print(f"最高置信度: {max_conf:.3f}")
    print(f"{'=' * 56}")

    ok = hit_frames > 0 and max_conf >= 0.5

    if best:
        idx, f, dets = best
        print(f"\n最佳帧 #{idx}，{len(dets)} 个目标:")
        for d in dets:
            w_ = d.box[2] - d.box[0]
            h_ = d.box[3] - d.box[1]
            print(f"  cls={d.cls} conf={d.conf:.3f} "
                  f"box=({d.box[0]:.0f},{d.box[1]:.0f},{d.box[2]:.0f},{d.box[3]:.0f}) "
                  f"尺寸 {w_:.0f}x{h_:.0f}")
            # 尺寸校验：框不能是负的或退化
            if w_ <= 0 or h_ <= 0:
                print("    ✗ 框尺寸非法")
                ok = False

    print(f"\n结论: {'通过 —— 模型能正常检出目标' if ok else '未通过 —— 检出能力异常'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
