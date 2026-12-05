"""抽取视频帧并保存，用于人工检查内容。"""

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = os.path.normpath(os.path.join(ROOT, "..", "aimbot",
                                      "cdc1f9819e8b3f337da7f8c19e9fb049.mp4"))
OUT = os.path.join(ROOT, "tools", "_frames")


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print("无法打开视频")
        return 1

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {w}x{h} @ {fps:.1f}fps  共 {total} 帧  时长 {total/max(1,fps):.1f}s")

    # 全帧 + 中心 320 裁剪，各存几张
    for i, frac in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
        ok, frame = cap.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(OUT, f"full_{i}.jpg"), frame)

        cx, cy = w // 2, h // 2
        half = 160
        x1, y1 = max(0, cx - half), max(0, cy - half)
        crop = frame[y1:y1 + 320, x1:x1 + 320]
        if crop.shape[0] == 320 and crop.shape[1] == 320:
            cv2.imwrite(os.path.join(OUT, f"crop_{i}.jpg"), crop)
    cap.release()
    print(f"已保存到 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
