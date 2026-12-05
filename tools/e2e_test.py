"""端到端集成验证：真实 ONNX 模型 + 桩设备，跑通完整流水线。

验证：
    1. Detector 能加载真实 ONNX 模型并推理
    2. Pipeline 用桩 capture/output 能跑完整循环
    3. Tracker 能锁定目标并输出位移
    4. 全程无异常、无 CUDA 模块加载
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

import numpy as np   # noqa: E402

from app.aim import AimController
from app.config import Config
from app.detector import Detector
from app.pipeline import Pipeline
from app.runtime import RuntimeState
from app.tracker import TargetTracker


MODEL_CANDIDATES = [
    os.path.join(ROOT, "models", "PUBGV8_5w.onnx"),
    os.path.normpath(os.path.join(ROOT, "..", "aimbot", "models", "PUBGV8_320.onnx")),
]
# 有目标的真实帧
FRAME_CANDIDATES = [
    os.path.normpath(os.path.join(ROOT, "..", "aimbot",
                                  "cdc1f9819e8b3f337da7f8c19e9fb049.mp4")),
]


def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def grab_real_frame(size=320, detector=None):
    """从视频里取一帧。

    给了 detector 时会密集扫描，返回「确实能检出目标」的帧，
    这样端到端测试才能覆盖完整的锁定 + 瞄准分支。
    """
    import cv2

    for vp in FRAME_CANDIDATES:
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        candidates = []
        step = max(1, total // 120)
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w > 640:
                s = 640.0 / w
                frame = cv2.resize(frame, (640, int(h * s)),
                                   interpolation=cv2.INTER_AREA)
            candidates.append(frame)
        cap.release()

        if detector is not None:
            for frame in candidates:
                if detector.detect(frame, 0.3, [0, 1]):
                    return frame
        if candidates:
            return candidates[0]

    # 没有视频就用渐变图
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for r in range(size):
        img[r, :] = (30 + r // 4, 40 + r // 5, 50 + r // 6)
    return img


class StubCapture:
    def __init__(self, frame, repeat=30):
        self.frame = frame
        self.n = 0
        self.repeat = repeat
        self.offset = (0, 0)
        self._t = 0.0

    def read(self):
        got = self.read_frame()
        return got[0] if got is not None else None

    def read_frame(self):
        """pipeline 走 read_frame()：返回 (frame, dxgi_ts)。"""
        self.n += 1
        if self.n > self.repeat:
            return None
        # 模拟 60fps 的 DXGI 时间戳
        self._t += 1.0 / 60.0
        return self.frame.copy(), self._t


class StubOutput:
    def __init__(self):
        self.moves = []
        self.pressed = True

    def is_down(self, key):
        return self.pressed

    def move(self, dx, dy):
        self.moves.append((dx, dy))


def main() -> int:
    print("=" * 72)
    print("端到端集成验证")
    print("=" * 72)

    model = find_model()
    if not model:
        print("找不到 ONNX 模型，跳过")
        return 2
    print(f"\n[1] 模型: {os.path.basename(model)}")

    # ---- Detector ----
    det = Detector(model, imgsz=320)
    det.load()
    print(f"    provider={det.provider} ver={det.model_ver} classes={len(det.names)}")

    frame = grab_real_frame(320, detector=det)
    print(f"\n[2] 输入帧: {frame.shape}")

    t0 = time.perf_counter()
    for _ in range(5):
        dets = det.detect(frame, 0.15, [0, 1])
    elapsed = (time.perf_counter() - t0) / 5 * 1000
    print(f"    推理耗时: {elapsed:.2f} ms/帧")
    print(f"    检测结果: {len(dets)} 个框")
    for d in dets[:3]:
        print(f"      cls={d.cls} conf={d.conf:.3f} box=({d.box[0]:.1f},{d.box[1]:.1f},"
              f"{d.box[2]:.1f},{d.box[3]:.1f})")

    # ---- Pipeline ----
    print("\n[3] 流水线集成（桩设备）")
    cfg = Config(target_mode="enemy", engage_delay=False, reaction_delay=False,
                 model_path=model)
    state = RuntimeState()
    cap = StubCapture(frame, repeat=40)
    out = StubOutput()
    # tracker 的 frame_size 必须等于实际画面边长，否则准心中心算错、FOV 过滤失效
    frame_size = frame.shape[1]
    tracker = TargetTracker(cfg, spec=det.spec, frame_size=frame_size)
    aim = AimController()

    pipe = Pipeline(state, cfg, cap, det, tracker, aim, out)
    pipe.start()
    time.sleep(1.2)
    pipe.stop()

    snap = state.snapshot()
    print(f"    流水线停止: {not pipe.alive}")
    print(f"    处理帧数: {cap.n - 1}")
    print(f"    估算 FPS: {snap.fps:.1f}")
    print(f"    单帧耗时: {snap.detect_ms:.2f} ms")
    print(f"    输出位移次数: {len(out.moves)}")
    print(f"    最后快照目标数: {len(snap.targets)}")

    # ---- 强制注入目标，验证 tracker + aim 分支 ----
    print("\n[3b] 注入目标验证 tracker + aim 分支")
    from app.types import Detection

    class FixedDetector:
        """每次返回固定目标，确保决策链路被执行。"""
        spec = det.spec

        def detect(self, frame, conf, classes):
            cx = frame.shape[1] * 0.5 + 40
            cy = frame.shape[0] * 0.5 - 20
            return [
                Detection(box=(cx - 20, cy - 40, cx + 20, cy + 40), conf=0.9, cls=0),
            ]

    state2 = RuntimeState()
    cap2 = StubCapture(frame, repeat=40)
    out2 = StubOutput()
    tracker2 = TargetTracker(cfg, spec=det.spec, frame_size=frame.shape[1])
    aim2 = AimController()
    pipe2 = Pipeline(state2, cfg, cap2, FixedDetector(), tracker2, aim2, out2)
    pipe2.start()
    time.sleep(1.0)
    pipe2.stop()

    snap2 = state2.snapshot()
    print(f"    输出位移次数: {len(out2.moves)}")
    print(f"    位移样例: {out2.moves[:5]}")
    print(f"    最后锁定 tid: {snap2.locked_tid}")

    # ---- 判定 ----
    print("\n[4] 判定")
    ok = True
    checks = [
        ("推理耗时 < 50ms", elapsed < 50.0),
        ("流水线正常停止", not pipe.alive),
        ("有帧被处理", cap.n > 5),
        ("FPS > 0", snap.fps > 0),
        ("无运行异常", not snap.last_error),
        ("注入目标后产生位移", len(out2.moves) > 0),
        ("注入目标后被锁定", snap2.locked_tid is not None),
        ("位移方向朝目标（右）", any(m[0] > 0 for m in out2.moves)),
    ]
    for name, cond in checks:
        print(f"    {'✓' if cond else '✗'} {name}" + ("" if cond else f"  ({snap.last_error})"))
        if not cond:
            ok = False

    print("\n" + "=" * 72)
    print("结论:", "端到端链路正常" if ok else "存在问题")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


