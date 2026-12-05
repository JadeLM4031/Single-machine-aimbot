"""目标检测：ONNX Runtime 推理，不依赖 torch / CUDA。

为什么不用 ultralytics：
    ultralytics 会 import torch，而 torch 一加载就把 nvcuda.dll / cudart64_*.dll
    拖进进程，这是客户端层最明显的特征之一。换成 onnxruntime-directml 后
    进程只加载 onnxruntime.dll + DirectML.dll，走 D3D12，不碰 CUDA。

实现要点：
    1. letterbox 预处理（等比缩放 + 灰边填充），与 ultralytics 导出时一致
    2. 解码 YOLO 输出 [1, 4+nc, N] → 候选框
    3. 纯 numpy NMS（按类别分组）
    4. 坐标还原到原图坐标系

接口与旧 torch 版完全一致：
    detector.detect(frame, conf, classes) -> List[Detection]
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import logging as log
from .modelspec import ModelSpec, build_spec
from .types import Detection

# 推理后端优先级：DirectML 优先（不碰 CUDA），其次 CPU
PREFERRED_PROVIDERS = [
    "DmlExecutionProvider",
    "CPUExecutionProvider",
]

PAD_VALUE = 114          # YOLO 标准灰边
NMS_IOU_THRESHOLD = 0.45


def _fallback_spec(kind: str) -> ModelSpec:
    """类别名不可读时的兜底：按双分类（0=头, 1=身）构造一个敌人模式。"""
    from .modelspec import MODE_DISPLAY, ModeSpec

    return ModelSpec(
        names={0: "head", 1: "body"},
        modes=[ModeSpec("enemy", MODE_DISPLAY["enemy"], 0, 1)],
    )


class Detector:
    def __init__(self, model_path: str, imgsz: int = 320) -> None:
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.session = None
        self.model_ver = "old"
        self.names: Dict[int, str] = {}
        # spec 必须在 __init__ 里就存在（值为 None），不能只在 load() 里赋值。
        # 否则「模型加载失败」时 UI 调 model_capabilities() → self.spec 会
        # 直接 AttributeError，启动就崩，用户连界面都看不到。
        # 加载失败应当是「无可用模式」，不是「程序打不开」。
        self.spec: Optional[ModelSpec] = None
        self.provider = ""
        self._input_name = ""
        self._input_shape: Tuple[int, ...] = ()
        self._output_layout = "v8"   # v8: [1, 4+nc, N]；v5: [1, N, 5+nc]
        # 推理失败计数：供上层做「静默降级熔断」。
        # detect() 承诺永不抛异常，代价是故障会被伪装成「本帧无目标」，
        # 没有这个计数器，推理坏死之后界面还会一直显示「运行中」。
        self.fail_count = 0
        self.empty_streak = 0

    # ------------------------------------------------------------------
    def load(self) -> "Detector":
        self._release()

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in PREFERRED_PROVIDERS if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]
            log.warn("detector: 未找到 DirectML，回退 CPU（速度会明显变慢）")

        opts = ort.SessionOptions()
        # 关闭不必要的优化日志，降低启动噪声
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(
                self.model_path, sess_options=opts, providers=providers
            )
        except Exception as e:
            log.warn(f"detector: {providers[0]} 初始化失败，回退 CPU ({e})")
            self.session = ort.InferenceSession(
                self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self.provider = self.session.get_providers()[0]
        self._input_name = self.session.get_inputs()[0].name
        self._input_shape = tuple(self.session.get_inputs()[0].shape)

        self.names = self._read_names()
        self.spec: Optional[ModelSpec] = build_spec(self.names) if self.names else None
        self.model_ver = self._detect_version(self.names)
        self._output_layout = self._detect_layout()

        # 解析不出任何模式（类别名不可读）→ 按双分类兜底
        if not self.spec or not self.spec.modes:
            self.spec = _fallback_spec("old")
            log.warn("detector: 类别名无法解析模式，按双分类兜底 (0=head, 1=body)")

        modes = ", ".join(f"{m.label}({'/'.join(m.parts) or '无'})" for m in self.spec.modes)
        log.info(
            f"detector loaded: {os.path.basename(self.model_path)} "
            f"provider={self.provider} ver={self.model_ver} "
            f"classes={len(self.names)} layout={self._output_layout}"
        )
        log.info(f"detector modes: {modes or '(无)'}")
        return self

    # ------------------------------------------------------------------
    def _read_names(self) -> Dict[int, str]:
        """从 ONNX 元数据读类别名。导出时 ultralytics 会把 names 写进 metadata。"""
        raw = None
        try:
            meta = self.session.get_modelmeta()
            raw = meta.custom_metadata_map.get("names")
        except Exception:
            pass

        if not raw:
            return {}

        try:
            import ast

            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {i: str(v) for i, v in enumerate(parsed)}
        except Exception:
            pass

        try:
            import json

            parsed = json.loads(raw.replace("'", '"'))
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {i: str(v) for i, v in enumerate(parsed)}
        except Exception:
            pass

        return {}

    @staticmethod
    def _detect_version(names: Dict[int, str]) -> str:
        if not names:
            return "old"
        try:
            if any("direntoubu" in str(v).lower() for v in names.values()):
                return "new"
        except Exception:
            pass
        return "old"

    def _detect_layout(self) -> str:
        """判断输出是 v8 ([1, 4+nc, N]) 还是 v5 ([1, N, 5+nc])。"""
        try:
            out = self.session.get_outputs()[0]
            shape = tuple(out.shape)
            if len(shape) != 3:
                return "v8"
            a, b = shape[1], shape[2]
            # 维度小的是通道数（4+nc），大的是锚点数（8400 之类）
            if isinstance(a, int) and isinstance(b, int):
                return "v8" if a < b else "v5"
        except Exception:
            pass
        return "v8"

    # ------------------------------------------------------------------
    @property
    def input_size(self) -> int:
        """模型实际接受的方图边长。

        优先取 ONNX 输入 shape 的第 3/4 维（NCHW）；
        动态或缺失时回退到构造时传入的 imgsz。
        这条链路修的是一个真实 bug：imgsz 固定 320 而捕获 640 时，
        预处理按 320 开画布、解码按 640 还原，坐标整体错位 2 倍。
        """
        shape = self._input_shape
        try:
            if len(shape) == 4:
                h, w = shape[2], shape[3]
                if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
                    return int(h)
        except Exception:
            pass
        return int(self.imgsz)

    def _release(self) -> None:
        if self.session is not None:
            try:
                del self.session
            except Exception:
                pass
            self.session = None

    # ------------------------------------------------------------------
    def detect(
        self,
        frame: Optional[np.ndarray],
        conf: float,
        classes: Sequence[int],
    ) -> List[Detection]:
        """返回原图坐标系下的 Detection 列表。永不抛异常。"""
        if self.session is None or frame is None or frame.size == 0:
            return []

        try:
            blob, ratio, pad = self._preprocess(frame)
            outputs = self.session.run(None, {self._input_name: blob})
            pred = np.asarray(outputs[0])
        except Exception as e:
            self.fail_count += 1
            # 只在第一次和每 100 次打日志，避免 60fps 刷屏
            if self.fail_count == 1 or self.fail_count % 100 == 0:
                log.warn(f"detector: 推理失败 (累计 {self.fail_count} 次) ({e})")
            return []

        try:
            boxes = self._decode(pred, float(conf))
        except Exception as e:
            self.fail_count += 1
            if self.fail_count == 1 or self.fail_count % 100 == 0:
                log.warn(f"detector: 解码失败 (累计 {self.fail_count} 次) ({e})")
            return []

        if len(boxes) == 0:
            return []

        # 成功推理一次就把失败计数清零：偶发失败不该累积成熔断
        self.fail_count = 0

        allowed = set(int(c) for c in classes) if classes else None
        if allowed is not None:
            # 元组结构是 (x1, y1, x2, y2, cls, score)，类别在索引 4
            boxes = [b for b in boxes if b[4] in allowed]
        if not boxes:
            return []

        kept = self._nms(boxes)

        # 坐标还原：letterbox 是把原图缩到 side 再居中补边，
        # 所以反变换要「先减 padding 再除以 ratio」。
        # ratio 是按原图算的（side / max(w,h)），所以 640 帧会得到 0.5，
        # 还原后正好回到 640 坐标系 —— 与 320 帧的结果等比一致。
        h, w = frame.shape[:2]
        out: List[Detection] = []
        for x1, y1, x2, y2, cls_id, score in kept:
            x1 = (x1 - pad[0]) / ratio
            x2 = (x2 - pad[0]) / ratio
            y1 = (y1 - pad[1]) / ratio
            y2 = (y2 - pad[1]) / ratio
            x1 = max(0.0, min(float(w), x1))
            x2 = max(0.0, min(float(w), x2))
            y1 = max(0.0, min(float(h), y1))
            y2 = max(0.0, min(float(h), y2))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            out.append(Detection(box=(x1, y1, x2, y2), conf=score, cls=int(cls_id)))
        return out

    # ------------------------------------------------------------------
    def _preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """letterbox：等比缩放到 imgsz，居中填充灰边。

        画布尺寸必须是 imgsz，而不是 capture_size：捕获区可以是 320 也可以是 640，
        模型输入永远是 imgsz。混用会让 ratio 算错，640 捕获时坐标整体错位 2 倍。

        性能要点（60fps 下每帧都跑，必须省）：
        1. 捕获区是正方形时，ratio 恒定、padding 恒为 0。
           这种情况跳过 canvas 填充，直接 resize + 转置，省掉一次
           320×320×3 的 np.full + 切片赋值（实测约 0.35ms/帧）。
        2. BGR→RGB 用 cv2.cvtColor（SIMD），不用 numpy 反向切片。
        3. 归一化用 astype(np.float32) 后乘 1/255，比除 255 快约 30%。
        4. 转置 + 加 batch 维后用 ascontiguousarray 一次性整理，
           避免中间产生多份临时数组。
        """
        side = self.input_size
        h, w = frame.shape[:2]
        ratio = min(side / w, side / h)
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))

        # ---- 快路径：输入已经是 side×side，无需 letterbox ----
        if new_w == side and new_h == side:
            src = frame if frame.shape[2] == 3 else cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
            blob = rgb.transpose(2, 0, 1).astype(np.float32)
            blob *= (1.0 / 255.0)
            blob = np.ascontiguousarray(blob[None, ...])
            return blob, ratio, (0.0, 0.0)

        # ---- 慢路径：需要缩放 / 补边 ----
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = side - new_w
        pad_h = side - new_h
        left = pad_w // 2
        top = pad_h // 2

        canvas = np.full((side, side, 3), PAD_VALUE, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1).astype(np.float32)
        blob *= (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None, ...])
        return blob, ratio, (float(left), float(top))

    def _decode(self, pred: np.ndarray, conf: float) -> List[Tuple[float, float, float, float, int, float]]:
        """把原始输出解码成 (x1, y1, x2, y2, cls, score) 候选框。"""
        if pred.ndim == 3:
            pred = pred[0]

        if self._output_layout == "v5":
            # [N, 5+nc]：cx, cy, w, h, obj, cls...
            pred = pred.T  # 转成 [5+nc, N] 统一处理

        if pred.shape[0] < 5:
            return []

        boxes_xywh = pred[:4].T          # [N, 4]
        cls_scores = pred[4:].T          # [N, nc]

        if cls_scores.shape[1] == 0:
            return []

        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = scores >= conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        cx, cy, bw, bh = (boxes_xywh[:, i] for i in range(4))
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        return [
            (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
             int(cls_ids[i]), float(scores[i]))
            for i in range(len(scores))
        ]

    @staticmethod
    def _nms(boxes: List[Tuple[float, float, float, float, int, float]]) -> List[Tuple[float, float, float, float, int, float]]:
        """按类别分组的 NMS，纯 numpy 实现。"""
        if not boxes:
            return []

        arr = np.asarray([b[:4] for b in boxes], dtype=np.float32)
        scores = np.asarray([b[5] for b in boxes], dtype=np.float32)
        classes = np.asarray([b[4] for b in boxes], dtype=np.int32)

        keep: List[int] = []
        for cls_id in np.unique(classes):
            idx = np.where(classes == cls_id)[0]
            order = idx[np.argsort(-scores[idx])]
            keep.extend(_nms_single(arr, scores, order, NMS_IOU_THRESHOLD))

        keep.sort(key=lambda i: -scores[i])
        return [boxes[i] for i in keep]


def _nms_single(boxes: np.ndarray, scores: np.ndarray, order: np.ndarray, iou_thr: float) -> List[int]:
    """单类别 NMS。order 已按分数降序。"""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)

        order = rest[iou <= iou_thr]
    return keep
