"""主流水线：采集 → 检测 → 锁定 → 瞄准 → 发射。

线程模型：
    pipeline 线程：唯一跑检测的线程，不碰 UI
    emitter 线程：唯一发位移的线程（app/emitter.py，默认 1000Hz）
    kmbox-tx 线程：emitter 之后的最后一段（在 output.py，串行化网络发送）
    UI 线程：只读 snapshot()，30fps 刷新

输出链路为什么拆成两级：
    检测只有 60Hz，但游戏内鼠标是 1000Hz 采样的。
    如果每帧只发一次位移，准心轨迹就是 35~60Hz 的方波（实测 28.4ms 一次），
    既发涩又是典型机器特征。
    现在 pipeline 只负责「告诉 emitter 目标在哪」，由 emitter 以 1000Hz
    把位置铺成连续曲线 —— 频率高出一个量级，单步位移更小。
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from . import logging as log
from .aim import AimController
from .capture import ScreenCapturer
from .config import Config
from .detector import Detector
from .emitter import Emitter
from .output import KmBoxNet
from .runtime import RuntimeState
from .tracker import TargetTracker, class_filter

PREVIEW_INTERVAL = 0.016   # 预览帧限速 ~60fps（与常见显示器刷新率对齐）
FPS_WINDOW = 30            # 滑动窗口帧数
# stop() 等线程退出的上限。必须大于 capture.FRAME_WAIT，
# 保证卡在取帧上的线程至少有一次机会看到停止标志。
STOP_TIMEOUT = 2.0
# 连续多少帧「有画面但零检出」才认定推理链路坏了（而不是画面里真的没人）
FUSE_FRAMES = 90


class Pipeline:
    def __init__(
        self,
        state: RuntimeState,
        cfg: Config,
        capturer: ScreenCapturer,
        detector: Detector,
        tracker: TargetTracker,
        aim: AimController,
        output: KmBoxNet,
    ) -> None:
        self.state = state
        self.cfg = cfg
        self.cap = capturer
        self.det = detector
        self.tracker = tracker
        self.aim = aim
        self.out = output
        self.emitter = Emitter(target_hz=getattr(cfg, "output_hz", 1000))
        # 发射器是否接管输出。False 时退回「每帧发一次」的老行为，
        # 供独立构造（测试/基准）使用。
        self.emitter_running = False
        self._thread: Optional[threading.Thread] = None
        self._last_preview = 0.0
        self._prev_ts: Optional[float] = None
        # 停止超时后保留的「僵尸线程」引用。不能丢：丢了 alive 就会谎报 False，
        # 上层（reload_model）会在旧线程还跑着 session.run() 时换掉 detector，
        # 正是 README 里写的「DirectML 会话析构导致永久阻塞」。
        self._stuck: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    def set_output(self, output) -> None:
        """换输出通道（kmbox ↔ simulated），运行中也能安全切换。"""
        self.out = output
        if self.emitter is not None:
            running = self.alive
            self.emitter.stop()
            self.emitter_running = False
            if running:
                self.emitter.start(output)
                self.emitter_running = True

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self._stuck is not None and self._stuck.is_alive():
            # 上一轮线程还没退干净，开了就是两个线程抢同一个 cam
            raise RuntimeError("上一轮流水线线程尚未退出，请稍后重试或重启程序")
        self._stuck = None
        # 每帧重算发射器参数：UI 上改频率要立即生效
        self.emitter.reconfigure(target_hz=getattr(self.cfg, "output_hz", 1000))
        self.state.start()
        self.emitter.start(self.out)
        self.emitter_running = True
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止流水线，并确保线程真的退出。

        旧实现 join(1.0) 超时就直接返回，线程还活着 → 重启后新旧两个线程
        抢同一个 capturer/detector，越切越卡，最终卡死在取帧上。
        现在：先置停止标志，再等足够长的时间；仍不退出就明确报错，
        并且保留线程引用，让 alive 继续返回 True。
        """
        self.state.stop()
        self.emitter.stop()
        self.emitter_running = False
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=STOP_TIMEOUT)
            if thread.is_alive():
                # 不再静默继续：泄漏的线程会和下一轮抢资源
                self._stuck = thread
                log.error("pipeline: 线程未能在 %.1fs 内退出" % STOP_TIMEOUT)
                self.state.report_error("流水线停止超时，请重启程序")
                return
        log.info("pipeline stopped")

    @property
    def alive(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        return self._stuck is not None and self._stuck.is_alive()

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        frames = []           # 真实帧间隔的倒数（有帧时）
        last_ts = 0.0         # 上一帧的采集时间戳（DXGI 时间域）
        last_loop_perf = 0.0  # 上一次完整处理的 perf_counter
        last_new_perf = 0.0   # 上一次拿到全新 DXGI 帧的 perf_counter
        moved_on_ts = False   # 在当前 DXGI 时间戳的画面上是否已发出过位移
        last_dets = None
        last_det_cfg = None
        last_direct_move = (0, 0)
        last_error = ""
        misses = 0            # 连续「有帧但检不出东西」的帧数
        self._prev_ts = None
        log.info("pipeline started")

        try:
            while self.state.running:
                t0 = time.perf_counter()

                got = self.cap.read_frame()
                if not self.state.running:
                    break
                if got is None:
                    time.sleep(0.002)
                    continue
                frame, cam_ts = got

                ctl = self.state.controls()
                triggered = bool(ctl.get("master_enabled", True)) and self.out.is_down(
                    ctl.get("trigger_key", "right_mouse")
                )

                # 识别 dxcam video_mode 复用的重复旧帧（DXGI frame_ticks 未变）：
                # 若上一轮已经针对这张画面下发过鼠标位移，而游戏新帧尚未呈现在屏幕上，
                # 绝不能对同一张旧画面再算一次误差并二次发包（否则必然双倍增益过冲！）。
                is_dup = (last_ts > 0.0 and cam_ts > 0.0 and cam_ts <= last_ts)
                if is_dup and moved_on_ts and triggered and (t0 - last_new_perf) < 0.045:
                    time.sleep(0.001)
                    continue

                if not is_dup:
                    raw_dt = (cam_ts - last_ts) if last_ts > 0.0 and cam_ts > last_ts else (
                        (t0 - last_loop_perf) if last_loop_perf > 0.0 else 1.0 / 60.0
                    )
                    last_ts = cam_ts
                    last_new_perf = t0
                    moved_on_ts = False
                else:
                    raw_dt = (t0 - last_loop_perf) if last_loop_perf > 0.0 else 1.0 / 60.0

                last_loop_perf = t0
                if raw_dt >= 0.12:
                    self.tracker.reset_motion()

                frame_dt = self._clamp_dt(raw_dt)
                # 瞄准控制器的 dt 上限收紧到 1/30s，避免停顿后首帧把单步增益放大到近 100%
                aim_dt = min(frame_dt, 1.0 / 30.0)
                now = time.time()
                self._prev_ts = now

                conf_val = float(ctl.get("conf", 0.5))
                classes = class_filter(self.det.spec, ctl.get("target_mode", "enemy"))
                det_cfg = (tuple(classes), round(conf_val, 4))

                if is_dup and last_dets is not None and det_cfg == last_det_cfg:
                    dets = last_dets
                else:
                    dets = self.det.detect(frame, conf_val, classes)
                    last_dets = dets
                    last_det_cfg = det_cfg

                if not dets:
                    misses += 1
                    if misses == FUSE_FRAMES and self.det.fail_count > 0:
                        last_error = (f"连续 {misses} 帧未检出，推理失败 "
                                      f"{self.det.fail_count} 次，请检查模型与后端")
                        log.error(last_error)
                        self.state.report_error(last_error)
                else:
                    if misses >= FUSE_FRAMES and last_error:
                        last_error = ""
                    misses = 0

                emit_mode = self.emitter_running
                if emit_mode:
                    sent_delta = self.emitter.consume_moved()
                else:
                    sent_delta = last_direct_move
                    last_direct_move = (0, 0)

                targets, locked = self.tracker.update(dets, now, triggered, cam_delta=sent_delta)

                if locked is not None and not self.tracker.is_coast_frame:
                    aim_part = ctl.get("aim_part", "head")
                    pt = self.tracker.aim_point(locked, aim_part, now, aim_dt)
                    aim_pt = pt
                    aim_part_now = aim_part
                    cx = frame.shape[1] * 0.5
                    cy = frame.shape[0] * 0.5

                    engage = self.tracker.engagement_gain(now)
                    err_x = pt[0] - cx
                    err_y = pt[1] - cy

                    # Smith 在途位移预估补偿：扣除过去 ~20ms 已发出但尚未渲染上屏的追枪位移，
                    # 防止在画面延迟窗口内重复叠发多帧大位移造成过冲与来回震荡。
                    if emit_mode:
                        inf_x, inf_y = self.emitter.inflight_displacement(window_s=0.020)
                        mot = self.tracker.motion_of(locked.tid)
                        if mot is not None and mot.moving():
                            inf_x -= mot.vx * 0.020
                            inf_y -= mot.vy * 0.020
                        err_x = self._compensate_inflight(err_x, inf_x)
                        err_y = self._compensate_inflight(err_y, inf_y)

                    part_w = locked.part_size(aim_part)
                    mx, my = self.aim.compute(
                        err_x,
                        err_y,
                        part_w,
                        ctl.get("smooth", 0.55),
                        ctl.get("speed", 1.0) * engage,
                        aim_dt,
                    )
                    moved_on_ts = (mx != 0 or my != 0)
                    if emit_mode:
                        self.emitter.set_target(mx, my, aim_dt)
                    else:
                        self.out.move(mx, my)
                        last_direct_move = (mx, my)
                else:
                    self.aim.reset()
                    moved_on_ts = False
                    aim_pt = None
                    aim_part_now = ""
                    if emit_mode:
                        self.emitter.freeze()

                # ---- 统计 ----
                elapsed = time.perf_counter() - t0
                frames.append(1.0 / frame_dt)
                if len(frames) > FPS_WINDOW:
                    frames.pop(0)
                fps = sum(frames) / len(frames) if frames else 0.0

                # ---- 预览 ----
                preview_frame = None
                if ctl.get("preview", True) and (now - self._last_preview) >= PREVIEW_INTERVAL:
                    self._last_preview = now
                    preview_frame = frame.copy()

                self.state.publish(
                    targets=tuple(targets),
                    locked_tid=locked.tid if locked else None,
                    locked=locked,
                    fps=fps,
                    detect_ms=elapsed * 1000.0,
                    aim_engaged=locked is not None,
                    aim_point=aim_pt,
                    aim_part=aim_part_now,
                    out_hz=self.emitter.rate,
                    frame=preview_frame,
                    frame_ts=now if preview_frame is not None else 0.0,
                    offset=self.cap.offset,
                    last_error=last_error,
                )
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            log.error(f"pipeline 异常退出: {last_error}")
            self.state.report_error(last_error)
        finally:
            self.aim.reset()
            self.emitter.freeze()
            log.info("pipeline stopped")

    @staticmethod
    def _compensate_inflight(err: float, inflight: float) -> float:
        """扣除同向在途位移（带 1.25 安全裕度覆盖高灵敏度，且绝不反向越零）。"""
        if err == 0.0 or inflight == 0.0:
            return err
        if err * inflight > 0.0:
            rem = err - inflight * 1.25
            return rem if rem * err > 0.0 else 0.0
        return err

    @staticmethod
    def _clamp_dt(dt: float) -> float:
        """把任意帧间隔夹到 [1/240, 1/20]。"""
        return max(1.0 / 240.0, min(1.0 / 20.0, dt))

    def _update_frame_dt(self, now: float) -> float:
        """返回「本帧的真实间隔」，并把基准时间推进到 now。

        历史坑（已修）：这里曾是普通方法却用 self 调用，
        导致 prev 被写成 now、dt 恒为 0，再被夹成 1/240。
        aim 的帧率归一化因此永久失效。现在必须显式 @staticmethod + 独立基准。
        """
        prev = self._prev_ts
        self._prev_ts = now
        if prev is None:
            return 1.0 / 60.0
        return self._clamp_dt(now - prev)
