"""YOLO11-pose + ByteTrack 的单次全片推理。

一次解码同时完成三件事：多人检测、姿态关键点、追踪 ID，并按需把骨骼画到
视频上。结果按帧缓存，后续模板构建和评分都复用这份数据，避免重复推理。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import config
from ..errors import PassCancelled

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


def _get_model(device: str):
    """进程内复用模型；ultralytics 的 model 实例不是线程安全的，调用方需加锁。"""
    key = f"{config.MODEL_PATH}|{device}"
    if key not in _model_cache:
        from ultralytics import YOLO

        m = YOLO(str(config.MODEL_PATH))
        _model_cache[key] = m
    return _model_cache[key]


@dataclass
class PersonFrame:
    track_id: int
    kps: np.ndarray          # (17, 2) 像素坐标
    conf: np.ndarray         # (17,)
    box: np.ndarray          # (4,) xyxy


@dataclass
class FrameResult:
    frame: int
    t: float
    persons: list[PersonFrame] = field(default_factory=list)


@dataclass
class PassResult:
    video: dict
    frames: list[FrameResult]
    device: str
    ms_per_frame: float
    elapsed_s: float
    annotated_path: str | None = None

    @property
    def fps(self) -> float:
        return round(1000.0 / self.ms_per_frame, 2) if self.ms_per_frame else 0.0


def warmup() -> None:
    """启动时预热：加载模型并跑两帧空图，避免第一次任务卡在 CUDA 初始化上。"""
    try:
        dev = config.detect_device()
        model = _get_model(dev)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        with _model_lock:
            for _ in range(2):
                model.predict(dummy, imgsz=config.IMGSZ, verbose=False, device=dev)
    except Exception:
        pass


def run_pass(    video_path: str,
    out_video: str | None = None,
    progress=None,
    device: str | None = None,
    max_frames: int | None = None,
    should_stop=None,
) -> PassResult:
    """对整段视频跑一次检测+追踪，可选输出带骨骼和 ID 的视频。

    progress(done:int, total:int, stage:str) 用于上报进度。
    should_stop() -> bool 返回 True 时立刻中断并抛出 PassCancelled。
    """
    device = device or config.detect_device()
    if out_video:
        pass  # 先确认参数，模型加载放到进度回调之后
    if progress:
        progress(0, 1, "加载模型")
    if should_stop is not None and should_stop():
        raise PassCancelled("任务已取消")
    model = _get_model(device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频：{video_path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames

    writer = None
    if out_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_video, fourcc, fps_src, (w, h))
        if not writer.isOpened():
            writer = None

    frames: list[FrameResult] = []
    idx = 0
    t_start = time.perf_counter()
    infer_times: list[float] = []

    with _model_lock:
        if should_stop is not None and should_stop():
            raise PassCancelled("任务已取消")
        while True:
            if should_stop is not None and should_stop():
                break
            ok, img = cap.read()
            if not ok:
                break
            if max_frames and idx >= max_frames:
                break
            t0 = time.perf_counter()
            res = model.track(
                img,
                persist=True,
                tracker=config.TRACKER,
                conf=config.CONF,
                imgsz=config.IMGSZ,
                verbose=False,
                device=device,
            )[0]
            infer_times.append((time.perf_counter() - t0) * 1000)

            fr = FrameResult(frame=idx, t=idx / fps_src)
            if res.boxes is not None and len(res.boxes) > 0:
                ids = None
                if res.boxes.id is not None:
                    ids = [int(v) for v in res.boxes.id.tolist()]
                kps = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
                cfs = res.keypoints.conf.cpu().numpy() if res.keypoints is not None else None
                boxes = res.boxes.xyxy.cpu().numpy()
                for i in range(len(boxes)):
                    tid = ids[i] if ids and i < len(ids) else -(i + 1)
                    fr.persons.append(
                        PersonFrame(
                            track_id=tid,
                            kps=kps[i] if kps is not None else np.full((17, 2), np.nan),
                            conf=cfs[i] if cfs is not None else np.zeros(17),
                            box=boxes[i],
                        )
                    )
            frames.append(fr)
            if writer is not None:
                writer.write(res.plot())
            idx += 1
            if progress and (idx % 5 == 0 or idx == total):
                progress(idx, total or idx, "姿态推理")

    cap.release()
    if writer is not None:
        writer.release()

    if should_stop is not None and should_stop():
        raise PassCancelled("任务已取消")

    elapsed = time.perf_counter() - t_start
    return PassResult(
        video={
            "name": video_path.split("/")[-1].split("\\")[-1],
            "duration_s": round(len(frames) / fps_src, 2),
            "fps": round(fps_src, 2),
            "width": w,
            "height": h,
            "frames": len(frames),
        },
        frames=frames,
        device=device,
        ms_per_frame=round(float(np.median(infer_times)), 2) if infer_times else 0.0,
        elapsed_s=round(elapsed, 2),
        annotated_path=out_video if writer is not None else None,
    )
