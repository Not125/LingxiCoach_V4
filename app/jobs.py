"""进程内后台任务队列：上传 → 推理 → 评分 → 落盘，前端轮询进度。

限制单 worker：GPU 只有一个，且 ultralytics 的 tracker 有状态，并发跑会串味。
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from . import config
from .errors import PassCancelled

_QUEUE: list[str] = []
_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
_WORKER: threading.Thread | None = None
_CANCEL: set[str] = set()


def _should_stop(job_id: str) -> bool:
    with _LOCK:
        return job_id in _CANCEL


def cancel_job(job_id: str) -> dict | None:
    """请求取消。返回 None 表示任务不存在。"""
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        if job["status"] in ("done", "error", "cancelled"):
            return {"ok": True, "cancelled": False, "reason": "already finished"}
        _CANCEL.add(job_id)
        if job["status"] == "queued":
            if job_id in _QUEUE:
                _QUEUE.remove(job_id)
            job.update(status="cancelled", progress=100, stage="已取消",
                       message="排队中已取消，未开始处理")
        else:
            job.update(stage="正在取消", message="已请求取消，正在停止解码")
        return {"ok": True, "cancelled": True}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_job(kind: str, video_path: str, name: str, template_id: str | None = None,
            n_phases: int = config.DEFAULT_PHASES) -> str:
    prefix = "t" if kind == "template" else "a"
    job_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0,
            "stage": "排队中",
            "message": "等待推理线程",
            "error": None,
            "created_at": _now(),
            "video_path": video_path,
            "name": name,
            "template_id": template_id,
            "n_phases": int(n_phases),
        }
        _QUEUE.append(job_id)
    _ensure_worker()
    return job_id


def get_job(job_id: str) -> dict | None:
    with _LOCK:
        j = _JOBS.get(job_id)
        return dict(j) if j else None


def _update(job_id: str, **kw) -> None:
    with _LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(kw)


def _ensure_worker() -> None:
    global _WORKER
    with _LOCK:
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_loop, daemon=True, name="lingxi-worker")
            _WORKER.start()


def _loop() -> None:
    while True:
        with _LOCK:
            job_id = _QUEUE.pop(0) if _QUEUE else None
        if job_id is None:
            return
        job = get_job(job_id)
        if job is None:
            continue
        try:
            _run(job)
        except PassCancelled:
            _update(job_id, status="cancelled", stage="已取消", progress=100,
                    message="任务已取消，未生成结果")
        except Exception as exc:  # 任何异常都要落到任务状态里，前端才能显示
            traceback.print_exc()
            _update(job_id, status="error", error=str(exc), stage="失败",
                    message="推理或评分失败", progress=100)
        finally:
            with _LOCK:
                _CANCEL.discard(job_id)


def _run(job: dict) -> None:
    from .pipeline import analyze as A
    from .pipeline.pose import run_pass

    job_id = job["id"]
    media_dir = config.MEDIA_DIR / job_id
    media_dir.mkdir(parents=True, exist_ok=True)
    annotated = media_dir / "annotated.mp4"

    def should_stop() -> bool:
        return _should_stop(job_id)

    def checkpoint() -> None:
        if should_stop():
            raise PassCancelled("任务已取消")

    _update(job_id, status="running", stage="读取视频", message="开始解码", progress=2)

    def on_progress(done: int, total: int, stage: str) -> None:
        pct = 5 + int(72 * done / max(1, total))
        _update(job_id, progress=min(77, pct), stage=stage, message=f"已处理 {done}/{total} 帧")

    pr = run_pass(str(job["video_path"]), out_video=str(annotated),
                  progress=on_progress, should_stop=should_stop)

    checkpoint()
    _update(job_id, progress=82, stage="后处理", message="提取缩略图")
    thumb = media_dir / "thumb.jpg"
    _grab_thumb(annotated, thumb)

    result = {
        "job_id": job_id,
        "kind": job["kind"],
        "created_at": job["created_at"],
        "video": pr.video,
        "device": pr.device,
        "artifacts": {"annotated_video": f"/media/{job_id}/annotated.mp4",
                       "thumb": f"/media/{job_id}/thumb.jpg"},
    }
    warnings: list[str] = []

    if job["kind"] == "template":
        _update(job_id, progress=88, stage="构建模板", message="提取动作序列与节拍")
        checkpoint()
        tpl = A.build_template(pr, job["name"] or job["video_path"],
                               n_phases=int(job.get("n_phases", config.DEFAULT_PHASES)))
        tpl["id"] = job_id
        tpl["created_at"] = job["created_at"]
        tpl["thumb"] = f"/media/{job_id}/thumb.jpg"
        (config.TEMPLATE_DIR / f"{job_id}.json").write_text(
            json.dumps(tpl, ensure_ascii=False), encoding="utf-8")
        n_valid = len([p for p in pr.frames if p.persons])
        if n_valid < pr.video["frames"] * 0.5:
            warnings.append("超过一半的帧没有检测到人，模板质量可能不可靠")
        result.update({"template": {"id": job_id, "name": tpl["name"]},
                        "bpm": tpl["bpm"], "n_phases": tpl["n_phases"],
                        "quality": tpl["quality"], "warnings": warnings})
    else:
        _update(job_id, progress=88, stage="评分", message="对齐模板并计算四维分数")
        tpl = None
        if job.get("template_id"):
            tpl_path = config.TEMPLATE_DIR / f"{job['template_id']}.json"
            if not tpl_path.exists():
                raise ValueError("模板不存在或已被删除")
            tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
        ev = A.evaluate(pr, tpl)
        checkpoint()
        result.update({
            "template": {"id": tpl["id"], "name": tpl["name"]} if tpl else None,
            "scored": ev["scored"],
            "performance": ev["performance"],
            "persons": ev["persons"],
            "class_summary": ev.get("class_summary", _empty_summary(ev["persons"])),
        })
        if tpl is None:
            warnings.append("未选择教师模板，本次仅输出质量指标，未给出分数")
        invalid = [p for p in ev["persons"] if not p["valid"]]
        if invalid:
            warnings.append(f"{len(invalid)} 人关键点缺失或置信度过低，未参与评分")
        result["warnings"] = warnings

    checkpoint()
    _update(job_id, progress=96, stage="保存", message="写入结果")
    (config.JOB_DIR / f"{job_id}.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8")
    _update(job_id, status="done", progress=100, stage="完成", message="分析完成")


def _empty_summary(persons: list[dict]) -> dict:
    return {"n_persons": len(persons), "n_valid": 0, "mean_total": None,
            "pass_rate": None, "coverage": None, "common_issues": []}


def _grab_thumb(video: Path, out: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * 0.3))
    ok, img = cap.read()
    cap.release()
    if ok:
        h, w = img.shape[:2]
        scale = 640 / max(1, w)
        if scale < 1:
            img = cv2.resize(img, (640, int(h * scale)))
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def load_result(job_id: str) -> dict | None:
    p = config.JOB_DIR / f"{job_id}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
