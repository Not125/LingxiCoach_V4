"""LingxiCoach V4.0 —— 本地上传视频 → 多人姿态分析 → 四维评分。

启动：python -m app.main   （或 uvicorn app.main:app --host 127.0.0.1 --port 8000）
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config, jobs

app = FastAPI(title="灵犀 · 体育课堂姿态分析 V4.0", version=config.VERSION)


# ---------------------------------------------------------------- health
@app.get("/api/health")
def health() -> dict:
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        gpu = None
    return {"ok": True, "version": config.VERSION,
            "device": config.detect_device(), "gpu": gpu,
            "model": config.MODEL_PATH.name,
            "model_ready": config.MODEL_PATH.exists()}


# ---------------------------------------------------------------- upload
def _save_upload(file: UploadFile, prefix: str) -> Path:
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise HTTPException(400, f"不支持的视频格式：{ext}，请上传 mp4/mov/avi/mkv/m4v")
    dest = config.UPLOAD_DIR / f"{prefix}_{uuid.uuid4().hex[:8]}{ext}"
    size = 0
    with dest.open("wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"文件超过 {config.MAX_UPLOAD_MB} MB 限制")
            f.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "上传的文件为空")
    return dest


@app.post("/api/templates")
def create_template(file: UploadFile, name: str = Form(default=""),
                    n_phases: int = Form(default=config.DEFAULT_PHASES)) -> dict:
    if not config.MODEL_PATH.exists():
        raise HTTPException(500, f"模型权重缺失：{config.MODEL_PATH}")
    path = _save_upload(file, "tpl")
    label = name.strip() or Path(file.filename or "教师示范").stem
    job_id = jobs.new_job("template", str(path), label, n_phases=int(n_phases))
    return {"job_id": job_id}


@app.post("/api/analyze")
def analyze(file: UploadFile, template_id: str = Form(default="")) -> dict:
    if not config.MODEL_PATH.exists():
        raise HTTPException(500, f"模型权重缺失：{config.MODEL_PATH}")
    tid = template_id.strip() or None
    if tid and not (config.TEMPLATE_DIR / f"{tid}.json").exists():
        raise HTTPException(404, "指定的模板不存在")
    path = _save_upload(file, "stu")
    job_id = jobs.new_job("analyze", str(path), Path(file.filename or "student").stem, tid)
    return {"job_id": job_id}


# ---------------------------------------------------------------- jobs
@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if job is None:
        # 进程重启后仍能查到已落盘的结果
        if (config.JOB_DIR / f"{job_id}.json").exists():
            return {"id": job_id, "kind": "analyze", "status": "done", "progress": 100,
                    "stage": "完成", "message": "结果已存在", "error": None}
        raise HTTPException(404, "任务不存在")
    return {k: job[k] for k in ("id", "kind", "status", "progress", "stage", "message", "error")}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    res = jobs.cancel_job(job_id)
    if res is None:
        raise HTTPException(404, "任务不存在")
    return res


@app.get("/api/results/{job_id}")
def result(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if job is not None and job["status"] == "cancelled":
        raise HTTPException(404, "任务已取消，未生成结果")
    if job is not None and job["status"] != "done":
        raise HTTPException(409, "结果尚未就绪")
    data = jobs.load_result(job_id)
    if data is None:
        raise HTTPException(404, "结果不存在")
    return data


@app.get("/api/results/{job_id}/export.csv")
def export_csv(job_id: str):
    data = jobs.load_result(job_id)
    if data is None:
        raise HTTPException(404, "结果不存在")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["track_id", "valid", "total", "posture", "completeness", "rhythm",
                "stability", "feedback"])
    for p in data.get("persons", []):
        s = p.get("scores") or {}
        w.writerow([p["track_id"], p["valid"], s.get("total", ""), s.get("posture", ""),
                    s.get("completeness", ""), s.get("rhythm", ""), s.get("stability", ""),
                    " | ".join(p.get("feedback", []))])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue().encode("utf-8-sig")]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{job_id}.csv"'},
    )


# ---------------------------------------------------------------- templates
@app.get("/api/templates")
def list_templates() -> list[dict]:
    out = []
    for p in sorted(config.TEMPLATE_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({
            "id": t.get("id", p.stem),
            "name": t.get("name", p.stem),
            "created_at": t.get("created_at"),
            "duration_s": t.get("video", {}).get("duration_s"),
            "frames": t.get("video", {}).get("frames"),
            "bpm": t.get("bpm"),
            "n_phases": t.get("n_phases"),
            "thumb": f"/media/{t.get('id', p.stem)}/thumb.jpg",
            "quality": t.get("quality", {}),
        })
    return out


@app.delete("/api/templates/{template_id}")
def delete_template(template_id: str) -> dict:
    p = config.TEMPLATE_DIR / f"{template_id}.json"
    if not p.exists():
        raise HTTPException(404, "模板不存在")
    p.unlink()
    return {"ok": True}


# ---------------------------------------------------------------- static
config.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(config.MEDIA_DIR)), name="media")
app.mount("/", StaticFiles(directory=str(config.WEB_DIR), html=True), name="web")


def _warmup_in_background() -> None:
    """后台预热模型，缩短首个任务的等待时间；失败不影响服务启动。"""
    import threading

    def _run() -> None:
        try:
            from .pipeline.pose import warmup

            warmup()
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True, name="lingxi-warmup").start()


_warmup_in_background()


def main() -> None:
    import uvicorn

    if not config.WEB_DIR.joinpath("index.html").exists():
        print(f"[warn] 前端未找到：{config.WEB_DIR / 'index.html'}")
    print(f"LingxiCoach V4.0 启动：http://127.0.0.1:8000  (device={config.device_label()})")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
