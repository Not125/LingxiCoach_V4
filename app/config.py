"""全局配置与路径。"""

from __future__ import annotations

import os
from pathlib import Path

VERSION = "4.0.0"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEMPLATE_DIR = DATA_DIR / "templates"
JOB_DIR = DATA_DIR / "jobs"
UPLOAD_DIR = DATA_DIR / "uploads"
MEDIA_DIR = DATA_DIR / "media"
WEB_DIR = ROOT / "web"
MODEL_DIR = ROOT / "models"

for _d in (DATA_DIR, TEMPLATE_DIR, JOB_DIR, UPLOAD_DIR, MEDIA_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(os.environ.get("LINGXI_MODEL", MODEL_DIR / "yolo11n-pose.pt"))
TRACKER = "bytetrack.yaml"

# 推理参数：640 是 YOLO 默认，也是本机测出的速度/精度折中点
IMGSZ = int(os.environ.get("LINGXI_IMGSZ", "640"))
CONF = float(os.environ.get("LINGXI_CONF", "0.25"))
KP_MIN_CONF = 0.35
SAMPLE_LEN = 120          # 模板与序列重采样长度
DEFAULT_PHASES = 8        # 广播体操一节通常 8 拍
MAX_TIMELINE_POINTS = 300

# 上传限制
MAX_UPLOAD_MB = 500
ALLOWED_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def detect_device() -> str:
    """返回 'cuda:0' 或 'cpu'（无 torch 时按 cpu 处理）。"""
    env = os.environ.get("LINGXI_DEVICE")
    if env:
        return env
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def device_label() -> str:
    dev = detect_device()
    if dev == "cpu":
        return "cpu"
    try:
        import torch

        return f"{dev} · {torch.cuda.get_device_name(0)}"
    except Exception:
        return dev
