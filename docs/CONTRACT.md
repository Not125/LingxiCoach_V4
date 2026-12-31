# V4.0 接口与数据契约（前后端唯一事实来源）

目标：本地可运行的「上传视频 → 多人姿态分析 → 四维评分与反馈」系统。
只有教师示范视频可用，因此第一版流程为：

1. 上传**教师示范视频** → 生成模板（归一化姿态序列 + 动作分段 + 节拍）。
2. 上传**学生视频** + 选择模板 → 多人追踪 → 每人 DTW 对齐模板 → 四维评分 + 反馈 → 班级汇总。
3. 没有模板时只能「自评模式」：只输出质量指标（关键点置信度、抖动、完成度），
   必须显式标记 `scored=false`，不得伪造绝对分数。

技术栈：Python 3.14 + FastAPI + ultralytics(YOLO11-pose) + ByteTrack + numpy/scipy。
无 GPU 时自动回落 CPU（结果 JSON 里必须写明 `device`）。

## 1. HTTP API

所有响应 `application/json`，错误统一 `{"detail": "..."}`。

### GET `/api/health`
```json
{"ok": true, "version": "4.0.0", "device": "cuda:0", "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU"}
```

### POST `/api/templates`  → 创建模板任务
`multipart/form-data`: `file`（视频）, `name`（可选）
```json
{"job_id": "t_ab12cd34"}
```

### POST `/api/analyze` → 创建分析任务
`multipart/form-data`: `file`, `template_id`（可选，缺省=自评模式）
```json
{"job_id": "a_9f8e7d6c"}
```

### GET `/api/jobs/{job_id}`
```json
{"id":"a_9f8e7d6c","kind":"analyze","status":"running","progress":42,
 "stage":"姿态推理","message":"已处理 210/500 帧","error":null}
```
`status` ∈ `queued|running|done|error`；`progress` 0–100 整数。

### GET `/api/results/{job_id}`
`status != done` 时返回 `409`。结果结构见第 2 节。

### GET `/api/templates` → 模板列表
```json
[{"id":"t_ab12cd34","name":"教师示范-广播体操","created_at":"2026-12-07T13:10:00",
  "duration_s":32.8,"frames":984,"bpm":96,"n_phases":8,"thumb":"/media/t_ab12cd34/thumb.jpg"}]
```

### DELETE `/api/templates/{id}` → `{"ok": true}`

### 静态媒体
`/media/{job_id}/annotated.mp4`、`/media/{job_id}/thumb.jpg` 由后端直接返回文件。

### GET `/api/results/{job_id}/export.csv`
返回 CSV（`text/csv`），列为：`track_id,valid,total,posture,completeness,rhythm,stability,feedback`

## 2. 分析结果 JSON（GET /api/results/{job_id}）

```json
{
  "job_id": "a_9f8e7d6c",
  "kind": "analyze",
  "created_at": "2026-12-07T13:12:00",
  "video": {"name":"student.mp4","duration_s":32.8,"fps":30.0,"width":1920,"height":1080,"frames":984},
  "template": {"id":"t_ab12cd34","name":"教师示范-广播体操"},
  "device": "cuda:0",
  "scored": true,
  "performance": {"fps": 8.4, "ms_per_frame": 119.0, "frames_processed": 984, "elapsed_s": 117.2},
  "persons": [
    {
      "track_id": 3,
      "first_t": 0.4, "last_t": 32.6, "visible_ratio": 0.97,
      "valid": true, "invalid_reason": null,
      "scores": {"posture": 86.4, "completeness": 93.0, "rhythm": 88.5,
                 "stability": 82.1, "total": 87.8},
      "features": {
        "mean_kp_conf": 0.81, "dtw_distance": 0.284, "phase_coverage": 0.94,
        "tempo_error_pct": 4.2, "jitter_rms": 0.021,
        "max_deviation_joint": "left_elbow", "max_deviation_deg": 23.5
      },
      "feedback": ["左手抬肘不足约 23°", "第 3 拍整体偏慢 0.15 s"],
      "timeline": [
        {"t": 0.0, "phase": 0, "deviation": 0.12,
         "angles": {"left_elbow": 92.1, "right_elbow": 88.4, "left_shoulder": 45.0,
                     "right_shoulder": 44.2, "left_hip": 170.0, "right_hip": 168.5,
                     "torso_lean": 3.2}}
      ]
    }
  ],
  "class_summary": {
    "n_persons": 4, "n_valid": 3, "mean_total": 85.2, "pass_rate": 0.75,
    "coverage": 0.94,
    "common_issues": [{"issue": "左手抬肘不足", "count": 3}]
  },
  "artifacts": {"annotated_video": "/media/a_9f8e7d6c/annotated.mp4",
                "thumb": "/media/a_9f8e7d6c/thumb.jpg"},
  "warnings": ["检测到 4 人，其中 1 人关键点缺失过多，未评分"]
}
```

规则：
- `scored=false` 时 `scores` 全为 `null`，`feedback` 只允许质量类提示。
- 分数统一 0–100，保留 1 位小数；`total = 0.4*posture + 0.25*completeness + 0.2*rhythm + 0.15*stability`。
- `valid=false` 时 `scores=null`，且 `invalid_reason` 必填。
- `timeline` 每点不超过 300 个（等间隔抽稀），`angles` 至少含上面 7 个键。

## 3. 模板 JSON（backend 内部持久化 `data/templates/{id}.json`）

```json
{
  "id": "t_ab12cd34", "name": "教师示范-广播体操",
  "created_at": "...", "video": {"name":"...","duration_s":32.8,"fps":30,"frames":984},
  "device": "cuda:0",
  "bpm": 96, "n_phases": 8,
  "phase_bounds": [0, 0.12, 0.24, 0.37, 0.5, 0.62, 0.75, 0.88, 1.0],
  "sequence": [[[x,y], ...17...]],            // 长度 = 固定采样数（120），归一化坐标
  "angles": {"left_elbow": [ ...120... ], ...},  // 与 sequence 等长
  "quality": {"mean_kp_conf": 0.88, "jitter_rms": 0.014}
}
```

归一化定义（前后端与算法必须一致）：
- 原点 = 左右髋中点；尺度 = 左右肩中点与髋中点的距离（躯干长度）。
- 坐标以「躯干长度」为单位，y 向下（图像坐标系）。

## 4. 目录

```
LingxiCoach_V4/
  app/main.py          FastAPI 路由（我负责）
  app/jobs.py          后台任务队列 + 进度（我负责）
  app/pipeline/pose.py     YOLO 追踪 → 关键点（我负责）
  app/pipeline/template.py 模板构建（我负责）
  app/pipeline/render.py   骨骼视频渲染（我负责）
  app/pipeline/features.py 归一化/角度/DTW（子任务 B）
  app/pipeline/scoring.py  四维评分 + 反馈（子任务 B）
  tests/               单元测试（子任务 B）
  web/index.html, app.js, style.css   前端（子任务 A）
```
