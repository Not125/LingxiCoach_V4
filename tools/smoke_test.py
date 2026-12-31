"""端到端冒烟测试：对着真实运行的服务走一遍「建模板 → 分析 → 导出」。

用法（服务需已在 8000 端口运行）：
    python tools/smoke_test.py --base http://127.0.0.1:8000 --video <path>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def wait_job(base: str, job_id: str, timeout: float = 900) -> dict:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout:
        r = requests.get(f"{base}/api/jobs/{job_id}", timeout=30)
        r.raise_for_status()
        j = r.json()
        line = f"{j['status']} {j['progress']}% {j['stage']}"
        if line != last:
            print(f"    [{job_id}] {line} {j.get('message') or ''}")
            last = line
        if j["status"] in ("done", "error"):
            return j
        time.sleep(1.0)
    raise TimeoutError(f"任务 {job_id} 超时")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--video", required=True)
    p.add_argument("--student-video", default=None)
    args = p.parse_args()
    base = args.base.rstrip("/")
    video = Path(args.video)
    student = Path(args.student_video) if args.student_video else video

    print("1) /api/health")
    h = requests.get(f"{base}/api/health", timeout=30).json()
    check(h.get("ok") is True, f"health.ok，device={h.get('device')} gpu={h.get('gpu')}")
    check(h.get("model_ready") is True, "模型权重存在")

    print("2) 上传教师示范 → 建模板")
    with video.open("rb") as f:
        r = requests.post(f"{base}/api/templates", timeout=120,
                          files={"file": (video.name, f, "video/mp4")},
                          data={"name": "冒烟测试模板", "n_phases": 8})
    check(r.status_code == 200, f"POST /api/templates -> {r.status_code}")
    tpl_job = r.json()["job_id"]
    j = wait_job(base, tpl_job)
    check(j["status"] == "done", f"模板任务完成（{j.get('error')}）")

    tpls = requests.get(f"{base}/api/templates", timeout=30).json()
    check(any(t["id"] == tpl_job for t in tpls), f"模板列表包含新模板（共 {len(tpls)} 个）")
    tpl = next(t for t in tpls if t["id"] == tpl_job)
    check(isinstance(tpl.get("n_phases"), int) and tpl["n_phases"] > 0,
          f"模板阶段数={tpl.get('n_phases')}，bpm={tpl.get('bpm')}")

    print("3) 上传学生视频 → 对比评分")
    with student.open("rb") as f:
        r = requests.post(f"{base}/api/analyze", timeout=120,
                          files={"file": (student.name, f, "video/mp4")},
                          data={"template_id": tpl_job})
    check(r.status_code == 200, f"POST /api/analyze -> {r.status_code}")
    an_job = r.json()["job_id"]

    r = requests.get(f"{base}/api/results/{an_job}", timeout=30)
    check(r.status_code == 409, "结果未就绪时返回 409")

    j = wait_job(base, an_job)
    check(j["status"] == "done", f"分析任务完成（{j.get('error')}）")

    res = requests.get(f"{base}/api/results/{an_job}", timeout=60).json()
    for key in ("job_id", "kind", "created_at", "video", "template", "device", "scored",
                "performance", "persons", "class_summary", "artifacts", "warnings"):
        check(key in res, f"结果含字段 {key}")

    persons = res["persons"]
    check(len(persons) > 0, f"检测到 {len(persons)} 个人物轨迹")
    check(res["scored"] is True, "选择模板时 scored=true")

    for pr in persons:
        tid = pr["track_id"]
        if not pr["valid"]:
            check(pr["scores"] is None and pr["invalid_reason"],
                  f"id={tid} 无效时 scores=None 且有原因（{pr['invalid_reason']}）")
            continue
        s = pr["scores"]
        check(all(0 <= s[k] <= 100 for k in ("posture", "completeness", "rhythm", "stability", "total")),
              f"id={tid} 分数都在 0–100")
        calc = 0.4 * s["posture"] + 0.25 * s["completeness"] + 0.2 * s["rhythm"] + 0.15 * s["stability"]
        check(abs(calc - s["total"]) <= 0.15,
              f"id={tid} 总分符合加权公式（{calc:.2f} vs {s['total']}）")
        check(len(pr["timeline"]) <= 300, f"id={tid} timeline 点数 {len(pr['timeline'])} ≤ 300")
        check(len(pr["feedback"]) <= 5, f"id={tid} feedback {len(pr['feedback'])} 条 ≤ 5")
        if pr["timeline"]:
            pt = pr["timeline"][0]
            check(set(pt["angles"]) >= {"left_elbow", "right_elbow", "left_shoulder",
                                        "right_shoulder", "left_hip", "right_hip", "torso_lean"},
                  f"id={tid} timeline 角度字段齐全")

    cs = res["class_summary"]
    check(cs["n_persons"] == len(persons), f"班级汇总人数 {cs['n_persons']} 与明细一致")
    check(isinstance(cs["common_issues"], list), "班级汇总含 common_issues")

    av = res["artifacts"]["annotated_video"]
    r = requests.get(base + av, timeout=60, stream=True)
    check(r.status_code == 200 and int(r.headers.get("content-length", 0)) > 10000,
          f"标注视频可下载 {av}（{r.headers.get('content-length')} bytes）")

    r = requests.get(f"{base}/api/results/{an_job}/export.csv", timeout=30)
    check(r.status_code == 200 and "track_id" in r.text.splitlines()[0], "CSV 导出可用")

    print("4) 自评模式（不选模板）")
    with student.open("rb") as f:
        r = requests.post(f"{base}/api/analyze", timeout=120,
                          files={"file": (student.name, f, "video/mp4")}, data={})
    self_job = r.json()["job_id"]
    j = wait_job(base, self_job)
    check(j["status"] == "done", "自评任务完成")
    res2 = requests.get(f"{base}/api/results/{self_job}", timeout=60).json()
    check(res2["scored"] is False, "自评模式 scored=false")
    check(all((p["scores"] or {}).get("total") is None for p in res2["persons"]),
          "自评模式不给分数（scores 全为 null）")
    check(any("模板" in w for w in res2["warnings"]), "自评模式给出明确警告")

    print("5) 取消进行中的任务")
    with student.open("rb") as f:
        r = requests.post(f"{base}/api/analyze", timeout=120,
                          files={"file": (student.name, f, "video/mp4")}, data={})
    cjob = r.json()["job_id"]
    time.sleep(1.5)
    c = requests.post(f"{base}/api/jobs/{cjob}/cancel", timeout=30)
    check(c.status_code == 200 and c.json().get("ok") is True,
          f"POST /api/jobs/{{id}}/cancel -> {c.status_code}")
    status = None
    for _ in range(150):
        j = requests.get(f"{base}/api/jobs/{cjob}", timeout=30).json()
        status = j["status"]
        if status in ("cancelled", "done", "error"):
            break
        time.sleep(0.2)
    if status == "cancelled":
        check(True, "任务状态变为 cancelled")
        check(requests.get(f"{base}/api/results/{cjob}", timeout=30).status_code == 404,
              "已取消任务不产出结果（404）")
        check(requests.post(f"{base}/api/jobs/{cjob}/cancel", timeout=30).json().get("cancelled") is False,
              "重复取消返回 cancelled=false")
    else:
        print(f"  SKIP 视频太短，任务在取消前已结束（status={status}）")
    check(requests.post(f"{base}/api/jobs/a_notexist/cancel", timeout=30).status_code == 404,
          "取消不存在的任务返回 404")

    print("6) 删除模板")
    r = requests.delete(f"{base}/api/templates/{tpl_job}", timeout=30)
    check(r.status_code == 200, "DELETE /api/templates/{id} -> 200")
    tpls = requests.get(f"{base}/api/templates", timeout=30).json()
    check(all(t["id"] != tpl_job for t in tpls), "模板已从列表移除")

    print()
    if FAILS:
        print(f"[FAIL] {len(FAILS)} 项失败：")
        for f in FAILS:
            print("   -", f)
        return 1
    print("[OK] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
