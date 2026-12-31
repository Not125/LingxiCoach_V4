"""把一次推理结果变成模板或评分：轨迹整理、模板构建、逐人评价。

坐标约定：图像坐标系，y 向下；归一化后原点为髋中点，尺度为躯干长度。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .. import config
from . import features as F
from . import scoring as S
from .pose import PassResult

ANGLE_KEYS = ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
              "left_hip", "right_hip", "torso_lean"]


def group_tracks(pass_result: PassResult) -> dict[int, dict]:
    """按 track_id 汇总每人的关键点序列。"""
    out: dict[int, dict] = defaultdict(lambda: {"frames": [], "kps": [], "conf": [], "boxes": []})
    for fr in pass_result.frames:
        for p in fr.persons:
            g = out[p.track_id]
            g["frames"].append(fr.frame)
            g["kps"].append(p.kps)
            g["conf"].append(p.conf)
            g["boxes"].append(p.box)
    for g in out.values():
        g["kps"] = np.asarray(g["kps"], dtype=np.float32)
        g["conf"] = np.asarray(g["conf"], dtype=np.float32)
        g["boxes"] = np.asarray(g["boxes"], dtype=np.float32)
    return dict(out)


def track_to_timeline(track: dict, total_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """把某人稀疏出现的帧铺到全长时间轴上，缺失帧填 NaN。"""
    T = max(total_frames, int(max(track["frames"])) + 1)
    kps = np.full((T, 17, 2), np.nan, dtype=np.float32)
    conf = np.zeros((T, 17), dtype=np.float32)
    for i, f in enumerate(track["frames"]):
        kps[f] = track["kps"][i]
        conf[f] = track["conf"][i]
    return kps, conf


def _main_track(tracks: dict[int, dict]) -> int | None:
    """教师示范通常只有一位主体：取「可见帧数 × 平均置信度」最高者。"""
    best, best_score = None, -1.0
    for tid, g in tracks.items():
        if tid < 0 or len(g["frames"]) < 5:
            continue
        score = len(g["frames"]) * float(np.nanmean(g["conf"]))
        if score > best_score:
            best, best_score = tid, score
    return best


def build_template(pass_result: PassResult, name: str, n_phases: int = config.DEFAULT_PHASES) -> dict:
    tracks = group_tracks(pass_result)
    tid = _main_track(tracks)
    if tid is None:
        raise ValueError("视频中未检测到稳定的人体，无法生成模板")

    total = pass_result.video["frames"]
    fps = pass_result.video["fps"] or 25.0
    kps, conf = track_to_timeline(tracks[tid], total)
    norm, mask = F.normalize_keypoints(kps, conf, config.KP_MIN_CONF)
    angles = F.joint_angles(norm)
    energy = F.motion_energy(norm)
    bpm = F.estimate_bpm(energy, fps)
    bounds = F.segment_phases(energy, n_phases)
    seq, smask = F.resample_sequence(norm, mask, config.SAMPLE_LEN)
    ang_r = {k: _resample_1d(v, config.SAMPLE_LEN) for k, v in angles.items()}

    quality = {
        "mean_kp_conf": round(float(np.nanmean(mask * conf)), 4),
        "jitter_rms": round(_jitter(norm), 4),
    }
    return {
        "name": name,
        "created_at": None,  # 由调用方填
        "video": pass_result.video,
        "device": pass_result.device,
        "bpm": round(float(bpm), 1),
        "n_phases": int(n_phases),
        "phase_bounds": [round(float(b), 4) for b in bounds],
        "sequence": np.round(seq, 5).tolist(),
        "angles": {k: np.round(v, 2).tolist() for k, v in ang_r.items()},
        "quality": quality,
        "main_track_id": tid,
    }


def _resample_1d(x: np.ndarray, n: int) -> np.ndarray:
    """一维序列重采样到 n 点，NaN 安全；全 NaN 时返回全 NaN。"""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return np.full(n, np.nan, dtype=np.float32)
    idx = np.linspace(0, x.size - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, x.size - 1)
    w = (idx - lo).astype(np.float32)
    out = x[lo] * (1 - w) + x[hi] * w
    return out


def _jitter(norm: np.ndarray) -> float:
    """相邻帧关键点位移的均方根，衡量动作抖动（单位：躯干长度）。"""
    d = np.diff(norm, axis=0)
    if d.size == 0:
        return 0.0
    step = np.sqrt(np.nansum(d**2, axis=2))
    step = step[np.isfinite(step)]
    return float(np.sqrt(np.mean(step**2))) if step.size else 0.0


def evaluate(pass_result: PassResult, template: dict | None) -> dict:
    """对每个人给出四维评分（有模板）或质量指标（无模板）。"""
    tracks = group_tracks(pass_result)
    total = pass_result.video["frames"]
    fps = pass_result.video["fps"] or 25.0
    n_phases = int(template["n_phases"]) if template else config.DEFAULT_PHASES
    t_bpm = float(template["bpm"]) if template else 0.0

    persons = []
    for tid in sorted(tracks):
        if tid < 0:
            continue
        g = tracks[tid]
        if len(g["frames"]) < int(fps * 0.5):     # 少于 0.5 秒的轨迹直接丢弃
            continue
        kps, conf = track_to_timeline(g, total)
        norm, mask = F.normalize_keypoints(kps, conf, config.KP_MIN_CONF)
        angles = F.joint_angles(norm)
        energy = F.motion_energy(norm)

        visible_ratio = float(len(np.unique(g["frames"])) / max(1, total))
        kp_conf_mean = float(np.nanmean(conf[mask])) if mask.any() else 0.0
        jitter = _jitter(norm)

        if template:
            seq, _ = F.resample_sequence(norm, mask, config.SAMPLE_LEN)
            tpl_seq = np.asarray(template["sequence"], dtype=np.float32)
            dtw_dist, path = F.dtw_distance(seq, tpl_seq, band_ratio=0.2)
            phase_cov = _phase_coverage(angles, template, n_phases)
            p_bpm = F.estimate_bpm(energy, fps)
            tempo_err = _tempo_error(p_bpm, t_bpm, path, len(seq))
            res = S.score_person(
                timeline_angles={k: _resample_1d(angles[k], config.SAMPLE_LEN) for k in ANGLE_KEYS},
                template_angles={k: np.asarray(template["angles"][k], dtype=np.float32) for k in ANGLE_KEYS},
                kp_conf_mean=kp_conf_mean,
                visible_ratio=visible_ratio,
                dtw_dist=float(dtw_dist),
                phase_coverage=float(phase_cov),
                tempo_error_pct=float(tempo_err),
                jitter_rms=float(jitter),
            )
            scored = True
        else:
            res = S.score_self_only(
                kp_conf_mean=kp_conf_mean,
                visible_ratio=visible_ratio,
                jitter_rms=float(jitter),
                motion_ratio=_motion_ratio(energy),
            )
            scored = False
            res.setdefault("features", {})
            res["features"].update({"dtw_distance": None, "phase_coverage": None,
                                     "tempo_error_pct": None})

        res["features"].update({
            "mean_kp_conf": round(kp_conf_mean, 3),
            "jitter_rms": round(float(jitter), 4),
        })

        persons.append({
            "track_id": int(tid),
            "first_t": round(float(min(g["frames"]) / fps), 2),
            "last_t": round(float(max(g["frames"]) / fps), 2),
            "visible_ratio": round(visible_ratio, 3),
            "valid": bool(res["valid"]),
            "invalid_reason": res.get("invalid_reason"),
            "scores": res["scores"],
            "features": {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in res["features"].items()},
            "feedback": res["feedback"],
            "timeline": _timeline(angles, template, n_phases, fps, total),
        })

    out = {
        "device": pass_result.device,
        "scored": bool(template),
        "performance": {
            "fps": pass_result.fps,
            "ms_per_frame": pass_result.ms_per_frame,
            "frames_processed": total,
            "elapsed_s": pass_result.elapsed_s,
        },
        "persons": persons,
    }
    if template:
        out["class_summary"] = S.summarize_class(persons)
    return out


def _phase_coverage(angles: dict, template: dict, n_phases: int) -> float:
    """模板每个阶段里，该学生是否有足够多的可用角度样本。"""
    bounds = template["phase_bounds"]
    valid = np.isfinite(angles["left_elbow"]) | np.isfinite(angles["right_elbow"])
    T = valid.size
    if T == 0 or len(bounds) < 2:
        return 0.0
    hit = 0
    for i in range(min(n_phases, len(bounds) - 1)):
        a, b = int(bounds[i] * T), max(int(bounds[i + 1] * T), int(bounds[i] * T) + 1)
        seg = valid[a:b]
        if seg.size and seg.mean() >= 0.3:
            hit += 1
    return hit / max(1, min(n_phases, len(bounds) - 1))


def _tempo_error(p_bpm: float, t_bpm: float, path: list, n: int) -> float:
    """带符号的节奏误差（%）：正值=学生偏慢，负值=偏快。

    以 DTW 对齐路径的斜率为主：路径在横轴（学生时间）走得比纵轴（模板时间）快，
    说明学生动作更快。BPM 自相关在真实课堂素材上噪声很大，只作为兜底。
    """
    if path and n > 0:
        xs = np.array([p[0] for p in path], dtype=np.float32)
        ys = np.array([p[1] for p in path], dtype=np.float32)
        span = xs[-1] - xs[0]
        if span > 1e-6:
            slope = (ys[-1] - ys[0]) / span
            # slope>1：学生用更少的时间走完模板 → 偏快
            return (1.0 - slope) * 100.0
    if p_bpm > 0 and t_bpm > 0:
        return (t_bpm - p_bpm) / t_bpm * 100.0
    return 0.0


def _motion_ratio(energy: np.ndarray) -> float:
    e = energy[np.isfinite(energy)]
    if e.size == 0:
        return 0.0
    return float(np.mean(e > np.nanpercentile(e, 40))) if np.any(np.isfinite(e)) else 0.0


def _timeline(angles: dict, template: dict | None, n_phases: int, fps: float,
              total: int) -> list[dict]:
    """给前端画图用的抽稀时间线（≤ MAX_TIMELINE_POINTS 点）。"""
    T = angles["left_elbow"].size
    step = max(1, math.ceil(T / config.MAX_TIMELINE_POINTS))
    tpl = None
    if template:
        tpl = {k: np.asarray(template["angles"][k], dtype=np.float32) for k in ANGLE_KEYS}
    bounds = template["phase_bounds"] if template else [i / n_phases for i in range(n_phases + 1)]

    pts = []
    for i in range(0, T, step):
        frac = i / max(1, T - 1)
        phase = 0
        for p in range(len(bounds) - 1):
            if bounds[p] <= frac < bounds[p + 1]:
                phase = p
                break
        dev = 0.0
        if tpl is not None:
            j = min(config.SAMPLE_LEN - 1, int(round(frac * (config.SAMPLE_LEN - 1))))
            diffs = []
            for k in ANGLE_KEYS:
                a, b = angles[k][i], tpl[k][j]
                if np.isfinite(a) and np.isfinite(b):
                    diffs.append(abs(float(a) - float(b)))
            dev = float(np.mean(diffs)) if diffs else 0.0
        pts.append({
            "t": round(i / fps, 2),
            "phase": int(phase),
            "deviation": round(dev, 2),
            "angles": {k: (round(float(angles[k][i]), 1) if np.isfinite(angles[k][i]) else None)
                        for k in ANGLE_KEYS},
        })
    return pts
