"""四维评分与中文反馈。

分数约定
--------
- 所有分数范围 0–100，保留 1 位小数。
- ``total = 0.4*posture + 0.25*completeness + 0.2*rhythm + 0.15*stability``。
- 姿态角度单位为度（°），抖动单位 = 躯干长度。
- ``valid=False`` 时 ``scores=None`` 且 ``invalid_reason`` 必填。
- 无模板的自评模式不输出绝对分数（``scored=False``、分数全为 None）。
"""

from __future__ import annotations

import math

import numpy as np

# 与 features.joint_angles 保持一致的 7 个角度键
JOINT_KEYS = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "torso_lean",
]

JOINT_CN = {
    "left_elbow": "左手肘",
    "right_elbow": "右手肘",
    "left_shoulder": "左肩",
    "right_shoulder": "右肩",
    "left_hip": "左髋",
    "right_hip": "右髋",
    "torso_lean": "躯干",
}

# 评分阈值（集中定义，便于契约调整）
CONF_GATE = 0.50
VISIBLE_GATE = 0.50
COVERAGE_GATE = 0.60
POSTURE_MAX_DEV_DEG = 45.0
TEMPO_MAX_ERR_PCT = 30.0
JITTER_MAX = 0.08
PASS_TOTAL = 60.0


def _num(x, default: float = 0.0) -> float:
    """把任意输入安全转成有限 float。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _r1(x: float) -> float:
    return round(float(x) + 0.0, 1)


def _as_1d(x) -> np.ndarray:
    if x is None:
        return np.empty(0, dtype=np.float64)
    return np.asarray(x, dtype=np.float64).ravel()


def _resample_to(arr, n: int) -> np.ndarray:
    """把单关节角度序列沿归一化时间线性插值到 n 帧（NaN 安全）。"""
    a = _as_1d(arr)
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    if a.size == 0:
        return np.full(n, np.nan, dtype=np.float64)
    if a.size == n:
        return a
    if a.size == 1:
        return np.full(n, a[0], dtype=np.float64)

    target = np.linspace(0.0, float(a.size - 1), n)
    valid = np.isfinite(a)
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return np.full(n, np.nan, dtype=np.float64)
    out = np.interp(target, idx.astype(np.float64), a[idx])
    return out


def _deviation_stats(
    timeline_angles: dict, template_angles: dict
) -> tuple[float, str, float]:
    """逐帧对齐后计算关节角偏差。

    返回 ``(各关节平均绝对偏差的均值, 最大偏差关节, 最大偏差角度)``。
    对每个关节先做时间维平均，再对可用关节做等权平均。
    无任何可用角度时返回 ``(nan, "unknown", 0.0)``。
    """
    timeline_angles = timeline_angles or {}
    template_angles = template_angles or {}

    per_joint: list[tuple[str, float]] = []
    for key in JOINT_KEYS:
        if key not in timeline_angles or key not in template_angles:
            continue
        t = _as_1d(timeline_angles.get(key))
        if t.size == 0:
            continue
        tmpl = _resample_to(template_angles.get(key), t.size)
        both = np.isfinite(t) & np.isfinite(tmpl)
        if not np.any(both):
            continue
        dev = float(np.mean(np.abs(t[both] - tmpl[both])))
        if math.isfinite(dev):
            per_joint.append((key, dev))

    if not per_joint:
        return float("nan"), "unknown", 0.0

    mean_dev = float(np.mean([d for _, d in per_joint]))
    max_key, max_deg = max(per_joint, key=lambda kv: kv[1])
    return mean_dev, max_key, float(max_deg)


def _posture_score(mean_dev_deg: float) -> float:
    """平均角度偏差 -> 姿态分：0°→100，≥45°→0，线性。"""
    if not math.isfinite(mean_dev_deg):
        return 0.0
    ratio = min(max(mean_dev_deg, 0.0), POSTURE_MAX_DEV_DEG) / POSTURE_MAX_DEV_DEG
    return 100.0 * (1.0 - ratio)


def _rhythm_score(tempo_error_pct: float) -> float:
    """节奏误差百分比 -> 节奏分：0%→100，≥30%→0，线性（取绝对值）。"""
    err = abs(tempo_error_pct)
    if not math.isfinite(err):
        err = TEMPO_MAX_ERR_PCT
    ratio = min(err, TEMPO_MAX_ERR_PCT) / TEMPO_MAX_ERR_PCT
    return 100.0 * (1.0 - ratio)


def _stability_score(jitter_rms: float) -> float:
    """抖动 RMS -> 稳定分：0→100，≥0.08→0，线性。"""
    j = max(jitter_rms, 0.0)
    if not math.isfinite(j):
        j = JITTER_MAX
    ratio = min(j, JITTER_MAX) / JITTER_MAX
    return 100.0 * (1.0 - ratio)


def _angle_feedback(max_joint: str, max_deg: float) -> str:
    if max_joint == "unknown":
        return "未检测到可比对的关节角度，角度偏差按 0.0° 计"
    name = JOINT_CN.get(max_joint, "关节")
    if max_deg >= 5.0:
        return f"{name}角度平均偏差 {max_deg:.1f}°，与模板动作幅度不一致"
    return f"{name}角度控制良好，最大平均偏差 {max_deg:.1f}°"


def score_person(
    timeline_angles: dict[str, np.ndarray],
    template_angles: dict[str, np.ndarray],
    kp_conf_mean: float,
    visible_ratio: float,
    dtw_dist: float,
    phase_coverage: float,
    tempo_error_pct: float,
    jitter_rms: float,
) -> dict:
    """对单个学生做四维评分。

    参数
    ----
    timeline_angles: 学生各关节角序列（单位：度）。
    template_angles: 教师模板各关节角序列（单位：度）。
    kp_conf_mean: 关键点平均置信度 0–1。
    visible_ratio: 关键点可见比例 0–1。
    dtw_dist: 与模板的 DTW 归一化距离（仅记录到 features）。
    phase_coverage: 动作阶段覆盖率 0–1。
    tempo_error_pct: 节奏误差百分比，正=偏慢，负=偏快。
    jitter_rms: 抖动 RMS，单位 = 躯干长度。

    返回
    ----
    dict，包含 valid / invalid_reason / scores / feedback / features /
    max_deviation_joint / max_deviation_deg。
    """
    kp_conf_mean = _num(kp_conf_mean)
    visible_ratio = _num(visible_ratio)
    dtw_dist = _num(dtw_dist)
    phase_coverage = min(max(_num(phase_coverage), 0.0), 1.0)
    tempo_error_pct = _num(tempo_error_pct)
    jitter_rms = max(_num(jitter_rms), 0.0)

    mean_dev, max_joint, max_deg = _deviation_stats(
        timeline_angles, template_angles
    )

    features = {
        "mean_kp_conf": round(kp_conf_mean, 3),
        "dtw_distance": round(dtw_dist, 3),
        "phase_coverage": round(phase_coverage, 3),
        "tempo_error_pct": round(tempo_error_pct, 2),
        "jitter_rms": round(jitter_rms, 4),
        "max_deviation_joint": max_joint,
        "max_deviation_deg": round(max_deg, 1),
    }

    # ---- 硬门控：任一质量指标过低则拒绝评分 ----
    reasons: list[str] = []
    if kp_conf_mean < CONF_GATE:
        reasons.append(
            f"关键点平均置信度 {kp_conf_mean:.2f} 低于 {CONF_GATE:.2f}，无法评分"
        )
    if visible_ratio < VISIBLE_GATE:
        reasons.append(
            f"关键点可见率 {visible_ratio:.2f} 低于 {VISIBLE_GATE:.2f}，无法评分"
        )
    if phase_coverage < COVERAGE_GATE:
        reasons.append(
            f"动作阶段覆盖率 {phase_coverage:.2f} 低于 {COVERAGE_GATE:.2f}，无法评分"
        )

    if reasons:
        return {
            "valid": False,
            "invalid_reason": "；".join(reasons),
            "scores": None,
            "feedback": reasons[:5],
            "features": features,
            "max_deviation_joint": max_joint,
            "max_deviation_deg": round(max_deg, 1),
        }

    # ---- 四维分数 ----
    posture = _r1(_posture_score(mean_dev))
    completeness = _r1(phase_coverage * 100.0)
    rhythm = _r1(_rhythm_score(tempo_error_pct))
    stability = _r1(_stability_score(jitter_rms))
    total = _r1(
        0.4 * posture
        + 0.25 * completeness
        + 0.2 * rhythm
        + 0.15 * stability
    )

    scores = {
        "posture": posture,
        "completeness": completeness,
        "rhythm": rhythm,
        "stability": stability,
        "total": total,
    }

    # ---- 中文反馈（最多 5 条，均带具体数字） ----
    feedback: list[str] = []
    feedback.append(_angle_feedback(max_joint, max_deg))

    if phase_coverage < 0.95:
        feedback.append(
            f"动作阶段覆盖率 {phase_coverage * 100.0:.1f}%，存在动作阶段缺失"
        )
    else:
        feedback.append(f"动作阶段完整，覆盖率 {phase_coverage * 100.0:.1f}%")

    if abs(tempo_error_pct) >= 3.0:
        direction = "偏慢" if tempo_error_pct > 0 else "偏快"
        feedback.append(f"节奏整体{direction} {abs(tempo_error_pct):.0f}%")
    else:
        feedback.append(f"节奏与模板一致，误差 {abs(tempo_error_pct):.1f}%")

    if jitter_rms >= 0.03:
        feedback.append(
            f"身体晃动偏大，抖动 RMS {jitter_rms:.3f}（阈值 {JITTER_MAX:.2f}）"
        )
    else:
        feedback.append(f"动作稳定，抖动 RMS {jitter_rms:.3f}")

    if total >= 90.0:
        feedback.append(f"综合得分 {total:.1f}，动作标准，表现优秀！")
    elif total >= 75.0:
        feedback.append(f"综合得分 {total:.1f}，整体完成良好，继续加油")
    else:
        feedback.append(f"综合得分 {total:.1f}，建议重点改进上述问题")

    return {
        "valid": True,
        "invalid_reason": None,
        "scores": scores,
        "feedback": feedback[:5],
        "features": features,
        "max_deviation_joint": max_joint,
        "max_deviation_deg": round(max_deg, 1),
    }


def score_self_only(
    kp_conf_mean: float,
    visible_ratio: float,
    jitter_rms: float,
    motion_ratio: float,
) -> dict:
    """无模板自评：只输出质量指标，绝不伪造绝对分数。

    返回 ``scored=False``、``scores`` 各维为 None；feedback 仅质量类提示。
    """
    kp_conf_mean = _num(kp_conf_mean)
    visible_ratio = _num(visible_ratio)
    jitter_rms = max(_num(jitter_rms), 0.0)
    motion_ratio = _num(motion_ratio)

    features = {
        "mean_kp_conf": round(kp_conf_mean, 3),
        "visible_ratio": round(min(max(visible_ratio, 0.0), 1.0), 3),
        "jitter_rms": round(jitter_rms, 4),
        "motion_ratio": round(motion_ratio, 3),
    }

    reasons: list[str] = []
    if kp_conf_mean < CONF_GATE:
        reasons.append(
            f"关键点平均置信度 {kp_conf_mean:.2f} 低于 {CONF_GATE:.2f}，质量不足"
        )
    if visible_ratio < VISIBLE_GATE:
        reasons.append(
            f"关键点可见率 {visible_ratio:.2f} 低于 {VISIBLE_GATE:.2f}，质量不足"
        )

    feedback: list[str] = []
    if kp_conf_mean < CONF_GATE:
        feedback.append(
            f"关键点平均置信度 {kp_conf_mean:.2f} 偏低（建议 ≥{CONF_GATE:.2f}），"
            "自评结果仅供参考"
        )
    elif kp_conf_mean < 0.75:
        feedback.append(
            f"关键点平均置信度 {kp_conf_mean:.2f} 一般（建议 ≥0.75），"
            "建议改善光线或机位"
        )
    else:
        feedback.append(f"关键点平均置信度 {kp_conf_mean:.2f}，质量良好")

    if visible_ratio < VISIBLE_GATE:
        feedback.append(
            f"关键点可见率 {visible_ratio:.2f} 偏低（建议 ≥{VISIBLE_GATE:.2f}），"
            "可能有遮挡或出画"
        )
    else:
        feedback.append(f"关键点可见率 {visible_ratio * 100.0:.1f}%，覆盖充分")

    if jitter_rms >= JITTER_MAX:
        feedback.append(
            f"身体抖动 RMS {jitter_rms:.3f} 超过 {JITTER_MAX:.2f}，动作稳定性不足"
        )
    elif jitter_rms >= 0.03:
        feedback.append(f"身体抖动 RMS {jitter_rms:.3f} 略高，注意动作稳定")
    else:
        feedback.append(f"身体抖动 RMS {jitter_rms:.3f}，稳定性良好")

    if motion_ratio <= 0.05:
        feedback.append(f"动作幅度指标 {motion_ratio:.3f} 偏低，可能未完整跟练")
    else:
        feedback.append(f"动作幅度指标 {motion_ratio:.3f}，动作量正常")

    return {
        "valid": not reasons,
        "invalid_reason": "；".join(reasons) if reasons else None,
        "scored": False,
        "scores": {
            "posture": None,
            "completeness": None,
            "rhythm": None,
            "stability": None,
            "total": None,
        },
        "feedback": feedback[:5],
        "features": features,
    }


# 反馈关键词 -> 汇总问题类别（顺序即优先级）
_ISSUE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("左手肘角度偏差", ("左手肘", "left_elbow", "左肘")),
    ("右手肘角度偏差", ("右手肘", "right_elbow", "右肘")),
    ("左肩角度偏差", ("左肩",)),
    ("右肩角度偏差", ("右肩",)),
    ("左髋角度偏差", ("左髋",)),
    ("右髋角度偏差", ("右髋",)),
    ("躯干倾斜", ("躯干",)),
    ("节奏偏慢", ("偏慢", "节奏慢")),
    ("节奏偏快", ("偏快", "节奏快")),
    ("动作阶段缺失", ("阶段缺失", "阶段覆盖", "动作缺失", "缺阶段")),
    ("身体稳定性不足", ("晃动", "抖动", "稳定")),
    ("可见率不足", ("可见率", "遮挡", "出画")),
    ("关键点质量不足", ("置信度", "关键点")),
    ("动作幅度不足", ("幅度",)),
]


def _issue_of(text: str) -> str | None:
    """把一条反馈归类到问题类别；无法归类返回 None。"""
    s = str(text or "")
    for issue, keywords in _ISSUE_RULES:
        if any(k in s for k in keywords):
            return issue
    return None


def summarize_class(persons: list[dict]) -> dict:
    """班级汇总：人数、有效人数、平均分、达标率、覆盖率与高频问题。

    参数
    ----
    persons: 分析结果 ``persons`` 列表（元素为 ``score_person`` 的返回结构）。

    返回
    ----
    dict：``n_persons / n_valid / mean_total / pass_rate / coverage /
    common_issues``。``pass_rate`` 以全部检测人数为分母（≥60 视为达标），
    与契约示例 ``3/4=0.75`` 一致。``common_issues`` 取前 3，按 count 降序。
    """
    persons = list(persons or [])
    n_persons = len(persons)

    totals: list[float] = []
    visible: list[float] = []
    n_valid = 0
    issue_counter: dict[str, int] = {}

    for p in persons:
        if not isinstance(p, dict):
            continue
        visible.append(min(max(_num(p.get("visible_ratio")), 0.0), 1.0))

        scores = p.get("scores")
        is_valid = bool(p.get("valid")) and isinstance(scores, dict)
        total = None
        if isinstance(scores, dict):
            raw_total = scores.get("total")
            if raw_total is not None:
                total = _num(raw_total, default=float("nan"))
                if not math.isfinite(total):
                    total = None
        if is_valid:
            n_valid += 1
            if total is not None:
                totals.append(float(total))

        # 每人每个类别最多计一次，避免同一人多条同类反馈刷高计数
        seen: set[str] = set()
        for text in p.get("feedback") or []:
            issue = _issue_of(text)
            if issue is None or issue in seen:
                continue
            seen.add(issue)
            issue_counter[issue] = issue_counter.get(issue, 0) + 1

    mean_total = round(float(np.mean(totals)), 1) if totals else 0.0
    pass_count = sum(1 for t in totals if t >= PASS_TOTAL)
    pass_rate = round(float(pass_count) / float(n_persons), 4) if n_persons else 0.0
    coverage = round(float(np.mean(visible)), 3) if visible else 0.0

    common_issues = [
        {"issue": issue, "count": count}
        for issue, count in sorted(
            issue_counter.items(), key=lambda kv: (-kv[1], kv[0])
        )[:3]
    ]

    return {
        "n_persons": n_persons,
        "n_valid": n_valid,
        "mean_total": mean_total,
        "pass_rate": pass_rate,
        "coverage": coverage,
        "common_issues": common_issues,
    }
