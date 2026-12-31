"""scoring.py 单元测试：门控 / 四维评分 / 反馈 / 自评 / 班级汇总。"""

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import scoring as S  # noqa: E402


def _angle_dict(value: float = 90.0, n: int = 120) -> dict:
    return {k: np.full(n, float(value)) for k in S.JOINT_KEYS}


def _call(**overrides):
    kwargs = dict(
        timeline_angles=_angle_dict(),
        template_angles=_angle_dict(),
        kp_conf_mean=0.90,
        visible_ratio=0.95,
        dtw_dist=0.20,
        phase_coverage=0.90,
        tempo_error_pct=2.0,
        jitter_rms=0.01,
    )
    kwargs.update(overrides)
    return S.score_person(**kwargs)


def test_gate_low_confidence():
    res = _call(kp_conf_mean=0.41)
    assert res["valid"] is False
    assert res["scores"] is None
    assert res["invalid_reason"] is not None
    assert "0.41" in res["invalid_reason"]
    assert "置信度" in res["invalid_reason"]
    assert len(res["feedback"]) <= 5
    assert any("0.41" in f for f in res["feedback"])
    # features 仍然给出，便于前端展示质量
    assert res["features"]["mean_kp_conf"] == 0.41


def test_gate_visible_and_coverage():
    low_vis = _call(visible_ratio=0.40)
    assert low_vis["valid"] is False
    assert "可见率" in low_vis["invalid_reason"]

    low_cov = _call(phase_coverage=0.50)
    assert low_cov["valid"] is False
    assert "阶段覆盖率" in low_cov["invalid_reason"]

    # 恰好等于阈值应通过
    boundary = _call(kp_conf_mean=0.50, visible_ratio=0.50, phase_coverage=0.60)
    assert boundary["valid"] is True
    assert boundary["scores"] is not None


def test_score_composition_and_posture_mapping():
    template = _angle_dict(90.0)
    timeline = _angle_dict(90.0)
    timeline["left_elbow"] = np.full(120, 112.5)  # 单手肘平均偏差 22.5°

    res = _call(
        timeline_angles=timeline,
        template_angles=template,
        phase_coverage=0.90,
        tempo_error_pct=6.0,
        jitter_rms=0.02,
    )
    assert res["valid"] is True
    scores = res["scores"]

    # 7 个关节中只有左手肘偏差 22.5°，平均偏差 = 22.5/7
    expected_posture = 100.0 * (1.0 - (22.5 / 7.0) / 45.0)
    assert np.isclose(scores["posture"], round(expected_posture, 1), atol=1e-9)
    assert np.isclose(scores["completeness"], 90.0, atol=1e-9)
    assert np.isclose(scores["rhythm"], 80.0, atol=1e-9)
    assert np.isclose(scores["stability"], 75.0, atol=1e-9)

    expected_total = round(
        0.4 * scores["posture"]
        + 0.25 * scores["completeness"]
        + 0.2 * scores["rhythm"]
        + 0.15 * scores["stability"],
        1,
    )
    assert np.isclose(scores["total"], expected_total, atol=1e-9)

    # 最大偏差关节与度数
    assert res["max_deviation_joint"] == "left_elbow"
    assert np.isclose(res["max_deviation_deg"], 22.5, atol=1e-9)

    # 反馈：最多 5 条，全部含数字，且点名左手肘/节奏偏慢
    assert len(res["feedback"]) <= 5
    assert all(re.search(r"\d", f) for f in res["feedback"])
    joined = "；".join(res["feedback"])
    assert "左手肘" in joined
    assert "22.5" in joined
    assert "偏慢" in joined


def test_extreme_scores_and_fast_rhythm():
    res = _call(
        template_angles=_angle_dict(90.0),
        timeline_angles=_angle_dict(90.0),
        phase_coverage=1.0,
        tempo_error_pct=30.0,
        jitter_rms=0.08,
    )
    scores = res["scores"]
    assert scores["posture"] == 100.0
    assert scores["completeness"] == 100.0
    assert scores["rhythm"] == 0.0
    assert scores["stability"] == 0.0
    assert np.isclose(scores["total"], 65.0, atol=1e-9)

    fast = _call(tempo_error_pct=-12.0)
    assert any("偏快" in f and "12" in f for f in fast["feedback"])


def test_positive_feedback_when_total_high():
    res = _call(
        phase_coverage=1.0,
        tempo_error_pct=0.0,
        jitter_rms=0.0,
    )
    assert res["scores"]["total"] == 100.0
    joined = "；".join(res["feedback"])
    assert "100.0" in joined
    assert ("优秀" in joined) or ("标准" in joined)


def test_self_only_mode():
    res = S.score_self_only(
        kp_conf_mean=0.88,
        visible_ratio=0.97,
        jitter_rms=0.01,
        motion_ratio=0.50,
    )
    assert res["scored"] is False
    assert res["valid"] is True
    assert res["scores"] == {
        "posture": None,
        "completeness": None,
        "rhythm": None,
        "stability": None,
        "total": None,
    }
    assert len(res["feedback"]) <= 5
    assert all(re.search(r"\d", f) for f in res["feedback"])
    assert set(
        ["mean_kp_conf", "visible_ratio", "jitter_rms", "motion_ratio"]
    ).issubset(res["features"])

    low = S.score_self_only(
        kp_conf_mean=0.30,
        visible_ratio=0.40,
        jitter_rms=0.02,
        motion_ratio=0.20,
    )
    assert low["valid"] is False
    assert low["invalid_reason"] and "0.30" in low["invalid_reason"]


def test_summarize_class_counts():
    persons = [
        {
            "valid": True,
            "visible_ratio": 0.90,
            "scores": {"total": 90.0},
            "feedback": ["左手肘角度平均偏差 12.0°，与模板动作幅度不一致"],
        },
        {
            "valid": True,
            "visible_ratio": 0.80,
            "scores": {"total": 80.0},
            "feedback": ["节奏整体偏慢 10%"],
        },
        {
            "valid": True,
            "visible_ratio": 0.70,
            "scores": {"total": 50.0},
            "feedback": ["左手肘角度平均偏差 20.0°", "节奏整体偏慢 8%"],
        },
        {
            "valid": False,
            "visible_ratio": 0.50,
            "scores": None,
            "feedback": ["关键点平均置信度 0.41 低于 0.50，无法评分"],
        },
    ]
    summary = S.summarize_class(persons)

    assert summary["n_persons"] == 4
    assert summary["n_valid"] == 3
    assert np.isclose(summary["mean_total"], 73.3, atol=1e-9)
    # 90、80 达标；分母为全部 4 人
    assert np.isclose(summary["pass_rate"], 0.5, atol=1e-9)
    assert np.isclose(summary["coverage"], 0.725, atol=1e-9)

    issues = {item["issue"]: item["count"] for item in summary["common_issues"]}
    assert len(summary["common_issues"]) <= 3
    assert issues["左手肘角度偏差"] == 2
    assert issues["节奏偏慢"] == 2
    assert issues["关键点质量不足"] == 1


def test_summarize_empty():
    summary = S.summarize_class([])
    assert summary["n_persons"] == 0
    assert summary["n_valid"] == 0
    assert summary["mean_total"] == 0.0
    assert summary["pass_rate"] == 0.0
    assert summary["coverage"] == 0.0
    assert summary["common_issues"] == []
