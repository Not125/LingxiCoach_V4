"""features.py 单元测试：归一化 / 角度 / 重采样 / DTW / 能量 / 分段 / BPM。"""

import sys
from pathlib import Path

import numpy as np

# 允许直接从项目根目录运行 pytest（不依赖安装为包）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import features as F  # noqa: E402


def _base_skeleton() -> np.ndarray:
    """构造一个肩在 y=0、髋在 y=2 的 17 点骨架（y 向下）。"""
    kps = np.zeros((17, 2), dtype=np.float64)
    kps[5] = (-0.5, 0.0)   # left_shoulder
    kps[6] = (0.5, 0.0)    # right_shoulder
    kps[11] = (-0.5, 2.0)  # left_hip
    kps[12] = (0.5, 2.0)   # right_hip
    return kps


def test_kp_names_coco17_order():
    assert len(F.KP_NAMES) == 17
    assert F.KP_NAMES[0] == "nose"
    assert F.KP_NAMES[5] == "left_shoulder"
    assert F.KP_NAMES[9] == "left_wrist"
    assert F.KP_NAMES[11] == "left_hip"
    assert F.KP_NAMES[16] == "right_ankle"
    assert len(set(F.KP_NAMES)) == 17


def test_normalize_origin_scale_and_low_conf():
    kps = _base_skeleton()[None, ...]  # [1,17,2]
    conf = np.ones((1, 17), dtype=np.float64)
    conf[0, 10] = 0.10  # left_wrist 低置信度

    norm, mask = F.normalize_keypoints(kps, conf)

    assert norm.shape == (1, 17, 2)
    assert mask.shape == (1, 17)
    assert mask.dtype == bool

    # 原点 = 髋中点
    hip_mid = (norm[0, 11] + norm[0, 12]) / 2.0
    assert np.allclose(hip_mid, [0.0, 0.0], atol=1e-9)

    # 尺度 = 肩中点-髋中点距离 = 1
    shoulder_mid = (norm[0, 5] + norm[0, 6]) / 2.0
    assert np.isclose(np.linalg.norm(shoulder_mid - hip_mid), 1.0, atol=1e-9)
    assert np.allclose(shoulder_mid, [0.0, -1.0], atol=1e-9)

    # 低置信度点 -> NaN + 掩码 False
    assert np.isnan(norm[0, 10]).all()
    assert not mask[0, 10]
    assert mask[0, 9]  # 同关节另一侧正常


def test_normalize_degenerate_frame_and_empty():
    # 肩髋重合 -> 尺度为 0 -> 整帧 NaN / 全 False
    kps = np.zeros((2, 17, 2), dtype=np.float64)
    conf = np.ones((2, 17), dtype=np.float64)
    norm, mask = F.normalize_keypoints(kps, conf)
    assert np.isnan(norm).all()
    assert not mask.any()

    # 空输入不抛异常
    empty_norm, empty_mask = F.normalize_keypoints(
        np.empty((0, 17, 2)), np.empty((0, 17))
    )
    assert empty_norm.shape == (0, 17, 2)
    assert empty_mask.shape == (0, 17)


def test_joint_angles_right_angle_and_straight():
    # 左臂：肩(0,0) 肘(1,0) 腕(1,1) -> 肘角 90°
    right = np.zeros((1, 17, 2), dtype=np.float64)
    right[0, 5] = (0.0, 0.0)
    right[0, 7] = (1.0, 0.0)
    right[0, 9] = (1.0, 1.0)
    ang = F.joint_angles(right)
    assert set(ang) == {
        "left_elbow",
        "right_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "torso_lean",
    }
    assert np.isclose(ang["left_elbow"][0], 90.0, atol=1e-6)

    # 伸直：腕(2,0) -> 180°
    straight = right.copy()
    straight[0, 9] = (2.0, 0.0)
    ang2 = F.joint_angles(straight)
    assert np.isclose(ang2["left_elbow"][0], 180.0, atol=1e-6)


def test_joint_angles_torso_lean_and_nan():
    kps = np.zeros((1, 17, 2), dtype=np.float64)
    kps[0, 11] = (-0.5, 1.0)
    kps[0, 12] = (0.5, 1.0)
    kps[0, 5] = (0.5, 0.0)
    kps[0, 6] = (1.5, 0.0)
    ang = F.joint_angles(kps)
    # 肩中点 (1,0) 相对髋中点 (0,1)：偏离竖直 45°
    assert np.isclose(ang["torso_lean"][0], 45.0, atol=1e-6)

    # 全零骨架：向量退化 -> NaN，不抛异常
    nan_ang = F.joint_angles(np.zeros((1, 17, 2)))
    assert np.isnan(nan_ang["torso_lean"][0])
    assert np.isnan(nan_ang["left_elbow"][0])

    # 空输入
    empty_ang = F.joint_angles(np.empty((0, 17, 2)))
    assert all(v.shape == (0,) for v in empty_ang.values())


def test_resample_linear_and_empty():
    t_len = 5
    kps = np.zeros((t_len, 17, 2), dtype=np.float64)
    kps[:, :, 0] = np.arange(t_len, dtype=np.float64)[:, None]
    mask = np.ones((t_len, 17), dtype=bool)

    out, out_mask = F.resample_sequence(kps, mask, n=9)
    assert out.shape == (9, 17, 2)
    assert out_mask.shape == (9, 17)
    assert out_mask.all()
    assert np.isclose(out[0, 0, 0], 0.0)
    assert np.isclose(out[2, 0, 0], 1.0)
    assert np.isclose(out[4, 0, 0], 2.0)
    assert np.isclose(out[-1, 0, 0], 4.0)

    # 全部无效 -> 全 NaN
    nan_out, nan_mask = F.resample_sequence(kps, np.zeros_like(mask), n=7)
    assert np.isnan(nan_out).all()
    assert not nan_mask.any()

    # 空输入 -> 形状正确的 NaN 占位
    empty_out, empty_mask = F.resample_sequence(
        np.empty((0, 17, 2)), np.empty((0, 17), dtype=bool), n=120
    )
    assert empty_out.shape == (120, 17, 2)
    assert np.isnan(empty_out).all()
    assert empty_mask.shape == (120, 17)


def test_dtw_identity_translation_scale():
    rng = np.random.default_rng(0)
    a = np.cumsum(rng.normal(scale=0.01, size=(30, 17, 2)), axis=0)

    dist_same, path = F.dtw_distance(a, a.copy())
    assert dist_same < 1e-9
    assert path[0] == (0, 0)
    assert path[-1] == (29, 29)

    # 平移 -> 距离应明显大于 0
    dist_shift, _ = F.dtw_distance(a, a + 0.5)
    assert dist_shift > 0.1

    # 缩放 -> 距离应大于 0
    dist_scale, _ = F.dtw_distance(a, a * 1.5)
    assert dist_scale > 0.01

    # 空输入
    empty_dist, empty_path = F.dtw_distance(
        np.empty((0, 17, 2)), a
    )
    assert empty_dist == 0.0
    assert empty_path == []


def test_dtw_band_constraint():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(30, 17, 2))
    b = rng.normal(size=(40, 17, 2))
    band = 0.10
    dist, path = F.dtw_distance(a, b, band_ratio=band)

    assert np.isfinite(dist)
    assert path[0] == (0, 0)
    assert path[-1] == (29, 39)

    prev = path[0]
    for i, j in path[1:]:
        assert (i - prev[0], j - prev[1]) in {(1, 0), (0, 1), (1, 1)}
        pos_i = i / 29.0
        pos_j = j / 39.0
        assert abs(pos_i - pos_j) <= band + 1e-9
        prev = (i, j)

    # 极端不等长也必须能返回有限距离与完整路径（内部会自适应放宽带宽）
    tiny_dist, tiny_path = F.dtw_distance(
        np.zeros((1, 17, 2)), b, band_ratio=0.15
    )
    assert np.isfinite(tiny_dist)
    assert tiny_path[0] == (0, 0)
    assert tiny_path[-1] == (0, 39)


def test_motion_energy():
    kps = np.zeros((3, 17, 2), dtype=np.float64)
    kps[:, :, 0] = np.arange(3, dtype=np.float64)[:, None]
    energy = F.motion_energy(kps)
    assert energy.shape == (3,)
    assert np.isclose(energy[0], 0.0)
    # 每帧每个关节移动 1
    assert np.allclose(energy[1:], 1.0)

    # 静止
    still = F.motion_energy(np.zeros((4, 17, 2)))
    assert np.allclose(still, 0.0)

    # 空
    assert F.motion_energy(np.empty((0, 17, 2))).shape == (0,)


def test_segment_phases_monotonic():
    energy = np.array([0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0], dtype=np.float64)
    bounds = F.segment_phases(energy, n_phases=4)
    assert len(bounds) == 5
    assert bounds[0] == 0.0
    assert bounds[-1] == 1.0
    assert all(bounds[i] < bounds[i + 1] for i in range(len(bounds) - 1))
    assert all(0.0 <= b <= 1.0 for b in bounds)

    # 能量恒定 -> 等分回退
    flat = F.segment_phases(np.zeros(50), n_phases=3)
    assert len(flat) == 4
    assert np.allclose(flat, [0.0, 1 / 3, 2 / 3, 1.0])

    # 过短 -> 等分回退
    short = F.segment_phases(np.array([1.0, 2.0]), n_phases=2)
    assert np.allclose(short, [0.0, 0.5, 1.0])


def test_estimate_bpm_synthetic():
    fps = 30.0
    t = np.arange(0.0, 10.0, 1.0 / fps)
    energy = 1.0 + np.sin(2.0 * np.pi * 2.0 * t)  # 2 Hz = 120 BPM
    bpm = F.estimate_bpm(energy, fps)
    assert abs(bpm - 120.0) <= 6.0

    # 恒定/空序列 -> 0.0
    assert F.estimate_bpm(np.zeros(100), fps) == 0.0
    assert F.estimate_bpm(np.array([]), fps) == 0.0
    assert F.estimate_bpm(np.array([1.0, 2.0]), fps) == 0.0
