"""姿态特征提取：关键点归一化、关节角度、重采样、DTW、动作能量与节拍。

坐标约定
--------
- 输入关键点遵循 COCO-17 顺序，形状为 ``[T, 17, 2]``，单位为像素。
- 归一化后坐标以「躯干长度」为单位（1.0 = 肩中点到髋中点的距离），
  原点为左右髋中点。
- 图像坐标系 **y 向下**：正常站立时肩部 y 小于髋部 y。
- 所有角度单位为度（°），范围 0–180。
- 所有函数对 NaN 安全；时间长度为 0 时返回空数组或合理默认值。
"""

from __future__ import annotations

import numpy as np

# COCO-17 关键点顺序（索引即位置）
KP_NAMES: list[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# 常用关键点索引，避免魔法数字散落
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_ELBOW, _R_ELBOW = 7, 8
_L_WRIST, _R_WRIST = 9, 10
_L_HIP, _R_HIP = 11, 12
_L_KNEE, _R_KNEE = 13, 14

_N_KP = 17
_EPS = 1e-12


def _as_float_array(x) -> np.ndarray:
    """转成 float64 数组，不复制时尽量复用。"""
    return np.asarray(x, dtype=np.float64)


def normalize_keypoints(
    kps: np.ndarray,
    conf: np.ndarray,
    min_conf: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """以躯干为单位归一化关键点。

    参数
    ----
    kps:
        ``[T, 17, 2]`` 像素坐标，y 向下。
    conf:
        ``[T, 17]`` 关键点置信度，范围 0–1。
    min_conf:
        置信度阈值，低于该值的点坐标置 NaN、掩码置 False。

    返回
    ----
    norm:
        ``[T, 17, 2]`` 归一化坐标（单位：躯干长度）。
    mask:
        ``[T, 17]`` 布尔可用掩码（置信度达标、坐标有限且该帧尺度有效）。

    说明
    ----
    原点 = 左右髋中点；尺度 = 左右肩中点与髋中点的欧氏距离。
    当某帧尺度 < 1e-6（关键点退化/缺失）时，该帧所有点置 NaN 且掩码全 False。
    """
    kps = _as_float_array(kps)
    conf = _as_float_array(conf)

    if kps.size == 0:
        return np.empty((0, _N_KP, 2), dtype=np.float64), np.empty(
            (0, _N_KP), dtype=bool
        )

    if kps.ndim != 3 or kps.shape[1:] != (_N_KP, 2):
        raise ValueError("kps 形状必须为 [T, 17, 2]")
    t_len = kps.shape[0]
    if conf.shape != (t_len, _N_KP):
        raise ValueError("conf 形状必须为 [T, 17]")

    hip_mid = (kps[:, _L_HIP, :] + kps[:, _R_HIP, :]) / 2.0
    shoulder_mid = (kps[:, _L_SHOULDER, :] + kps[:, _R_SHOULDER, :]) / 2.0

    torso_vec = shoulder_mid - hip_mid
    scale = np.sqrt(np.sum(torso_vec * torso_vec, axis=1))
    frame_ok = np.isfinite(scale) & (scale > 1e-6)

    # 退化帧先标记，避免除零告警
    safe_scale = np.where(frame_ok, scale, 1.0)
    norm = (kps - hip_mid[:, None, :]) / safe_scale[:, None, None]

    # 坐标本身缺失的点保持 NaN
    norm = np.where(np.isfinite(norm), norm, np.nan)

    mask = (
        np.isfinite(kps).all(axis=2)
        & np.isfinite(norm).all(axis=2)
        & (conf >= float(min_conf))
        & frame_ok[:, None]
    )
    # 不可用点坐标统一置 NaN
    norm[~mask] = np.nan
    # 退化帧整帧无效
    norm[~frame_ok] = np.nan
    mask[~frame_ok] = False

    return norm, mask


def _angle_three_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """计算以 b 为顶点的 a-b-c 夹角，返回 ``[T]`` 度；退化处为 NaN。"""
    v1 = _as_float_array(a) - _as_float_array(b)
    v2 = _as_float_array(c) - _as_float_array(b)
    n1 = np.sqrt(np.sum(v1 * v1, axis=-1))
    n2 = np.sqrt(np.sum(v2 * v2, axis=-1))
    denom = n1 * n2

    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(v1 * v2, axis=-1) / denom
    cos = np.clip(cos, -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))

    bad = (~np.isfinite(denom)) | (denom <= _EPS) | (~np.isfinite(ang))
    ang = np.where(bad, np.nan, ang)
    return ang


def joint_angles(kps_norm: np.ndarray) -> dict[str, np.ndarray]:
    """由归一化关键点计算 7 个关节角（单位：度）。

    参数
    ----
    kps_norm: ``[T, 17, 2]``，可直接是 ``normalize_keypoints`` 的输出
              （缺失点为 NaN）。

    返回
    ----
    dict，键固定为：
        left_elbow / right_elbow：肩-肘-腕夹角
        left_shoulder / right_shoulder：髋-肩-肘夹角
        left_hip / right_hip：肩-髋-膝夹角
        torso_lean：肩中点相对髋中点的躯干偏离竖直方向角（竖直 = 0°）

    角度范围 0–180；缺少关键点或向量退化处为 NaN。
    """
    kps = _as_float_array(kps_norm)
    if kps.size == 0:
        return {k: np.empty(0, dtype=np.float64) for k in _ANGLE_KEYS}
    if kps.ndim != 3 or kps.shape[1:] != (_N_KP, 2):
        raise ValueError("kps_norm 形状必须为 [T, 17, 2]")

    out = {
        "left_elbow": _angle_three_points(
            kps[:, _L_SHOULDER], kps[:, _L_ELBOW], kps[:, _L_WRIST]
        ),
        "right_elbow": _angle_three_points(
            kps[:, _R_SHOULDER], kps[:, _R_ELBOW], kps[:, _R_WRIST]
        ),
        "left_shoulder": _angle_three_points(
            kps[:, _L_HIP], kps[:, _L_SHOULDER], kps[:, _L_ELBOW]
        ),
        "right_shoulder": _angle_three_points(
            kps[:, _R_HIP], kps[:, _R_SHOULDER], kps[:, _R_ELBOW]
        ),
        "left_hip": _angle_three_points(
            kps[:, _L_SHOULDER], kps[:, _L_HIP], kps[:, _L_KNEE]
        ),
        "right_hip": _angle_three_points(
            kps[:, _R_SHOULDER], kps[:, _R_HIP], kps[:, _R_KNEE]
        ),
    }

    # 躯干偏离角：向量为髋中点 -> 肩中点；竖直向上为 (0, -1)（y 向下）。
    hip_mid = (kps[:, _L_HIP, :] + kps[:, _R_HIP, :]) / 2.0
    shoulder_mid = (kps[:, _L_SHOULDER, :] + kps[:, _R_SHOULDER, :]) / 2.0
    vx = shoulder_mid[:, 0] - hip_mid[:, 0]
    vy = shoulder_mid[:, 1] - hip_mid[:, 1]
    torso = np.degrees(np.arctan2(np.abs(vx), -vy))
    n = np.sqrt(vx * vx + vy * vy)
    torso = np.where((n <= _EPS) | ~np.isfinite(torso), np.nan, torso)
    out["torso_lean"] = torso

    return out


_ANGLE_KEYS = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "torso_lean",
]


def resample_sequence(
    kps_norm: np.ndarray,
    mask: np.ndarray,
    n: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """在时间轴上把姿态序列线性插值到固定 ``n`` 帧。

    参数
    ----
    kps_norm: ``[T, 17, 2]`` 归一化坐标。
    mask: ``[T, 17]`` 可用掩码。
    n: 目标帧数（模板固定 120 帧）。

    返回
    ----
    (out, out_mask):
        out ``[n, 17, 2]``，out_mask ``[n, 17]``。
        每个关键点只使用自己的有效帧插值；整段无有效帧的点保持 NaN/False。
        输入为空或 ``n <= 0`` 时返回对应空/全 NaN 结构，不抛异常。
    """
    kps = _as_float_array(kps_norm)
    m = np.asarray(mask, dtype=bool)
    n = int(n)

    if n <= 0:
        return np.empty((0, _N_KP, 2), dtype=np.float64), np.empty(
            (0, _N_KP), dtype=bool
        )

    if kps.size == 0:
        return (
            np.full((n, _N_KP, 2), np.nan, dtype=np.float64),
            np.zeros((n, _N_KP), dtype=bool),
        )

    if kps.ndim != 3 or kps.shape[1:] != (_N_KP, 2):
        raise ValueError("kps_norm 形状必须为 [T, 17, 2]")
    t_len = kps.shape[0]
    if m.shape != (t_len, _N_KP):
        raise ValueError("mask 形状必须为 [T, 17]")

    target = np.linspace(0.0, float(t_len - 1), n)
    out = np.full((n, _N_KP, 2), np.nan, dtype=np.float64)
    out_mask = np.zeros((n, _N_KP), dtype=bool)

    for j in range(_N_KP):
        valid = m[:, j] & np.isfinite(kps[:, j, :]).all(axis=1)
        idx = np.nonzero(valid)[0]
        if idx.size == 0:
            continue
        xs = idx.astype(np.float64)
        for d in range(2):
            out[:, j, d] = np.interp(target, xs, kps[idx, j, d])
        out_mask[:, j] = True

    return out, out_mask


def _pairwise_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐对欧氏代价：忽略任一侧为 NaN 的维度；无公共维度时记惩罚 1.0。"""
    t_len = a.shape[0]
    s_len = b.shape[0]
    valid = np.isfinite(a)[:, None, :, :] & np.isfinite(b)[None, :, :, :]
    diff = np.where(valid, a[:, None, :, :] - b[None, :, :, :], 0.0)
    count = valid.sum(axis=(2, 3))
    sq_sum = (diff * diff).sum(axis=(2, 3))
    cost = np.ones((t_len, s_len), dtype=np.float64)
    ok = count > 0
    cost[ok] = np.sqrt(sq_sum[ok] / count[ok])
    return cost


def dtw_distance(
    a: np.ndarray,
    b: np.ndarray,
    band_ratio: float = 0.15,
) -> tuple[float, list[tuple[int, int]]]:
    """带 Sakoe-Chiba 带约束的 DTW 距离。

    参数
    ----
    a: ``[T, 17, 2]``，b: ``[S, 17, 2]``，NaN 维度不参与距离计算。
    band_ratio: 带宽比例（相对于归一化时间轴），0–1；默认 0.15。

    返回
    ----
    (normalized_distance, path)：
        normalized_distance = 累计代价 / 路径节点数；
        路径为 ``[(i, j), ...]``，从 (0,0) 到 (T-1,S-1)。
        输入为空时返回 ``(0.0, [])``。

    说明
    ----
    带约束使用归一化时间坐标 ``|i/(T-1) - j/(S-1)| <= band``；
    极端不等长导致带内无连通路径时，会自适应放宽带宽重试。
    """
    a = _as_float_array(a)
    b = _as_float_array(b)
    if a.size == 0 or b.size == 0:
        return 0.0, []
    if a.ndim != 3 or a.shape[1:] != (_N_KP, 2):
        raise ValueError("a 形状必须为 [T, 17, 2]")
    if b.ndim != 3 or b.shape[1:] != (_N_KP, 2):
        raise ValueError("b 形状必须为 [S, 17, 2]")

    t_len = a.shape[0]
    s_len = b.shape[0]
    cost = _pairwise_cost(a, b)

    band = float(band_ratio)
    if not np.isfinite(band):
        band = 0.15
    band = min(1.0, max(0.0, band))
    if max(t_len, s_len) > 1:
        # 至少覆盖线性对齐所需的半格，避免不等长序列无路可走
        band = max(band, 1.0 / float(max(t_len, s_len) - 1))
    band = min(1.0, band)

    # 极端不等长（如 T=1、S=5）时，带约束可能不存在连通路径；
    # 此时逐步放宽带宽重试，优先保证可用性，最后兜底为无约束对齐。
    bands_to_try = [band]
    for cand in (band * 2.0, 1.0):
        cand = min(1.0, cand)
        if cand > bands_to_try[-1] + 1e-12:
            bands_to_try.append(cand)

    inf = float("inf")

    def _solve(band_value: float) -> tuple[np.ndarray, np.ndarray]:
        pos_i = np.arange(t_len, dtype=np.float64) / float(max(t_len - 1, 1))
        pos_j = np.arange(s_len, dtype=np.float64) / float(max(s_len - 1, 1))
        allowed = np.abs(pos_i[:, None] - pos_j[None, :]) <= band_value + 1e-12
        allowed[0, 0] = True
        allowed[-1, -1] = True

        acc_ = np.full((t_len, s_len), inf, dtype=np.float64)
        back_ = np.full((t_len, s_len), -1, dtype=np.int8)
        for ii in range(t_len):
            row_allowed = allowed[ii]
            row_cost = cost[ii]
            for jj in range(s_len):
                if not row_allowed[jj]:
                    continue
                if ii == 0 and jj == 0:
                    acc_[ii, jj] = row_cost[jj]
                    continue
                best = inf
                bp = -1
                if ii > 0 and acc_[ii - 1, jj] < best:
                    best = acc_[ii - 1, jj]
                    bp = 0
                if jj > 0 and acc_[ii, jj - 1] < best:
                    best = acc_[ii, jj - 1]
                    bp = 1
                if ii > 0 and jj > 0 and acc_[ii - 1, jj - 1] < best:
                    best = acc_[ii - 1, jj - 1]
                    bp = 2
                if bp >= 0:
                    acc_[ii, jj] = row_cost[jj] + best
                    back_[ii, jj] = bp
        return acc_, back_

    acc = np.full((t_len, s_len), inf, dtype=np.float64)
    back = np.full((t_len, s_len), -1, dtype=np.int8)
    for attempt_band in bands_to_try:
        acc, back = _solve(attempt_band)
        if np.isfinite(acc[-1, -1]):
            break

    if not np.isfinite(acc[-1, -1]):
        # 兜底返回无穷距离而不是抛异常
        return float("inf"), []

    path: list[tuple[int, int]] = []
    i, j = t_len - 1, s_len - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        step = int(back[i, j])
        if step == 0:
            i -= 1
        elif step == 1:
            j -= 1
        elif step == 2:
            i -= 1
            j -= 1
        else:  # 异常保护，避免死循环
            break
    path.reverse()

    normalized = float(acc[-1, -1]) / float(len(path))
    return normalized, path


def motion_energy(kps_norm: np.ndarray) -> np.ndarray:
    """逐帧位移能量：相邻帧可用关键点的平均位移（单位：躯干长度）。

    返回 ``[T]``，``energy[0] = 0``。无可用关节的相邻帧贡献 0，NaN 安全。
    """
    kps = _as_float_array(kps_norm)
    if kps.size == 0:
        return np.empty(0, dtype=np.float64)
    if kps.ndim != 3 or kps.shape[1:] != (_N_KP, 2):
        raise ValueError("kps_norm 形状必须为 [T, 17, 2]")

    t_len = kps.shape[0]
    energy = np.zeros(t_len, dtype=np.float64)
    if t_len < 2:
        return energy

    diff = kps[1:] - kps[:-1]
    valid = np.isfinite(diff).all(axis=2)
    diff = np.where(valid[:, :, None], diff, 0.0)
    joint_dist = np.sqrt(np.sum(diff * diff, axis=2))
    count = valid.sum(axis=1)
    total = np.where(valid, joint_dist, 0.0).sum(axis=1)
    energy[1:] = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    return energy


def segment_phases(energy: np.ndarray, n_phases: int) -> list[float]:
    """根据能量峰值把动作切成 ``n_phases`` 段。

    返回 ``n_phases + 1`` 个归一化时间边界（0..1，严格单调），
    首尾固定为 0 和 1。峰值不足或能量恒定时回退为等分。
    """
    n = int(n_phases)
    if n < 1:
        return [0.0, 1.0]

    equal = np.linspace(0.0, 1.0, n + 1).tolist()
    e = np.asarray(energy, dtype=np.float64).ravel()
    if e.size < 3:
        return equal

    e = np.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(e > 0):
        return equal

    # 轻度平滑，抑制单帧噪声尖峰
    win = max(1, min(5, e.size // 10))
    if win > 1:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth = np.convolve(e, kernel, mode="same")
    else:
        smooth = e

    peaks = [
        i
        for i in range(1, smooth.size - 1)
        if smooth[i] > 0
        and smooth[i] > smooth[i - 1]
        and smooth[i] >= smooth[i + 1]
    ]
    # n 段动作需要 n-1 个内边界（首尾固定为 0/1）
    n_inner = n - 1
    if n_inner == 0:
        return [0.0, 1.0]
    if len(peaks) < n_inner:
        return equal

    # 取能量最强的 n-1 个峰作为内边界
    strongest = sorted(peaks, key=lambda i: smooth[i], reverse=True)[:n_inner]
    inner = sorted(float(i) / float(e.size) for i in strongest)

    # 去重并检查严格单调；不合格则等分回退
    if len(set(inner)) != n_inner:
        return equal
    if any(b <= 0.0 or b >= 1.0 for b in inner):
        return equal
    if any(inner[i] >= inner[i + 1] for i in range(n_inner - 1)):
        return equal

    bounds = [0.0] + inner + [1.0]
    if any(bounds[i] >= bounds[i + 1] for i in range(len(bounds) - 1)):
        return equal
    return bounds


def estimate_bpm(energy: np.ndarray, fps: float) -> float:
    """用一维能量序列的自相关峰估计节拍（BPM）。

    参数
    ----
    energy: ``[T]`` 逐帧能量。
    fps: 视频帧率。

    返回
    ----
    60–180 BPM 范围内的估计值；序列过短、能量恒定或无有效峰时返回 0.0。
    """
    e = np.asarray(energy, dtype=np.float64).ravel()
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return 0.0
    if e.size < 3 or not np.isfinite(fps) or fps <= 0:
        return 0.0

    e = np.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
    e = e - e.mean()
    if float(np.max(np.abs(e))) <= _EPS:
        return 0.0

    ac = np.correlate(e, e, mode="full")[e.size - 1 :]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]

    # 60 BPM = 每 fps 帧一拍；180 BPM = 每 fps/3 帧一拍
    lag_min = max(1, int(np.ceil(fps * 60.0 / 180.0)))
    lag_max = min(e.size - 1, int(np.floor(fps * 60.0 / 60.0)))
    if lag_min > lag_max:
        return 0.0

    segment = ac[lag_min : lag_max + 1]
    peak_val = float(np.max(segment))
    if peak_val <= 0:
        return 0.0

    # 取最早出现的显著局部峰，避免把二倍周期（半速）当成基频
    best_lag = None
    for lag in range(lag_min, lag_max + 1):
        if ac[lag] < 0.8 * peak_val:
            continue
        left = ac[lag - 1] if lag > 0 else -np.inf
        right = ac[lag + 1] if lag + 1 < ac.size else -np.inf
        if ac[lag] >= left and ac[lag] >= right:
            best_lag = lag
            break
    if best_lag is None:
        best_lag = lag_min + int(np.argmax(segment))

    bpm = 60.0 * fps / float(best_lag)
    if not np.isfinite(bpm):
        return 0.0
    return float(np.clip(bpm, 60.0, 180.0))
