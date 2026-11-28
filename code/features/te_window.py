# code/features/te_window.py
"""TE 过程窗口特征层。

职责（只做这一件事）：
    滑动窗口 → 每个变量 5 个**尺度无关**统计量 → 260 维特征向量 / 异常变量排序

为什么不直接把原始 52 个测点丢给分类器：
    TE 各测点量纲差了三四个数量级（kscmh / kg·h⁻¹ / kPa / % / ℃），
    直接拼接会让大数测点在树模型里天然占优。这里每个变量只保留
    「相对自身波动」的统计量（cv、趋势斜率/半窗差都被自身尺度归一），
    因此 260 维特征之间可比，也才能用同一套阈值做跨变量排序。

5 个统计量的物理含义：
    mean        窗口均值        —— 水平（阶跃类故障主要在这里）
    std         窗口标准差      —— 波动（随机类、阀粘滞类故障主要在这里）
    cv          变异系数 std/|mean| —— 无量纲的波动强度，跨变量可比
    trend_slope 对时间的最小二乘斜率（原始单位/点）—— 走向
    half_diff   后半窗均值 − 前半窗均值 —— 走向的另一种（更抗噪的）度量

设计要点：
    * 批量为王 —— 训练时每条轨迹有上千个窗口，逐个窗口调 scipy.linregress
      会慢到不可用；这里用 sliding_window_view 把整条轨迹一次算完。
    * 尺度无关 —— trend_slope / half_diff 的强弱不靠绝对阈值判断，
      而是除以「窗口自身的 std」，见 trend_ratio()。
    * 基准库必须与推理同窗口长度 —— trend_slope 与 half_diff 强依赖
      窗口长度，用 200 点建的库去判 100 点的窗口，正常数据的走向分数
      会整体漂移约 1σ。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 特征顺序是契约：模型训练、基准库、推理必须完全一致，改动等于让旧模型失效
FEATURE_KEYS = ("mean", "std", "cv", "trend_slope", "half_diff")
N_FEATURES = len(FEATURE_KEYS)


# =============================================================================
# 1. 滑窗
# =============================================================================

def window_starts(n_rows: int, window_size: int, step_size: int) -> np.ndarray:
    """返回每个窗口的起始行号。行数不足一个窗口时返回空数组。"""
    if n_rows < window_size:
        return np.empty(0, dtype=int)
    return np.arange(0, n_rows - window_size + 1, step_size, dtype=int)


def iter_windows(arr: np.ndarray, window_size: int, step_size: int):
    """逐窗口产出 (start, block)。block 形状 (window_size, n_vars)。

    适合内存吃紧的大文件；批量计算请用 window_features()。
    """
    arr = np.asarray(arr, dtype=np.float64)
    for start in window_starts(arr.shape[0], window_size, step_size):
        yield int(start), arr[start:start + window_size]


# =============================================================================
# 2. 批量特征计算
# =============================================================================

def window_features(arr: np.ndarray, window_size: int, step_size: int):
    """一次算完整条轨迹所有窗口的 5 个统计量。

    参数
    ----
    arr : (n_rows, n_vars) 的数值矩阵（已去除非数值列）

    返回
    ----
    feats  : (n_windows, n_vars, 5)  float64，最后一维顺序为 FEATURE_KEYS
    starts : (n_windows,)           每个窗口的起始行号
    """
    arr = np.asarray(arr, dtype=np.float64)
    n_rows, n_vars = arr.shape
    starts = window_starts(n_rows, window_size, step_size)
    if starts.size == 0:
        return np.zeros((0, n_vars, N_FEATURES), dtype=np.float64), starts

    # 花式索引一次性切出所有窗口：(n_windows, window_size, n_vars)
    idx = starts[:, None] + np.arange(window_size, dtype=int)[None, :]
    blocks = arr[idx]

    m = window_size
    mean = blocks.mean(axis=1)                                   # (n_win, n_vars)

    if m > 1:
        std = blocks.std(axis=1, ddof=1)                         # 与 pandas .std() 一致
    else:                                                        # pragma: no cover
        std = np.zeros_like(mean)

    # 变异系数：|mean| 太小时（如成分通道恒为 0）定义为 0，避免除零爆炸
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(np.abs(mean) > 1e-12, std / np.abs(mean), 0.0)
    cv = np.nan_to_num(cv, nan=0.0, posinf=0.0, neginf=0.0)

    # 最小二乘斜率（对 x = 0..m-1）： slope = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)²
    # 展开后 Σ(x-x̄)(y-ȳ) = Σ x·y − m·x̄·ȳ，用一次张量缩并即可，无需 scipy。
    x = np.arange(m, dtype=np.float64)
    x_c = x - x.mean()
    denom = float((x_c ** 2).sum())
    slope = np.tensordot(blocks, x_c, axes=([1], [0])) / denom   # (n_win, n_vars)

    # 半窗净变化：更抗噪的走向度量（不假设线性）
    half = m // 2
    half_diff = blocks[:, m - half:, :].mean(axis=1) - blocks[:, :half, :].mean(axis=1)

    feats = np.stack([mean, std, cv, slope, half_diff], axis=-1)
    return feats, starts


def trend_ratio(feats: np.ndarray) -> np.ndarray:
    """尺度无关的走向强度 = half_diff / std（形状与 half_diff 相同）。

    阶跃类故障（IDV1/4/6）在稳态窗口内几乎没有趋势，
    所以走向判据单独用是不够的，必须配合水平偏移一起看。
    """
    std = feats[..., 1]
    half_diff = feats[..., 4]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(std > 1e-12, half_diff / std, 0.0)
    return np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# 3. 基准库（正常工况的"体检报告"）
# =============================================================================

def build_baseline(normal_arrays, window_size: int, step_size: int,
                   ddof: int = 0) -> dict:
    """用正常工况轨迹建基准特征库。

    参数
    ----
    normal_arrays : 可迭代的 (n_rows, n_vars) 数值矩阵（只放正常工况数据！）
    ddof          : 求基准 std 时的自由度；0 = 全体正常窗口的总体标准差

    返回
    ----
    {"mean": (n_vars, 5), "std": (n_vars, 5), "n_windows": int,
     "window_size": int, "step_size": int, "feature_keys": [...]}
    """
    chunks = []
    for arr in normal_arrays:
        feats, _ = window_features(arr, window_size, step_size)
        if feats.shape[0]:
            chunks.append(feats)
    if not chunks:
        raise ValueError("基准库为空：没有提供任何足够长的正常工况轨迹")
    all_feats = np.concatenate(chunks, axis=0)          # (N, n_vars, 5)

    base_mean = all_feats.mean(axis=0)
    base_std = all_feats.std(axis=0, ddof=ddof)
    # 标准差为 0（该变量在该特征上完全不动）时给一个极小值，避免下游除零
    base_std = np.where(base_std > 1e-12, base_std, 1e-12)

    return {
        "mean": base_mean,
        "std": base_std,
        "n_windows": int(all_feats.shape[0]),
        "window_size": int(window_size),
        "step_size": int(step_size),
        "feature_keys": list(FEATURE_KEYS),
    }


def baseline_from_dataframes(dfs, window_size: int, step_size: int, ddof: int = 0) -> dict:
    """build_baseline 的 DataFrame 版本（自动丢弃非数值列）。"""
    arrays = [df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64) for df in dfs]
    return build_baseline(arrays, window_size, step_size, ddof=ddof)


# =============================================================================
# 4. 异常变量排序（"哪些测点不对劲"）
# =============================================================================

def _shift_label(z: float, threshold: float) -> tuple[str, float]:
    """按 σ 把水平偏移分成 偏高 / 偏低 / 正常。"""
    if z > threshold:
        return "high", float(z)
    if z < -threshold:
        return "low", float(z)
    return "normal", float(z)


def _trend_label(ratio: float, ratio_threshold: float) -> tuple[str, float]:
    """按"半窗净变化 / 窗口自身波动"把走向分成 上升 / 下降 / 平稳。

    用比值而不是绝对斜率：斜率带物理量纲，
    0.005 这个绝对阈值对 kPa 合适、对 mol% 就是灾难。
    """
    if ratio > ratio_threshold:
        return "rising", float(ratio)
    if ratio < -ratio_threshold:
        return "falling", float(ratio)
    return "stable", float(ratio)


def top_anomalous_vars(feats_window: np.ndarray, baseline: dict,
                       variable_names=None, top_k: int = 10,
                       shift_z_threshold: float = 1.0,
                       trend_ratio_threshold: float = 0.3) -> list[dict]:
    """把单个窗口的特征与正常基准逐变量逐特征比对，返回偏离最大的前 top_k 个变量。

    参数
    ----
    feats_window : (n_vars, 5) 单个窗口的特征矩阵
    baseline     : build_baseline() 的返回值

    返回
    ----
    [{"variable": "Var_3", "variable_name": "E进料流量", "anomaly_score": 2.41,
      "feature_scores": {...}, "shift": "high", "shift_score": 1.83,
      "trend": "rising", "trend_score": 1.20, "level_shift": 1.83,
      "trend_ratio": 1.20, "mean": ..., "std": ...}, ...]  按 anomaly_score 降序
    """
    feats_window = np.asarray(feats_window, dtype=np.float64)
    base_mean = np.asarray(baseline["mean"], dtype=np.float64)
    base_std = np.asarray(baseline["std"], dtype=np.float64)
    n_vars = feats_window.shape[0]

    if variable_names is None:
        variable_names = [f"Var_{i + 1}" for i in range(n_vars)]

    # 逐特征标准化偏离，再对 5 个特征取平均 → 单一"可疑度"
    z = np.abs(feats_window - base_mean) / base_std            # (n_vars, 5)
    score = z.mean(axis=1)

    ratio = trend_ratio(feats_window[None, :, :])[0]           # (n_vars,)
    shift_z = (feats_window[:, 0] - base_mean[:, 0]) / base_std[:, 0]

    order = np.argsort(-score)[:top_k]
    out = []
    for j in order:
        shift, shift_score = _shift_label(float(shift_z[j]), shift_z_threshold)
        trend, trend_score = _trend_label(float(ratio[j]), trend_ratio_threshold)
        out.append({
            "variable": str(variable_names[j]),
            "variable_name": str(variable_names[j]),
            "anomaly_score": round(float(score[j]), 4),
            "feature_scores": {k: round(float(z[j, i]), 4) for i, k in enumerate(FEATURE_KEYS)},
            "mean": round(float(feats_window[j, 0]), 6),
            "std": round(float(feats_window[j, 1]), 6),
            "baseline_mean": round(float(base_mean[j, 0]), 6),
            "baseline_std": round(float(base_std[j, 0]), 6),
            "shift": shift,
            "shift_score": round(float(shift_score), 4),
            "level_shift": round(float(shift_score), 4),
            "trend": trend,
            "trend_score": round(float(trend_score), 4),
            "trend_ratio": round(float(trend_score), 4),
        })
    return out


def attach_variable_names(rows: list[dict], mapping: dict) -> list[dict]:
    """把 Var_N 换成中文名（就地补充 variable_name 字段）。"""
    for row in rows:
        meta = mapping.get(row["variable"]) or {}
        if meta.get("name"):
            row["variable_name"] = f"{row['variable']}（{meta['name']}）"
    return rows


# =============================================================================
# 5. 特征向量（给分类器用）
# =============================================================================

def vectorize(feats: np.ndarray) -> np.ndarray:
    """(n_windows, n_vars, 5) → (n_windows, n_vars*5)，变量优先展开。

    展开顺序固定为：Var_1 的 5 个统计量，Var_2 的 5 个统计量，……
    与 FEATURE_KEYS 一起构成模型的特征契约。
    """
    feats = np.asarray(feats, dtype=np.float32)
    n_win, n_vars, n_feat = feats.shape
    return feats.reshape(n_win, n_vars * n_feat)


def vectorize_one(feats_window: np.ndarray) -> np.ndarray:
    """(n_vars, 5) → (1, n_vars*5)。"""
    return vectorize(np.asarray(feats_window, dtype=np.float64)[None, :, :])


def feature_names(n_vars: int, prefix: str = "Var") -> list[str]:
    """与 vectorize 对应的可读特征名，写进模型报告便于追溯。"""
    return [f"{prefix}_{v + 1}:{k}" for v in range(n_vars) for k in FEATURE_KEYS]


# =============================================================================
# 6. 单条轨迹的便捷封装
# =============================================================================

def features_of_dataframe(df: pd.DataFrame, window_size: int, step_size: int):
    """DataFrame → (feats, starts, variable_names)。自动丢弃非数值列。"""
    numeric = df.select_dtypes(include=[np.number])
    return (*window_features(numeric.to_numpy(dtype=np.float64), window_size, step_size),
            list(numeric.columns))


def text_summary(fault_info: dict, anomalous_vars: list[dict]) -> str:
    """把"分类结果 + 异常变量"压成一段给 LLM 的紧凑上下文。"""
    score_label = "未校准判定得分" if fault_info.get("calibrated") is False else "置信度"
    lines = [f"故障类别：{fault_info.get('fault_name', '—')}"
             f"（{score_label} {fault_info.get('confidence', 0):.1%}）"]
    lines.append("异常变量（相对正常工况的偏离程度由大到小）：")
    for row in anomalous_vars:
        vid = str(row["variable"])
        name = str(row.get("variable_name") or "")
        # ``attach_variable_names`` 已经把 ``variable_name`` 写成「Var_3（E进料流量）」；
        # 这里再套一层括号会得到「Var_3（Var_3（E进料流量））」，所以先判断是否已含编号。
        if name and not name.startswith(vid):
            disp = f"{vid}（{name}）"
        elif name:
            disp = name
        else:
            disp = vid
        lines.append(
            f"  - {disp}"
            f" 偏离得分={row['anomaly_score']:.2f}"
            f" 水平={row.get('shift', '—')}"
            f" 走向={row.get('trend', '—')}"
        )
    return "\n".join(lines)
