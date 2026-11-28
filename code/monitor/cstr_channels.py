# code/monitor/cstr_channels.py
"""CSTR 机理残差通道：从在线观测反解设备/仪表健康参数。

## 为什么不做"分类器"

标准做法是把一段曲线丢给 softmax 分类器，输出一个故障编号。这在长期监测上有
三个结构性缺陷，本模块针对的正是它们：

1. **n 选 1**：分类器的输出是一个概率单纯形，多故障同时发生时最多只能报一个。
   这里是七条通道各自独立做物料/能量衡算反解，天然可以同时报出多个。
2. **只会说"这是第 1 类"**：反解出来的是有量纲的物理量（夹套换热能力 0.60、
   温度计偏置 2.3 K），可以直接进工作票，也可以直接画趋势。
3. **需要见过该故障才能识别**：衡算关系不依赖故障库，因此可以报出训练集里
   从未出现过的退化组合。

## 七条通道

    通道        物理含义                        怎么反解
    ----------  ------------------------------  --------------------------------
    a_est       催化剂/反应活性                  CA、CB 两条物料衡算独立反解再平均
    eta_tj      夹套侧换热能力 UA               夹套能量衡算（不依赖活性，最干净）
    eta_t       釜侧换热能力 UA                 釜温能量衡算（要用到 a_est）
    gf_est      进料执行器增益                  实测进料流量 ÷ 命令流量
    gc_est      冷却剂执行器增益                实测冷却剂流量 ÷ 命令流量
    eta_gap     温度计测量偏置                  两条路径反解出的 UA 之差
    t_hf        温度计高频噪声                  相邻采样温度差的中位绝对值

**关键设计**：a_est / eta_tj / eta_t / gf_est / gc_est 只用过程侧数据；
eta_gap / t_hf 只用温度序列。因此"仪表问题"与"设备问题"在证据上是分开的，
不会互相污染 —— 这也是 eta_gap 能把测量偏置从真实传热退化里摘出来的原因。

尺度问题
    这七个量的量纲差了十几个数量级（gf_est 正常 1.0 而 t_hf 正常 ~0.05），
    所以下游一律先标准化成 z 再比较。见 cstr_monitor.py。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

# =============================================================================
# 通道定义
# =============================================================================

CHANNELS = ["a_est", "eta_tj", "eta_t", "gf_est", "gc_est", "eta_gap", "t_hf"]
CI = {c: i for i, c in enumerate(CHANNELS)}
N_CHANNELS = len(CHANNELS)

#: 必须在对数域做标准化的通道。
#: t_hf 是"|差分的|中位数"，恒为正且右偏；直接算 MAD 会让少数大值把尺度撑大，
#: 真正的噪声故障反而被吸收掉。取 log 后近似正态。
VARIANCE_CHANNELS = {"t_hf"}

#: 每通道的**故障方向**：−1 表示故障时变小，+1 表示变大，0 表示取绝对值（双向）。
CH_DIR = {
    "a_est": -1, "eta_tj": -1, "eta_t": -1,
    "gf_est": -1, "gc_est": -1,
    "eta_gap": 0, "t_hf": +1,
}

#: 通道 → 部件（报警工单里的人话）
CH_PART = {
    "a_est": "催化剂/反应活性",
    "eta_tj": "夹套换热能力 UA",
    "eta_t": "釜侧换热能力 UA",
    "gf_est": "进料执行器（泵/阀）",
    "gc_est": "冷却剂执行器（阀/泵）",
    "eta_gap": "温度变送器（测量偏置）",
    "t_hf": "温度变送器（高频噪声）",
}

#: 故障类型 → 能被它触发的通道集合（离线诊断判据）
FAULT_CHANNEL: dict[str, set[str]] = {
    "heat_transfer_loss": {"eta_tj", "eta_t"},
    "feed_actuator_loss": {"gf_est"},
    "activity_loss": {"a_est"},
    "monitor_temperature_bias": {"eta_gap", "eta_t", "eta_tj"},
    "monitor_temperature_noise": {"t_hf"},
    "coolant_actuator_loss": {"gc_est"},
}

#: 故障类型 → 唯一主通道。校验"紧急程度"与"真实幅度"是否一致时必须用它：
#: 只有主通道的估计量与真值是**同一个物理量、同一个单位**，才谈得上比较。
PRIMARY_CHANNEL = {
    "heat_transfer_loss": "eta_tj",
    "feed_actuator_loss": "gf_est",
    "activity_loss": "a_est",
    "coolant_actuator_loss": "gc_est",
    "monitor_temperature_bias": "eta_gap",
    "monitor_temperature_noise": "t_hf",
}

#: 真值本身带符号、比较时要取模的故障
SIGNED_TRUE_SEVERITY = {"monitor_temperature_bias"}

#: 通道 → 物理量类型/标称值/单位/分级门限/建议动作
CH_SPEC = {
    "a_est": {
        "part": "催化剂/反应活性", "sensor": "CA/CB 物料衡算反解",
        "kind": "loss", "nominal": 1.0, "unit": "%",
        "levels": [(0.10, "🟡 注意"), (0.25, "🟠 警告"), (0.45, "🔴 紧急")],
        "action": "查催化剂失活/中毒、进料杂质；评估是否需补料或再生",
    },
    "eta_tj": {
        "part": "夹套换热能力 UA", "sensor": "冷却侧能量衡算反解",
        "kind": "loss", "nominal": 1.0, "unit": "%",
        "levels": [(0.10, "🟡 注意"), (0.25, "🟠 警告"), (0.45, "🔴 紧急")],
        "action": "查冷却水流量/入口温度、夹套结垢、冷却阀实际开度；必要时降负荷",
    },
    "eta_t": {
        "part": "釜侧换热能力 UA", "sensor": "釜温能量衡算反解",
        "kind": "loss", "nominal": 1.0, "unit": "%",
        "levels": [(0.10, "🟡 注意"), (0.25, "🟠 警告"), (0.45, "🔴 紧急")],
        "action": "与夹套侧对照：两侧同时降 → 真实传热退化；仅此侧降 → 优先怀疑温度测量",
    },
    "gf_est": {
        "part": "进料执行器（泵/阀）", "sensor": "实测流量 ÷ 命令流量",
        "kind": "loss", "nominal": 1.0, "unit": "%",
        "levels": [(0.10, "🟡 注意"), (0.20, "🟠 警告"), (0.35, "🔴 紧急")],
        "action": "查进料阀开度反馈、泵效率、管路堵塞；会导致产量与转化率同时下降",
    },
    "gc_est": {
        "part": "冷却剂执行器（阀/泵）", "sensor": "实测冷却流量 ÷ 命令流量",
        "kind": "loss", "nominal": 1.0, "unit": "%",
        "levels": [(0.10, "🟡 注意"), (0.25, "🟠 警告"), (0.45, "🔴 紧急")],
        "action": "查冷却阀开度反馈与气源、冷却泵；与夹套传热下降互为混淆项，需联合判断",
    },
    "eta_gap": {
        "part": "温度变送器（测量偏置）", "sensor": "两侧 UA 反解之差 → 反算偏置",
        "kind": "biasK", "nominal": 0.0, "unit": "K",
        "levels": [(0.5, "🟡 注意"), (1.5, "🟠 警告"), (3.0, "🔴 紧急")],
        "action": "与过程侧分离：物料/能量衡算一致而两侧 UA 反解分裂 → 判为仪表偏置，先校准",
    },
    "t_hf": {
        "part": "温度变送器（高频噪声）", "sensor": "相邻采样温度差的中位绝对值",
        "kind": "factor", "nominal": 1.0, "unit": "×",
        "levels": [(2.0, "🟡 注意"), (4.0, "🟠 警告"), (8.0, "🔴 紧急")],
        "action": "查变送器接线/接地/屏蔽、供电纹波；噪声会污染所有基于温度的推断",
    },
}

#: eta_gap → 温度计偏置（K）的换算系数。
#: 首阶理论值 −1（见下面 refit_bias_coefficient 的推导）；
#: 用 43 个带标签偏置故障过原点最小二乘拟合得 −0.9296（R²=0.984，中位误差 0.18 K）。
BIAS_K_COEF = -0.9296

#: 报警分级的依据量纲 → 恶化速率门限（每小时）
SLOPE_ESCALATE = {"loss": 0.05, "factor": 0.5, "biasK": 0.3}


# =============================================================================
# 1. 单窗口反解
# =============================================================================

def window_channels(w: pd.DataFrame) -> dict:
    """在一个时间窗口上反解七个通道。

    参数 w 是 observations.csv 的一段（在线唯一可用的数据）。
    返回 {通道名: 标量}，无法反解的通道为 nan。

    反解原理（全部来自 poly_cstr.py 的方程，把"健康参数"当成未知数解出来）：

    物料衡算 (CA)：  dCA/dt = F/100·(CAf − CA) − a·k(T)·CA
        ⇒ a = [ ∫ F/100·(CAf−CA) dt − (CA_end − CA_start) ] / ∫ k(T)·CA dt
    物料衡算 (CB)：  dCB/dt = −F/100·CB + a·k(T)·CA
        ⇒ a = [ ∫ F/100·CB dt + (CB_end − CB_start) ] / ∫ k(T)·CA dt
    两条路径独立，取平均可以互相印证 —— 只剩一条路径异常时说明该路径的
    测点本身有问题，而不是反应活性真的变了。

    夹套能量衡算：  dTj/dt = Fc/20·(Tci − Tj) + 0.5·h·(T − Tj)
        ⇒ eta_tj = [ (Tj_end − Tj_start) − ∫ Fc/20·(Tci−Tj) dt ] / (0.5·∫(T−Tj) dt)
        这条式子**不含** a，所以最干净：夹套侧的结论不会被反应侧的错误污染。

    釜温能量衡算：  dT/dt = F/100·(Tf − T) + 20·a·k·CA − 0.1·h·(T − Tj)
        ⇒ eta_t = [ ∫ F/100·(Tf−T) dt + 20·a·∫k·CA dt − (T_end − T_start) ] / (0.1·∫(T−Tj) dt)

    执行器增益：实测流量和 ÷ 命令流量和（控制器的命令被执行了多少）

    温度计偏置：eta_gap = eta_t − eta_tj。若釜温测量有偏置 b，则反解出的
        "釜侧 UA" 会按 (T−Tj−b)/(T−Tj) 的比例缩小，而夹套侧不受影响，
        于是两条路径分裂 —— 分裂量正比于 b。
    """
    F = w["F_measured_L_min"].to_numpy(float)
    Fc = w["Fc_measured_L_min"].to_numpy(float)
    CA = w["CA_measured_mol_L"].to_numpy(float)
    CB = w["CB_measured_mol_L"].to_numpy(float)
    T = w["T_measured_K"].to_numpy(float)
    Tj = w["Tj_measured_K"].to_numpy(float)
    Tf = w["T_feed_measured_K"].to_numpy(float)
    Tci = w["T_coolant_in_measured_K"].to_numpy(float)
    CAf = w["CA_feed_spec_mol_L"].to_numpy(float)
    Fcmd = w["F_command_L_min"].to_numpy(float)
    Fccmd = w["Fc_command_L_min"].to_numpy(float)

    out = {c: np.nan for c in CHANNELS}
    if len(w) < 3:
        return out

    # Arrhenius 型的温度依赖（poly_cstr 里是 k = 0.1·(1 + θ/35 + θ²/3062.5)/... 的二次展开）
    th = T - 350.0
    kp = np.clip(0.1 + 0.002857142857 * th + 0.00003265306122 * th ** 2, 1e-9, None)

    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    I_kpCA = float(trapz(kp * CA, dx=1.0))
    if I_kpCA > 1e-9:
        a_ca = (float(trapz((F / 100.0) * (CAf - CA), dx=1.0)) - (CA[-1] - CA[0])) / I_kpCA
        a_cb = (float(trapz((F / 100.0) * CB, dx=1.0)) + (CB[-1] - CB[0])) / I_kpCA
        out["a_est"] = float(np.nanmean([a_ca, a_cb]))
        _a_for_eta = out["a_est"] if np.isfinite(out["a_est"]) else 0.0
    else:
        _a_for_eta = np.nan

    I_dT = float(trapz(T - Tj, dx=1.0))
    if abs(I_dT) > 1e-6:
        out["eta_tj"] = ((Tj[-1] - Tj[0])
                         - float(trapz((Fc / 20.0) * (Tci - Tj), dx=1.0))) / (0.5 * I_dT)
        if np.isfinite(_a_for_eta):
            out["eta_t"] = (float(trapz((F / 100.0) * (Tf - T), dx=1.0))
                            + 20.0 * _a_for_eta * I_kpCA
                            - (T[-1] - T[0])) / (0.1 * I_dT)

    out["gf_est"] = F.sum() / max(Fcmd.sum(), 1e-9)
    out["gc_est"] = Fc.sum() / max(Fccmd.sum(), 1e-9)
    out["t_hf"] = float(np.median(np.abs(np.diff(T))))
    if np.isfinite(out["eta_t"]) and np.isfinite(out["eta_tj"]):
        out["eta_gap"] = out["eta_t"] - out["eta_tj"]
    return out


def window_dT(w: pd.DataFrame) -> float:
    """窗口内 (釜温 − 夹套温) 的均值，把 eta_gap 换算成 K 时要用。"""
    T = w["T_measured_K"].to_numpy(float)
    Tj = w["Tj_measured_K"].to_numpy(float)
    return float(np.mean(T - Tj))


def scan_channels(obs: pd.DataFrame, window: int = 60, step: int = 5):
    """滑动窗口反解整条轨迹。

    返回 (times, X)：
        times — 每个窗口的**中心**时刻（min），不是起始时刻
        X     — (n_win, 7) 原始量纲的通道值
    """
    times, rows = [], []
    n = len(obs)
    fd = obs
    for start in range(0, n - window + 1, step):
        seg = fd.iloc[start:start + window]
        times.append(float(seg["time_min"].iloc[0]) + window / 2.0)
        ch = window_channels(seg)
        rows.append([ch[c] for c in CHANNELS])
    return np.asarray(times, float), np.asarray(rows, float)


def scan_dT(obs: pd.DataFrame, window: int = 60, step: int = 5) -> np.ndarray:
    """与 scan_channels 对齐的窗口平均温差序列。"""
    T = obs["T_measured_K"].to_numpy(float)
    Tj = obs["Tj_measured_K"].to_numpy(float)
    d = T - Tj
    return np.array([float(np.mean(d[i:i + window]))
                     for i in range(0, len(obs) - window + 1, step)])


def to_work_domain(X: np.ndarray) -> np.ndarray:
    """把右偏的正量通道搬到对数域，使中位数 + MAD 这类稳健统计量有意义。"""
    Y = np.asarray(X, float).copy()
    for ch in VARIANCE_CHANNELS:
        j = CI[ch]
        if j < Y.shape[1]:
            Y[:, j] = np.log(np.clip(Y[:, j], 1e-9, None))
    return Y


def directional_matrix(Z: np.ndarray) -> np.ndarray:
    """按 CH_DIR 把 z 值折成"沿故障方向有多显著"。

    故障让通道变小（loss 类）时只有 −z 才算证据；双向通道（eta_gap）取 |z|。
    这一折非常关键：不加方向的话，一次正常的负荷调整就能让 7 条通道
    同时"异常"，因为半数通道本来就在往反方向漂。
    """
    S = np.empty_like(Z, float)
    for ch, d in CH_DIR.items():
        j = CI[ch]
        if d < 0:
            S[:, j] = -Z[:, j]
        elif d > 0:
            S[:, j] = Z[:, j]
        else:
            S[:, j] = np.abs(Z[:, j])
    S[~np.isfinite(S)] = -1e9
    return S


# =============================================================================
# 2. 物理量换算与分级
# =============================================================================

def physical_magnitude(channel: str, value: float, baseline: float | None = None,
                       dT: float | None = None) -> tuple[float, str]:
    """把通道原始值换算成能写进工单的物理量。

        loss  类 → 相对标称值的**损失比例**（0.35 → 35%）
        factor类 → 相对基线的**放大倍数**（3.2 → 3.2×）
        biasK 类 → 温度计**偏置开尔文**（2.31 → 2.31 K）

    ⚠ factor 类必须除以基线。t_hf 的原始值在正常工况下只有 ~0.05，
    不除基线的话它永远落在 L0，噪声故障就成了"检出但定不了级"。
    """
    spec = CH_SPEC[channel]
    kind = spec["kind"]
    nominal = float(spec["nominal"])

    if kind == "loss":
        if not np.isfinite(value):
            return np.nan, spec["unit"]
        return float(1.0 - value), spec["unit"]

    if kind == "factor":
        b = baseline if (baseline is not None and np.isfinite(baseline) and baseline > 1e-9) \
            else nominal
        if not np.isfinite(value):
            return np.nan, spec["unit"]
        return float(value / b), spec["unit"]

    if kind == "biasK":
        if not np.isfinite(value) or dT is None or not np.isfinite(dT):
            return np.nan, spec["unit"]
        return float(abs(BIAS_K_COEF * value * dT)), spec["unit"]

    return np.nan, spec["unit"]


def severity_level(channel: str, amount: float, slope_per_h: float = 0.0) -> tuple[int, str, bool]:
    """按物理幅度定级，若正在快速恶化则自动上调一级。

    返回 (level, label, escalated)：
        level 0 = 未达门限（调用方通常会兜底成"注意（新发）"）
        1 / 2 / 3 = 🟡 注意 / 🟠 警告 / 🔴 紧急

    为什么"幅度只决定紧急程度、不决定报不报"：
        故障是渐进的（爬升期通常 45 min），首次能报警时幅度往往只有额定值的
        10%。如果要求"幅度达标才报"，第一次报警就什么都报不出来。所以
        **报不报由统计显著性决定，报多急由物理幅度决定**，两者分开。
    """
    spec = CH_SPEC[channel]
    levels = spec["levels"]
    if not np.isfinite(amount):
        return 0, "—", False

    lvl, name = 0, "—"
    for i, (cut, label) in enumerate(levels, start=1):
        if amount >= cut:
            lvl, name = i, label

    risen = False
    thr = SLOPE_ESCALATE.get(spec["kind"], np.inf)
    if 0 < lvl < len(levels) and np.isfinite(slope_per_h) and slope_per_h > thr:
        lvl += 1
        name = levels[lvl - 1][1]
        risen = True
    return lvl, name, risen


def format_magnitude(amount: float, unit: str, nominal: float | None = None) -> tuple[str, str]:
    """把 (数值, 单位) 排成人话。百分比按百分比写，其余按小数写。"""
    if not np.isfinite(amount):
        return "—", "—"
    if unit == "%":
        return f"{amount * 100:.1f}%", (f"{nominal * 100:.0f}%" if nominal is not None else "—")
    return f"{amount:.2f}{unit}", (f"{nominal:.1f}{unit}" if nominal is not None else "—")


# =============================================================================
# 3. 偏置系数重新拟合（可复现性：论文里那个 −0.9296 是怎么来的）
# =============================================================================

def refit_bias_coefficient(samples: Iterable[tuple[float, float, float]]) -> dict:
    """用带标签的偏置故障重新拟合 eta_gap → K 的系数。

    参数 samples 是 (eta_gap, dT, true_bias_K) 三元组序列。
    模型：b ≈ c · eta_gap · (T − Tj)，过原点最小二乘 c = Σxy / Σx²。

    推导（首阶）：
        T 有偏置 b 时，反解出的 eta_t ≈ eta_true·(T−b−Tj)/(T−Tj)
        ⇒ eta_gap = eta_t − eta_tj ≈ −eta_true·b/(T−Tj)
        ⇒ b ≈ −eta_gap·(T−Tj)/eta_tj，即 c 的理论值约 −1。
        实际的 c 偏离 −1 是因为反应项与进料项里也含 T，所以用数据拟合修正。
    """
    arr = np.asarray(list(samples), float)
    if arr.size == 0:
        return {"n": 0, "c": float("nan")}
    x = arr[:, 0] * arr[:, 1]
    y = arr[:, 2]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0:
        return {"n": 0, "c": float("nan")}
    c = float(np.dot(x, y) / np.dot(x, x))
    pred = c * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(len(x)),
        "c": c,
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "r": float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan"),
        "median_abs_err_K": float(np.median(np.abs(y - pred))),
        "max_abs_err_K": float(np.max(np.abs(y - pred))),
        "true_range_K": [float(y.min()), float(y.max())],
        "theory_c": -1.0,
        "formula": "b ≈ c · eta_gap · (T − Tj)，过原点最小二乘 c = Σxy/Σx²",
    }


def channel_report_row(channel: str) -> dict:
    """给报告用的通道说明行。"""
    spec = CH_SPEC[channel]
    cuts = " / ".join(f"{c}{spec['unit']}" if spec["kind"] != "loss" else f"{c:.0%}"
                      for c, _ in spec["levels"])
    return {
        "channel": channel,
        "part": spec["part"],
        "sensor": spec["sensor"],
        "kind": spec["kind"],
        "nominal": spec["nominal"],
        "unit": spec["unit"],
        "levels": cuts,
        "action": spec["action"],
    }


def channel_table() -> list[dict]:
    return [channel_report_row(c) for c in CHANNELS]
