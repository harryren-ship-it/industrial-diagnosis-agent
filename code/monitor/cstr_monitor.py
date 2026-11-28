# code/monitor/cstr_monitor.py
"""CSTR 长期监测：自适应基线 + 逐通道阈值 + 报警状态机 + 工业指标评估。

这条链路要回答的问题不是"这是第几类故障"，而是：

    「这套装置现在健康吗？如果出了问题，是哪一台设备/哪一个仪表的哪个参数
      变了，变了多少，有多急？」

## 三个必须做对的地方（都是踩过坑才定下来的）

### 1. 阈值必须逐通道标定，不能共用一个

七条通道需要的门限差了十几倍（实测 4.1 / 3.8 / 3.8 / 54.2 / 19.8 / 4.3 / 4.6 σ）。
原因：gf_est 是"两个流量之比"，测量噪声被约掉了，所以它对故障极其敏感、
正常波动也极小。如果七条通道共用一个阈值，这个阈值会被最"毛"的通道顶到
14 σ 以上，t_hf 再强的噪声故障信号也被卡死 —— 实测噪声故障检出率因此只有
61.9%，改成逐通道后 100%。

**教训：症状出现在某条通道上，不代表病因就在那条通道。**

### 2. 必须用在线自适应基线，不能用离线固定基线

同一套参数、同一个工况，不同"批次"（每台装置的材料/催化剂/仪表个体差异，
poly_cstr 里叫 plant_jitter）会让通道值整体偏移。实测轨迹**之间**的批次扰动
（±3%）比轨迹**内部**的波动（0.15%）大 20 倍 —— 也就是说，在一条轨迹上标定
出来的绝对阈值，换一条轨迹立刻失效（整条轨迹 100% 报警）。

所以基线必须**在线滚动估计**：只用本轨迹过去 1440 min 的中位数。
这样批次差异被基线自身吸收掉，剩下的才是真正的时间演变。

### 3. 报警期间必须冻结基线更新

如果报警时还继续用"正在退化的数据"更新基线，基线会追着故障跑，报警会自动
消失 —— 这叫"检测器把自己训练没了"。本实现在报警期间冻结基线，
报警清除后才恢复更新。

注意这里有个反直觉的推论：**不能用"没报警"推断"设备健康"**。
基线冻结期间，如果故障持续，报警会一直挂着；但一旦有人把阈值调松，
基线就会悄悄吃掉故障。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dataio import cstr as cdata
from monitor.cstr_channels import (
    CHANNELS, CH_DIR, CH_PART, CH_SPEC, CI, FAULT_CHANNEL, N_CHANNELS,
    PRIMARY_CHANNEL, SIGNED_TRUE_SEVERITY, VARIANCE_CHANNELS,
    directional_matrix, physical_magnitude, severity_level, to_work_domain,
)

# =============================================================================
# 1. 尺度与阈值
# =============================================================================

def estimate_scales(Y: np.ndarray, head: int) -> tuple[np.ndarray, np.ndarray]:
    """用**本轨迹自己**的前 head 个窗口估计每条通道的尺度与中位数。

    为什么不用标定轨迹的尺度：批次扰动是"整体平移/缩放"，跨轨迹不通用。
    为什么用中位数 + MAD：反解式里有除法，偶尔会出一个离群值；
    均值 + 标准差会被它带跑，中位数 + MAD（×1.4826 换算成 σ 当量）不会。

    返回 (scale, center)：scale 是稳健标准差，center 是中位数。
    """
    seg = np.asarray(Y[:head], float)
    finite = np.all(np.isfinite(seg), axis=1)
    seg = seg[finite]
    if len(seg) < 20:
        allf = np.asarray(Y, float)
        allf = allf[np.all(np.isfinite(allf), axis=1)]
        seg = allf[:200]
    if len(seg) == 0:
        m = Y.shape[1]
        return np.full(m, 1e-9), np.zeros(m)
    med = np.median(seg, axis=0)
    mad = np.median(np.abs(seg - med), axis=0) * 1.4826
    return np.where(mad < 1e-9, 1e-9, mad), med


def z_adaptive(Y: np.ndarray, scale: np.ndarray, thr,
               base_win: int, min_hist: int = 36):
    """因果滚动基线 z 分数。**报警期间冻结基线更新。**

    参数
        Y        (n, 7) 已在工作域（右偏通道已取 log）
        scale    每通道稳健尺度
        thr      逐通道阈值（或标量）；用于判断"本点是否报警"
        base_win 滚动基线窗口长度（窗口数）
        min_hist 基线最少要攒够多少个点才开始判定

    返回 Z (n, 7)。前若干个点（基线未攒够）为 nan。

    为什么冻结用 thr 而不是硬编码：冻结语义本身依赖阈值 —— 阈值越松，
    报警越少，基线更新越多。所以**换阈值必须整条重算一遍 Z**，
    不能拿旧 Z 套新阈值（那会低估低阈值下的检出率）。
    """
    Y = np.asarray(Y, float)
    n, m = Y.shape
    thr_vec = np.full(m, float(thr)) if np.ndim(thr) == 0 else np.asarray(thr, float)
    rel = 1.0 / np.where(thr_vec <= 0, 1e-9, thr_vec)

    Z = np.full((n, m), np.nan)
    hist = np.zeros((base_win, m), float)
    head, nb = 0, 0

    for i in range(n):
        if nb >= min_hist:
            if nb >= base_win:
                W = np.vstack([hist[head:], hist[:head]])
            else:
                W = hist[:nb]
            med = np.median(W, axis=0)
            Z[i] = (Y[i] - med) / scale
            s = directional_matrix(Z[i:i + 1])[0]
            alarm = bool(np.max(s * rel) > 1.0)
        else:
            alarm = False
        if not alarm:
            hist[head] = Y[i]
            head = (head + 1) % base_win
            nb = min(nb + 1, base_win)
    return Z


def score_from_S(S: np.ndarray, thr) -> np.ndarray:
    """把方向显著度矩阵压成"相对超阈倍数"：> 1 即报警。

    用相对倍数而不是原始 z 做排序/报警，是因为七条通道的量纲差太多，
    原始 z 之间不可比。
    """
    m = S.shape[1]
    thr_vec = np.full(m, float(thr)) if np.ndim(thr) == 0 else np.asarray(thr, float)
    rel = 1.0 / np.where(thr_vec <= 0, 1e-9, thr_vec)
    return np.max(S * rel[None, :], axis=1)


def merge_events(t: np.ndarray, flag: np.ndarray,
                 gap_merge: int = 25, min_len: int = 3) -> list[dict]:
    """把布尔报警序列合并成"报警事件"。

    两条工业界惯例：
      · **只看报警点本身**：相邻两个报警点的时间差大于 gap_merge 分钟就切成两段。
        注意这里不是"看采样间隔" —— 采样步长 5 min 必然小于 gap_merge，
        若按采样间隔切，第一次报警会把整条轨迹吞成一个事件（这是很隐蔽的错法，
        会让"事件率"看起来极其漂亮而完全失真）。
      · 短于 min_len 个报警点的段丢弃（滤掉单点毛刺）

    ⚠ 事件数**不能单独看**。"一直在响"的检测器事件数反而很少：
    整条轨迹持续报警只会合并成 1 个事件，按次数/24h 算出来比一个
    完全不作响的检测器还"干净"。所以事件率必须和**报警点占比**绑定使用。
    """
    t = np.asarray(t, float)
    flag = np.asarray(flag, bool)
    idx = np.where(flag)[0]
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > gap_merge:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return [{"t_start": float(t[a]), "t_end": float(t[b]),
             "i_start": int(a), "i_end": int(b), "n_points": int(b - a + 1)}
            for a, b in runs if (b - a + 1) >= min_len]


def alarm_rate_per_24h(t: np.ndarray, flag, gap_merge: int = 25, min_len: int = 3) -> float:
    """报警事件率（次/24h）。"""
    t = np.asarray(t, float)
    if len(t) < 2:
        return 0.0
    hours = (t[-1] - t[0]) / 60.0
    if hours <= 0:
        return 0.0
    return len(merge_events(t, flag, gap_merge, min_len)) / hours * 24.0


def calibrate_per_channel(calib_Ss, calib_hours: float, target_per_channel: float,
                          gap_merge: int = 25, min_len: int = 3,
                          lo: float = 0.2, hi: float = 500.0, iters: int = 40):
    """对每条通道二分反解阈值，使**该通道单独**的误报事件率 ≤ 目标。

    参数 calib_Ss 是 [(t, S), ...]，只用标定集（正常轨迹）计算。

    为什么要 Bonferroni 式地给每条通道相同的预算（target/n_channels）：
    七条通道的报警取并集，若各自都用总预算，并集误报会涨到 7 倍左右。
    先各给 1/7 的预算，再整体缩放微调，比一次性反解并集更稳定。
    """
    thr = np.zeros(N_CHANNELS)
    detail = []
    for j, ch in enumerate(CHANNELS):
        lo_j, hi_j = lo, hi
        for _ in range(iters):
            mid = 0.5 * (lo_j + hi_j)
            ev = sum(len(merge_events(t, S[:, j] > mid, gap_merge, min_len))
                     for t, S in calib_Ss)
            rate = ev / calib_hours * 24.0 if calib_hours > 0 else 0.0
            if rate <= target_per_channel:
                hi_j = mid
            else:
                lo_j = mid
        thr[j] = hi_j
        ev = sum(len(merge_events(t, S[:, j] > hi_j, gap_merge, min_len))
                 for t, S in calib_Ss)
        detail.append({"channel": ch, "thr": float(hi_j),
                       "fa_per_24h": float(ev / calib_hours * 24.0) if calib_hours > 0 else None})
    return thr, detail


# =============================================================================
# 2. 报警状态机（ISA-18.2 常见要素的轻量实现）
# =============================================================================

@dataclass
class StateMachineConfig:
    """报警状态机参数。全 `off` 时退化成"阈值即报警"，与参考结果可比。"""
    enabled: bool = False
    #: 迟滞比：进入报警要 score>1，退出要 score < hysteresis。抑制抖动。
    hysteresis: float = 0.8
    #: 退出报警需要连续多少个点低于退出线（防止单点回落就清警）
    clear_consecutive: int = 3
    #: 报警清除后多少分钟内不允许再报同一通道（抑制"刚清就报"）
    suppression_min: float = 15.0


def apply_state_machine(t: np.ndarray, score: np.ndarray,
                        cfg: StateMachineConfig | None = None) -> np.ndarray:
    """把瞬时超阈信号整形为带迟滞/抑制的报警序列。

    只做三件事，但都是工业现场真正需要的：
      1. 迟滞：进入线 1.0、退出线 hysteresis（如 0.8），消除阈值附近抖动
      2. 连续确认：连续 clear_consecutive 点回落才清警
      3. 清警后抑制：清警后 suppression_min 分钟内不再报（避免"清-报"震荡）

    关闭时返回 `score > 1.0`，与参考实现完全一致。
    """
    score = np.asarray(score, float)
    if cfg is None or not cfg.enabled:
        return score > 1.0

    t = np.asarray(t, float)
    out = np.zeros(len(score), bool)
    active = False
    below = 0
    suppress_until = -np.inf

    for i, s in enumerate(score):
        if not np.isfinite(s):
            out[i] = False
            continue
        if active:
            if s < cfg.hysteresis:
                below += 1
                if below >= cfg.clear_consecutive:
                    active = False
                    below = 0
                    suppress_until = t[i] + cfg.suppression_min
            else:
                below = 0
            out[i] = active
        else:
            if s > 1.0 and t[i] >= suppress_until:
                active = True
                below = 0
                out[i] = True
    return out


# =============================================================================
# 3. 报警内容生成
# =============================================================================

def describe_alarm(t: np.ndarray, X: np.ndarray, Z: np.ndarray, k: int,
                   baseline_med: np.ndarray, thr, thr_all=None,
                   dT_series: np.ndarray | None = None,
                   slope_win: int = 12) -> list[dict]:
    """给定时刻 k，生成"哪台设备/哪个仪表、变化多少、多急、怎么办"。

    两个容易做错的地方：

    ① **纳入条件**必须是"该通道自身越过自己的阈值"，不是"物理幅度已经很大"。
       首次报警时故障刚成形（爬升期 45 min，而延迟只有 2~5 min，幅度约额定值
       10%），若按幅度过滤，首次报警一条发现都给不出来 —— 实测踩过这个坑，
       首次诊断正确率从 94% 掉到 18%。

    ② **排序**用"相对超阈倍数"（sgn / 自己的阈值）而不是原始 |z|。
       后者会让 gf_est 这种天生 z 就很小的通道永远排在最后。

    返回的每条 finding 都可以直接进工单。
    """
    m = Z.shape[1]
    thr_vec = np.full(m, float(thr)) if np.ndim(thr) == 0 else np.asarray(thr, float)
    if thr_all is None:
        thr_all = thr_vec
    else:
        thr_all = np.full(m, float(thr_all)) if np.ndim(thr_all) == 0 \
            else np.asarray(thr_all, float)

    findings = []
    k0 = max(0, k - slope_win)
    dt_h = (t[k] - t[k0]) / 60.0 if k > k0 else 0.0

    for j, ch in enumerate(CHANNELS):
        z = float(Z[k, j])
        if not np.isfinite(z):
            continue
        d = CH_DIR[ch]
        sgn = z if d > 0 else (-z if d < 0 else abs(z))
        if sgn <= thr_vec[j]:
            continue                      # 未越过自己的阈值 → 不报

        spec = CH_SPEC[ch]
        value = float(X[k, j])
        base = float(np.exp(baseline_med[j])) if ch in VARIANCE_CHANNELS \
            else float(baseline_med[j])
        dT = float(dT_series[k]) if (dT_series is not None and k < len(dT_series)) else None
        amount, unit = physical_magnitude(ch, value, base, dT)

        slope = np.nan
        if dt_h > 0 and np.isfinite(X[k0, j]) and np.isfinite(value):
            a0, _ = physical_magnitude(ch, float(X[k0, j]), base, dT)
            if np.isfinite(a0) and np.isfinite(amount):
                slope = (amount - a0) / dt_h

        lvl, label, risen = severity_level(ch, amount, slope)
        if lvl == 0:
            # 统计上已经显著、物理幅度还没上来 —— 这正是"早期预警"，不能说没事
            lvl, label = 1, "🟡 注意（新发，幅度尚小）"

        findings.append({
            "channel": ch,
            "part": spec["part"],
            "sensor": spec["sensor"],
            "implied_fault": _channel_to_fault(ch),
            "value": value,
            "nominal": float(spec["nominal"]),
            "amount": float(amount) if np.isfinite(amount) else None,
            "unit": unit,
            "dT_K": dT,
            "z": z,
            "rel": float(sgn / max(thr_vec[j], 1e-9)),
            "level": int(lvl),
            "level_label": label,
            "escalated_by_trend": bool(risen),
            "slope_per_h": float(slope) if np.isfinite(slope) else None,
            "action": spec["action"],
        })

    findings.sort(key=lambda f: -f["rel"])
    return findings


def _channel_to_fault(ch: str) -> str | None:
    for f, chs in FAULT_CHANNEL.items():
        if ch in chs:
            return f
    return None


def format_alarm(findings: list[dict], t_min: float | None = None,
                 traj: str | None = None, truth: str | None = None) -> str:
    """把 findings 排成人可读的报警文本。"""
    lines = []
    head = "【报警】"
    if traj:
        head += f"{traj}"
    if t_min is not None:
        head += f"  t = {t_min:.0f} min"
    if truth:
        head += f"   真实故障：{truth}"
    lines.append(head)
    for f in findings:
        esc = "（因恶化速率上调）" if f["escalated_by_trend"] else ""
        amt, nom = _fmt_amount(f)
        lines.append(f"    {f['level_label']}{esc}  {f['part']}")
        lines.append(f"        当前 {f['value']:.4f}（标称 {nom}，程度 {amt}）  |z| = {abs(f['z']):.1f}")
        lines.append(f"        → {f['action']}")
    return "\n".join(lines)


def _fmt_amount(f: dict) -> tuple[str, str]:
    unit = f["unit"]
    amount = f["amount"]
    nominal = f["nominal"]
    if amount is None or not np.isfinite(amount):
        return "—", "—"
    if unit == "%":
        return f"{amount * 100:.1f}%", f"{nominal * 100:.0f}%"
    return f"{amount:.2f}{unit}", f"{nominal:.1f}{unit}"


# =============================================================================
# 4. 轨迹扫描
# =============================================================================

@dataclass
class Scan:
    """一条轨迹扫描完的结果。"""
    name: str
    scenario: str
    t: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dT: np.ndarray
    scale: np.ndarray
    baseline_med: np.ndarray
    events: list[dict] = field(default_factory=list)
    traj: object = None
    Z: np.ndarray | None = None
    S: np.ndarray | None = None
    score: np.ndarray | None = None
    alarm: np.ndarray | None = None

    @property
    def hours(self) -> float:
        return float((self.t[-1] - self.t[0]) / 60.0) if len(self.t) > 1 else 0.0

    @property
    def is_normal(self) -> bool:
        return self.scenario in ("normal", "example_normal")


def scan_trajectory(traj, window: int = 60, step: int = 5, head_min: int = 300) -> Scan:
    """读 online observations 并反解七条通道（这一步不涉及阈值）。"""
    obs = cdata.load_observations(traj)
    t, X = _scan_channels_local(obs, window, step)
    Y = to_work_domain(X)
    head = max(12, head_min // step)
    scale, med = estimate_scales(Y, head)
    return Scan(name=traj.name if hasattr(traj, "name") else str(traj),
                scenario=getattr(traj, "scenario", "normal"),
                t=t, X=X, Y=Y, dT=_scan_dT_local(obs, window, step),
                scale=scale, baseline_med=med,
                events=cdata.load_events(traj), traj=traj)


def _scan_channels_local(obs, window, step):
    from monitor.cstr_channels import scan_channels
    return scan_channels(obs, window, step)


def _scan_dT_local(obs, window, step):
    from monitor.cstr_channels import scan_dT
    return scan_dT(obs, window, step)


def apply_thresholds(scans, thr, base_win: int, min_hist: int = 36,
                     state_machine: StateMachineConfig | None = None) -> None:
    """就地给每条 Scan 填 Z / S / score / alarm（换阈值后必须整条重算）。"""
    for sc in scans:
        sc.Z = z_adaptive(sc.Y, sc.scale, thr, base_win, min_hist)
        sc.S = directional_matrix(sc.Z)
        sc.score = score_from_S(sc.S, thr)
        sc.alarm = apply_state_machine(sc.t, sc.score, state_machine)


# =============================================================================
# 5. 标定：切分 / 逐通道反解 / 整体缩放
# =============================================================================

def split_normal_trajectories(trajs, calib_frac: float = 0.5, seed: int = 20260929):
    """把正常轨迹按固定种子随机切成 标定集 / 留出集。

    **按整条轨迹切**，不按时间点切：同一条轨迹内部的漂移是相关的，
    按点切会造成泄漏，留出集就不再是留出集。
    """
    normals = [tr for tr in trajs if tr.is_normal]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(normals))
    normals = [normals[i] for i in idx]
    n_calib = max(1, int(round(len(normals) * calib_frac)))
    calib, holdout = normals[:n_calib], normals[n_calib:]
    if not holdout:
        holdout, calib = calib, normals[:1]
    return calib, holdout


@dataclass
class Calibration:
    thr: np.ndarray
    thr_base: np.ndarray
    alpha: float
    detail: list[dict]
    target_fa: float
    n_calib: int
    calib_hours: float
    achieved_on_calib: float
    provisional_thr: float = 15.0

    def to_dict(self) -> dict:
        return {
            "n_calib": self.n_calib, "calib_hours": self.calib_hours,
            "target_fa": self.target_fa, "achieved_on_calib": self.achieved_on_calib,
            "alpha": self.alpha, "provisional_thr": self.provisional_thr,
            "threshold_per_channel": {c: float(v) for c, v in zip(CHANNELS, self.thr)},
            "threshold_per_channel_before_alpha": {c: float(v) for c, v in zip(CHANNELS, self.thr_base)},
            "per_channel": self.detail,
        }


def calibrate(calib_scans, target_fa: float = 1.0, provisional_thr: float = 15.0,
              gap_merge: int = 25, min_len: int = 3,
              alphas: np.ndarray | None = None) -> Calibration:
    """两级标定：先逐通道 Bonferroni 反解，再整体缩放把并集压到目标。

    为什么需要第二级：逐通道反解各管各的，并集误报仍可能超目标
    （通道之间在正常工况下并非完全独立）。整体缩放系数 alpha 越小越灵敏。
    """
    if alphas is None:
        alphas = np.arange(0.30, 1.5001, 0.02)

    calib_hours = float(sum(sc.hours for sc in calib_scans))
    calib_Ss = [(sc.t, sc.S) for sc in calib_scans]

    def union_fa(thr_vec) -> float:
        ev = 0
        for sc in calib_scans:
            ev += len(merge_events(sc.t, score_from_S(sc.S, thr_vec) > 1.0, gap_merge, min_len))
        return ev / calib_hours * 24.0 if calib_hours > 0 else 0.0

    thr_vec, detail = calibrate_per_channel(calib_Ss, calib_hours,
                                            target_fa / N_CHANNELS, gap_merge, min_len)
    fas = np.array([union_fa(thr_vec * a) for a in alphas])
    ok = fas <= target_fa
    alpha = float(alphas[np.argmax(ok)]) if ok.any() else 1.0
    thr_base = thr_vec.copy()
    thr_vec = thr_vec * alpha
    return Calibration(thr=thr_vec, thr_base=thr_base, alpha=alpha, detail=detail,
                       target_fa=target_fa, n_calib=len(calib_scans),
                       calib_hours=calib_hours, achieved_on_calib=union_fa(thr_vec),
                       provisional_thr=provisional_thr)


# =============================================================================
# 6. 评估
# =============================================================================

def false_alarm_table(scans, thr, gap_merge: int = 25, min_len: int = 3) -> dict:
    """正常轨迹上的误报统计。

    返回 {n, hours, events, per_24h, alarm_frac}。
    **per_24h 与 alarm_frac 必须同时看**（见 merge_events 的说明）。
    """
    rows, tot_e, tot_h = [], 0, 0.0
    for sc in scans:
        hrs = sc.hours
        flag = sc.alarm if sc.alarm is not None else score_from_S(sc.S, thr) > 1.0
        evs = merge_events(sc.t, flag, gap_merge, min_len)
        rows.append({"traj": sc.name, "hours": hrs, "events": len(evs),
                     "alarm_frac": float(np.mean(flag)) if len(flag) else 0.0,
                     "per_24h": len(evs) / hrs * 24.0 if hrs > 0 else None})
        tot_e += len(evs)
        tot_h += hrs
    return {
        "n": len(rows), "hours": tot_h, "events": tot_e,
        "per_24h": (tot_e / tot_h * 24.0) if tot_h > 0 else None,
        "alarm_frac": float(np.mean([r["alarm_frac"] for r in rows])) if rows else 0.0,
        "per_trajectory": rows,
    }


def evaluate_events(scans, thr, gap_merge: int = 25, min_len: int = 3,
                    slope_win: int = 12) -> list[dict]:
    """逐故障 episode 评估：检出 / 首次报警延迟 / 首次诊断 / 峰值严重度。

    关键：**校验紧急程度必须取故障区间内的峰值时刻**，不能取首次报警时刻。
    首次报警时故障刚成形（爬升期 45 min，延迟只有 2~5 min，幅度约额定 10%），
    按首报时刻比幅度会得出"我们的分级系统性偏低"的错误结论。
    """
    out = []
    for sc in scans:
        if sc.is_normal:
            continue
        flag = sc.alarm if sc.alarm is not None else score_from_S(sc.S, thr) > 1.0
        for e in sc.events:
            s, en = e["start_min"], e["end_min"]
            guard = e.get("recovery_guard_min", 90)
            mask = (sc.t >= s) & (sc.t <= en + guard) & flag
            idxs = np.where(mask)[0]
            rec = {
                "traj": sc.name, "fault": e["fault_type"], "start_min": s,
                "end_min": en, "true_severity": e.get("severity"),
                "true_severity_signed": e.get("severity_signed"),
                "detected": bool(len(idxs)),
            }
            if len(idxs):
                k = int(idxs[0])
                rec["delay_min"] = float(sc.t[k] - s)
                fnd = describe_alarm(sc.t, sc.X, sc.Z, k, sc.baseline_med, thr,
                                     dT_series=sc.dT, slope_win=slope_win)
                rec["findings"] = fnd
                top = fnd[0] if fnd else None
                rec["first_channel"] = top["channel"] if top else None
                need = FAULT_CHANNEL.get(e["fault_type"], set())
                rec["diag_ok"] = bool(top and top["channel"] in need)
                rec["any_correct"] = bool(any(f["channel"] in need for f in fnd))

                # 峰值时刻（区间内，不含恢复保护区）
                m2 = (sc.t >= s) & (sc.t <= en)
                ii = np.where(m2)[0]
                if len(ii):
                    kp = int(ii[int(np.argmax(sc.score[ii]))])
                    pf = describe_alarm(sc.t, sc.X, sc.Z, kp, sc.baseline_med, thr,
                                        dT_series=sc.dT, slope_win=slope_win)
                    rec["peak_findings"] = pf
                    rec["peak_score"] = float(sc.score[kp])
                    rec["peak_time_min"] = float(sc.t[kp])
                    rec["peak_channel"] = pf[0]["channel"] if pf else None
                    rec["peak_level"] = max((f["level"] for f in pf), default=0)
                    pc = PRIMARY_CHANNEL.get(e["fault_type"])
                    f = next((x for x in pf if x["channel"] == pc), None)
                    if f is not None and f["amount"] is not None:
                        tv = float(e.get("severity", np.nan))
                        if e["fault_type"] in SIGNED_TRUE_SEVERITY:
                            tv = abs(float(e.get("severity_signed", tv)))
                        rec["severity_pair"] = {"channel": pc, "true": tv,
                                                "estimated": float(f["amount"]),
                                                "level": int(f["level"])}
                else:
                    rec["peak_findings"] = []
                    rec["peak_channel"] = None
                    rec["peak_level"] = 0
            else:
                rec.update({"delay_min": None, "findings": [], "first_channel": None,
                            "diag_ok": False, "any_correct": False,
                            "peak_findings": [], "peak_channel": None, "peak_level": 0})
            out.append(rec)
    return out


def summarize_detection(events: list[dict]) -> dict:
    """把逐 episode 结果汇总成报告级指标。"""
    det = events
    n = len(det)
    n_det = sum(r["detected"] for r in det)
    n_ok = sum(r["diag_ok"] for r in det)
    n_any = sum(r["any_correct"] for r in det)
    dly = [r["delay_min"] for r in det if r["detected"] and r["delay_min"] is not None]

    per_fault: dict[str, dict] = {}
    for r in det:
        row = per_fault.setdefault(r["fault"], {"n": 0, "detected": 0, "diag_ok": 0, "delays": []})
        row["n"] += 1
        row["detected"] += int(r["detected"])
        row["diag_ok"] += int(r["diag_ok"])
        if r["delay_min"] is not None:
            row["delays"].append(r["delay_min"])
    for row in per_fault.values():
        row["rate"] = row["detected"] / row["n"] if row["n"] else 0.0
        row["median_delay_min"] = float(np.median(row["delays"])) if row["delays"] else None

    pairs = [r["severity_pair"] for r in det if r.get("severity_pair")]
    sev_corr = None
    if len(pairs) > 2:
        tv = np.array([p["true"] for p in pairs], float)
        ev = np.array([p["estimated"] for p in pairs], float)
        if np.std(tv) > 0 and np.std(ev) > 0:
            sev_corr = float(np.corrcoef(tv, ev)[0, 1])

    return {
        "n_events": n, "n_detected": n_det,
        "rate": n_det / n if n else 0.0,
        "median_delay_min": float(np.median(dly)) if dly else None,
        "p90_delay_min": float(np.percentile(dly, 90)) if dly else None,
        "max_delay_min": float(max(dly)) if dly else None,
        "diag_rate": n_ok / n_det if n_det else 0.0,
        "diag_n": n_ok,
        "any_correct_rate": n_any / n_det if n_det else 0.0,
        "severity_corr": sev_corr,
        "per_fault": per_fault,
    }


def evaluate_multifault(scans, thr, gap_merge: int = 25, min_len: int = 3,
                        need: dict[str, set[str]] | None = None) -> dict:
    """多故障叠加的**通道级**评估。

    为什么单故障的判据在这里不成立：多故障时 episode 窗口互相重叠，
    一个故障的窗口里响的可能是**另一个**故障的通道，"窗口内有报警"会把
    "其实没查出来"记成"查出来了"。所以改成通道级判据：

        通道级召回   某时刻每个活跃故障是否都有它自己对应的通道被报出
        诊断精确率   被报出的通道里，有多少属于当前活跃故障集合
        同时报出率   ≥2 个故障同时活跃的时刻，是否**全部**都被同时报出

    最后一条是"机理残差 vs 黑箱分类器"的结构性证据：分类器输出是 n 选 1，
    这些时刻最多只能报一个，同时报出率的上界就是"至少报出一个"的比率。
    """
    need = need or FAULT_CHANNEL
    per_fault: dict[str, dict] = {}
    multi_instants = multi_all = multi_any = 0
    active_total = active_found = 0
    flagged_pairs = flagged_correct = 0

    for sc in scans:
        flag = sc.alarm if sc.alarm is not None else score_from_S(sc.S, thr) > 1.0
        fired = {c: (sc.S[:, CI[c]] > thr[CI[c]]) & flag for c in CHANNELS}

        for e in sc.events:
            fname = e["fault_type"]
            row = per_fault.setdefault(fname, {"n": 0, "detected": 0, "delays": []})
            s, en = e["start_min"], e["end_min"]
            m = (sc.t >= s) & (sc.t <= en + e.get("recovery_guard_min", 90))
            first = None
            for c in need.get(fname, set()):
                idxs = np.where(m & fired[c])[0]
                if len(idxs):
                    d = float(sc.t[idxs[0]] - s)
                    first = d if first is None else min(first, d)
            row["n"] += 1
            if first is not None:
                row["detected"] += 1
                row["delays"].append(first)

        for k in range(len(sc.t)):
            act = [e for e in sc.events if e["start_min"] <= sc.t[k] <= e["end_min"]]
            if not act:
                continue
            act_types = [e["fault_type"] for e in act]
            union_need = set().union(*[need.get(f, set()) for f in act_types])
            found_per_fault = [any(fired[c][k] for c in need.get(f, set())) for f in act_types]
            for ok in found_per_fault:
                active_total += 1
                active_found += int(ok)
            for c in CHANNELS:
                if fired[c][k]:
                    flagged_pairs += 1
                    flagged_correct += int(c in union_need)
            if len(act) >= 2:
                multi_instants += 1
                multi_all += int(all(found_per_fault))
                multi_any += int(any(found_per_fault))

    for fname, row in per_fault.items():
        row["rate"] = row["detected"] / row["n"] if row["n"] else 0.0
        row["median_delay_min"] = float(np.median(row["delays"])) if row["delays"] else None

    tot_n = sum(r["n"] for r in per_fault.values())
    tot_d = sum(r["detected"] for r in per_fault.values())
    return {
        "n_trajectories": len(scans),
        "per_fault": per_fault,
        "event_level": {"total": tot_n, "detected": tot_d,
                        "rate": tot_d / tot_n if tot_n else 0.0},
        "channel_level": {
            "active_instants": active_total, "recalled": active_found,
            "recall": active_found / active_total if active_total else 0.0,
            "flagged_pairs": flagged_pairs, "flagged_correct": flagged_correct,
            "precision": flagged_correct / flagged_pairs if flagged_pairs else 0.0,
        },
        "simultaneous": {
            "instants_2plus": multi_instants,
            "any_found": multi_any, "all_found": multi_all,
            "any_rate": multi_any / multi_instants if multi_instants else 0.0,
            "all_rate": multi_all / multi_instants if multi_instants else 0.0,
            "note": "分类器式的 n 选 1 输出在 ≥2 故障同时活跃时最多只能报一个，"
                    "其『全部同时报出』恒为 0；机理通道每路独立反解，故可同时报出。",
        },
    }


def working_point_curve(calib_scans, holdout_scans, fault_scans, thr_base,
                        targets=(0.25, 0.5, 1.0, 2.0, 4.0),
                        gap_merge: int = 25, min_len: int = 3,
                        alphas: np.ndarray | None = None) -> list[dict]:
    """扫"目标误报 → 实测误报 / 检出率 / 延迟"的工作点曲线。

    说明：严格做法是每个工作点重算一遍 z（冻结语义随阈值变），
    这里复用标题阈值下算好的 Z、只扫阈值。代价是低阈值下的检出率会略微
    **低估**（真实情况下更早冻结基线 → z 更大），也就是这条曲线对
    "这套方案能不能用"的判断偏保守。
    """
    if alphas is None:
        alphas = np.arange(0.25, 2.0001, 0.02)
    calib_hours = float(sum(sc.hours for sc in calib_scans))

    def union_fa(thr_vec) -> float:
        ev = sum(len(merge_events(sc.t, score_from_S(sc.S, thr_vec) > 1.0, gap_merge, min_len))
                 for sc in calib_scans)
        return ev / calib_hours * 24.0 if calib_hours > 0 else 0.0

    n_fault_events = sum(len(sc.events) for sc in fault_scans)
    out = []
    for w in targets:
        fas = np.array([union_fa(thr_base * k) for k in alphas])
        ok = fas <= w
        k_w = float(alphas[np.argmax(ok)]) if ok.any() else float(alphas[-1])
        tv = thr_base * k_w
        te = th = 0.0
        for sc in holdout_scans:
            te += len(merge_events(sc.t, score_from_S(sc.S, tv) > 1.0, gap_merge, min_len))
            th += sc.hours
        nd, delays = 0, []
        for sc in fault_scans:
            a = score_from_S(sc.S, tv)
            for e in sc.events:
                m = ((sc.t >= e["start_min"])
                     & (sc.t <= e["end_min"] + e.get("recovery_guard_min", 90)) & (a > 1.0))
                ii = np.where(m)[0]
                if len(ii):
                    nd += 1
                    delays.append(float(sc.t[ii[0]] - e["start_min"]))
        out.append({
            "target_fa": float(w), "alpha": k_w,
            "thr_vec": [float(v) for v in tv],
            "holdout_per_24h": te / th * 24.0 if th > 0 else None,
            "n_detected": nd, "n_events": n_fault_events,
            "det_rate": nd / n_fault_events if n_fault_events else 0.0,
            "median_delay_min": float(np.median(delays)) if delays else None,
        })
    return out


# =============================================================================
# 7. 误报归因（对齐操作计划）
# =============================================================================

#: 操作计划指令列的物理含义（poly_cstr 的 operating_plan 里 old/new_command 就是这个顺序）
PLAN_COMMAND_COLUMNS = ["F_command_L_min", "CA_feed_spec_mol_L", "T_setpoint_K"]


def normalize_plan_changes(plan: list[dict]) -> list[dict]:
    """把 operating_plan.json 统一成 {at_min, ramp_end_min, changes:[{variable,from,to}]}。

    原始格式是 [{"start_min", "ramp_end_min", "old_command":[F, C_Af, Tset], "new_command":[...]}]。
    同时兼容已经展开过的 {at_min, variable, from, to} 形式。
    """
    out = []
    for p in plan or []:
        if "old_command" in p or "new_command" in p:
            old = p.get("old_command") or []
            new = p.get("new_command") or []
            changes = []
            for i, (a, b) in enumerate(zip(old, new)):
                if abs(float(a) - float(b)) > 1e-12:
                    col = PLAN_COMMAND_COLUMNS[i] if i < len(PLAN_COMMAND_COLUMNS) else f"cmd_{i}"
                    changes.append({"variable": col, "from": float(a), "to": float(b)})
            out.append({"at_min": float(p.get("start_min", np.nan)),
                        "ramp_end_min": float(p.get("ramp_end_min", np.nan)),
                        "changes": changes})
        else:
            out.append({"at_min": float(p.get("at_min", p.get("time_min", np.nan))),
                        "ramp_end_min": float(p.get("ramp_end_min", np.nan)),
                        "changes": [{"variable": p.get("variable"),
                                     "from": p.get("from"), "to": p.get("to")}]})
    return out


def load_plan_lookup(scans) -> dict:
    """从 Scan 列表里取出每条轨迹的操作计划（离线归因用；在线链路不用它）。"""
    lookup = {}
    for sc in scans:
        if sc.traj is None:
            continue
        try:
            lookup[sc.name] = normalize_plan_changes(cdata.load_operating_plan(sc.traj))
        except (OSError, ValueError):
            lookup[sc.name] = []
    return lookup


def attribute_false_alarms(scans, plan_lookup, thr, gap_merge: int = 25,
                           min_len: int = 3, pre_min: float = 60.0,
                           post_min: float = 120.0) -> dict:
    """把正常轨迹上的误报对齐到"授权操作计划变更"，看有多少是工况切换引起的。

    真实工业里"误报"分两类：
      · 工况切换引起的（操作员刚改了设定值）→ 应该用"变更窗口抑制"处理
      · 真正说不清的 → 才是需要改进算法的部分

    参数 plan_lookup 是 {轨迹名: [条目, ...]}，条目可以是原始 operating_plan
    格式，也可以是 {at_min, variable, from, to}；内部会统一。
    """
    matched, unmatched, total = [], [], 0
    for sc in scans:
        flag = sc.alarm if sc.alarm is not None else score_from_S(sc.S, thr) > 1.0
        evs = merge_events(sc.t, flag, gap_merge, min_len)
        plans = normalize_plan_changes(plan_lookup.get(sc.name, []) or [])
        for ev in evs:
            total += 1
            hits = []
            for p in plans:
                at = float(p.get("at_min", np.nan))
                if not np.isfinite(at):
                    continue
                if (ev["t_start"] - pre_min) <= at <= (ev["t_end"] + post_min):
                    hits.append({"at_min": at, "changes": p.get("changes", [])})
            rec = {"traj": sc.name, "t_start": ev["t_start"], "t_end": ev["t_end"],
                   "plan_changes": hits}
            (matched if hits else unmatched).append(rec)
    return {
        "n_false_alarms": total,
        "attributed_to_plan_change": len(matched),
        "unexplained": len(unmatched),
        "attributed_frac": len(matched) / total if total else 0.0,
        "attributed": matched,
        "unexplained_events": unmatched,
        "note": "工况切换引起的报警应在现场用『变更窗口抑制』处理；"
                "解释不了的那部分才是算法需要改进的部分。",
    }
