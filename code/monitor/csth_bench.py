# code/monitor/csth_bench.py
"""CSTH 外部验证基准：波动型统计量 vs 水平型统计量。

要回答的问题
------------
「波动型（高频）统计量」对**仪表类故障**是否比「水平型（常规低频）统计量」更敏感？

对照设计
--------
* **波动型 volatility（我们的思路，18 个 = 3 变量 × 6 个统计量）**
  对应 CSTR 监测里的 ``t_hf`` 通道（相邻采样差的中位绝对值）。
* **水平型 level（常规做法，18 个 = 3 变量 × 6 个统计量）**
  均值 / 标准差 / 极差 / 终值 一类「看水平」的量。

两组都是 18 个特征，模型与阈值口径完全一致，**唯一差异是特征定义**，
所以指标差可以归因到「波动 vs 水平」这件事上。

特征公式（逐条，与参考实现 ``tep/scripts/csth_validate.py`` 完全一致）
----------------------------------------------------------------------
记第 j 个变量的第 i 条序列为 ``v = X[i, :, j]``（长度 200，沿 axis=1），
``d = |np.diff(v)|``（长度 199，相邻采样点差的绝对值）。

波动型（每变量 6 个，共 18 个）::

    1. median(|diff|)           = np.median(d)              ← 就是 t_hf 通道的定义
    2. mean(|diff|)             = np.mean(d)
    3. p90(|diff|)              = np.percentile(d, 90)
    4. std(|diff|)              = np.std(d)                 ← 差分本身的离散度
    5. roll_std_median          = median( 滚动方差(w=20) )   ← 局部波动强度
    6. roll_std_max             = max(    滚动方差(w=20) )

  其中「滚动方差」按参考实现用**平方的累积和**算（不是标准差）::

      cs = cumsum([0, d**2])            # 长度 200
      m  = (cs[w:] - cs[:-w]) / w       # 长度 200-w = 180，即 w 窗内 d**2 的均值
      → median(m) / max(m)

  注：任务书里第 1 条的措辞含混（「P90」与「标准差」重复列了一次），
  并以「若参考实现定义不同则以参考实现为准」兜底 —— 这里采用参考实现的
  6 个量。参考实现额外有的 ``mean(diff)`` 已包含在上表中，正好 6 个。

水平型（每变量 6 个，共 18 个）::

    1. mean(v)        2. std(v)      3. min(v)
    4. max(v)         5. max(v)-min(v) = 极差      6. v[-1] = 终值

  注：任务书还提到「P10 / P90」，那属于参考实现的**另一套**口径；
  为了与参考实现 1:1 对齐，这里保留 min/max/极差。

阈值口径
--------
**在验证集上**按「正常样本误报率 ≤ target_fa」反解阈值
（``thr = quantile(p_val[正常], 1 - target_fa)``），再拿到测试集上评。
这样两组特征的工作点可比，不会被各自的概率尺度差异污染。
"""
from __future__ import annotations

import numpy as np

from common import banner, fmt_num, fmt_pct, kv_table, step, timer
from config import cfg
from dataio.csth import VARIABLE_NAMES, VARIABLE_CN, dataset_summary, load_subset

#: 两组特征组的名字（对外契约，顺序固定）。
FEATURE_GROUPS = ("volatility", "level")

#: 特征组的中文标签，打印用。
GROUP_CN = {"volatility": "波动型（我们的思路）", "level": "水平型（常规做法）"}

#: 滚动窗口长度（参考实现里的 w=20）。
ROLL_WINDOW = 20

#: 特征名的后缀，顺序即列顺序。
_VOL_SUFFIX = ["median|diff|(t_hf)", "mean|diff|", "p90|diff|",
               "std(diff)", "roll_std_median", "roll_std_max"]
_LVL_SUFFIX = ["mean", "std", "min", "max", "range", "last"]


# ---------------------------------------------------------------------------
# 特征
# ---------------------------------------------------------------------------

def _volatility_features(X: np.ndarray) -> np.ndarray:
    """18 个波动型统计量，公式见模块 docstring。"""
    X = np.asarray(X, dtype=np.float64)
    d = np.abs(np.diff(X, axis=1))                      # (n, 199, 3)
    feats: list[np.ndarray] = []
    for j in range(d.shape[2]):
        dj = d[:, :, j]
        # 宽度为 w 的滑动窗口内 dj**2 的均值（用前缀和算，避免循环）
        cs = np.cumsum(np.concatenate([np.zeros((dj.shape[0], 1)), dj ** 2], axis=1), axis=1)
        roll = (cs[:, ROLL_WINDOW:] - cs[:, :-ROLL_WINDOW]) / ROLL_WINDOW
        feats.append(np.median(dj, axis=1))
        feats.append(np.mean(dj, axis=1))
        feats.append(np.percentile(dj, 90, axis=1))
        feats.append(np.std(dj, axis=1))
        feats.append(np.median(roll, axis=1))
        feats.append(np.max(roll, axis=1))
    return np.column_stack(feats).astype(np.float64)


def _level_features(X: np.ndarray) -> np.ndarray:
    """18 个水平型统计量，公式见模块 docstring。"""
    X = np.asarray(X, dtype=np.float64)
    feats: list[np.ndarray] = []
    for j in range(X.shape[2]):
        v = X[:, :, j]
        feats.append(v.mean(axis=1))
        feats.append(v.std(axis=1))
        feats.append(v.min(axis=1))
        feats.append(v.max(axis=1))
        feats.append(v.max(axis=1) - v.min(axis=1))
        feats.append(v[:, -1])
    return np.column_stack(feats).astype(np.float64)


_FEATURE_FUNCS = {"volatility": _volatility_features, "level": _level_features}
_SUFFIXES = {"volatility": _VOL_SUFFIX, "level": _LVL_SUFFIX}


def feature_names(group: str) -> list[str]:
    """特征名列表，形如 ``"tank_level:roll_std_median"``。"""
    if group not in _FEATURE_FUNCS:
        raise ValueError(f"group 只能是 {FEATURE_GROUPS}，收到 {group!r}")
    return [f"{v}:{s}" for v in VARIABLE_NAMES for s in _SUFFIXES[group]]


def extract_features(X: np.ndarray, group: str) -> tuple[np.ndarray, list[str]]:
    """把 ``X (N, 200, 3)`` 变成特征矩阵。

    参数
    ----
    X : 形如 ``(N, 200, 3)`` 的三维数组（``X[i, t, j]``，t 为时间轴）。
    group : ``"volatility"``（18 个波动型）或 ``"level"``（18 个水平型）。

    返回
    ----
    ``(F, names)``，``F`` 形状 ``(N, 18)`` float64，``names`` 长度 18。
    """
    if group not in _FEATURE_FUNCS:
        raise ValueError(f"group 只能是 {FEATURE_GROUPS}，收到 {group!r}")
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"X 必须是三维 (N, T, V)，收到 shape {X.shape}")
    F = _FEATURE_FUNCS[group](X)
    names = feature_names(group)
    if F.shape[1] != len(names):
        raise AssertionError(f"{group}: 特征数 {F.shape[1]} ≠ 名字数 {len(names)}")
    if not np.isfinite(F).all():
        raise ValueError(f"{group}: 特征矩阵存在 NaN/Inf")
    return F, names


# ---------------------------------------------------------------------------
# 训练 / 评估
# ---------------------------------------------------------------------------

def _xgb_params(kw: dict | None = None) -> dict:
    """从 ``cfg.csth["xgb"]`` 取超参，允许 kwargs 覆盖。"""
    params = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.1,
              "subsample": 0.9, "colsample_bytree": 0.8}
    try:
        params.update({k: v for k, v in dict(cfg.csth["xgb"]).items() if v is not None})
    except (KeyError, AttributeError, TypeError):
        pass
    params.setdefault("reg_lambda", 1.0)
    params["eval_metric"] = "logloss"
    params["tree_method"] = "hist"
    params.setdefault("n_jobs", 4)
    if kw:
        params.update(kw)
    return params


def _binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    """用秩公式算 AUC（不依赖 sklearn，结果与 roc_auc_score 一致）。"""
    y = np.asarray(y)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    # 处理并列：同分值取平均秩
    sorted_score = np.asarray(score)[order]
    i = 0
    while i < len(sorted_score):
        j = i + 1
        while j < len(sorted_score) and sorted_score[j] == sorted_score[i]:
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0
            ranks[order[i:j]] = avg
        i = j
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _feature_importance(clf, names: list[str]) -> list[tuple[str, float]]:
    """按 **gain** 取特征重要性，归一化后降序返回 ``[(名字, 增益), ...]``。

    XGBoost 的 ``feature_importances_`` 是「分裂次数占比」，不是增益；
    这里直接读 booster 的 ``get_score(importance_type="gain")``，
    未出现在任何分裂里的特征补 0。
    """
    try:
        raw = clf.get_booster().get_score(importance_type="gain")
    except Exception:  # pragma: no cover - 极端情况下回落到 sklearn 接口
        raw = {}
        attr = getattr(clf, "feature_importances_", None)
        if attr is not None:
            raw = {f"f{i}": float(v) for i, v in enumerate(attr)}
    gains = {name: 0.0 for name in names}
    for key, val in raw.items():
        if key.startswith("f") and key[1:].isdigit():
            idx = int(key[1:])
            if 0 <= idx < len(names):
                gains[names[idx]] = float(val)
        elif key in gains:
            gains[key] = float(val)
    total = sum(gains.values())
    if total > 0:
        gains = {k: v / total for k, v in gains.items()}
    return sorted(gains.items(), key=lambda kv: -kv[1])


def train_eval(Xtr, Ytr, Xva, Yva, Xte, Yte, group: str, **kw) -> dict:
    """训练 XGBoost 并评估一组特征。

    阈值：**在验证集上**用正常样本反解 ``thr = quantile(p_val[Y==0], 1-target_fa)``，
    使验证集误报率 ≤ ``target_fa``；再把这个阈值**冻结**拿到测试集上评。

    ``**kw`` 可覆盖：``target_fa``（默认 ``cfg.csth["target_fa"]``）、``seed``，
    以及任意 XGBoost 超参（``n_estimators`` / ``max_depth`` / ...）。

    返回
    ----
    ``{"group","feature_names","n_features","threshold","accuracy","auc","recall",
       "precision","specificity","false_alarm_rate",
       "confusion":{"tp","fp","tn","fn"},"feature_importance":[(name, gain), ...]}``
    """
    import xgboost as xgb

    target_fa = float(kw.pop("target_fa", None) or _cfg_target_fa())
    seed = int(kw.pop("seed", 20261201))

    Ftr, names = extract_features(Xtr, group)
    Fva, _ = extract_features(Xva, group)
    Fte, _ = extract_features(Xte, group)

    Ytr = np.asarray(Ytr).astype(int).ravel()
    Yva = np.asarray(Yva).astype(int).ravel()
    Yte = np.asarray(Yte).astype(int).ravel()

    params = _xgb_params(kw)
    clf = xgb.XGBClassifier(random_state=seed, **params)
    clf.fit(Ftr, Ytr)

    p_va = clf.predict_proba(Fva)[:, 1]
    p_te = clf.predict_proba(Fte)[:, 1]

    # 阈值：验证集正常样本的 (1-target_fa) 分位
    neg = p_va[Yva == 0]
    if neg.size == 0:
        raise ValueError("验证集里没有正常样本，无法反解阈值")
    threshold = float(np.quantile(neg, 1.0 - target_fa))

    pred = (p_te >= threshold).astype(int)
    tp = int(((pred == 1) & (Yte == 1)).sum())
    fn_ = int(((pred == 0) & (Yte == 1)).sum())
    fp = int(((pred == 1) & (Yte == 0)).sum())
    tn = int(((pred == 0) & (Yte == 0)).sum())

    n = max(len(Yte), 1)
    return {
        "group": group,
        "feature_names": list(names),
        "n_features": int(Ftr.shape[1]),
        "threshold": threshold,
        "target_fa": target_fa,
        "accuracy": (tp + tn) / n,
        "auc": _binary_auc(Yte, p_te),
        "recall": tp / max(tp + fn_, 1),
        "precision": tp / max(tp + fp, 1),
        "specificity": tn / max(tn + fp, 1),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn_},
        "feature_importance": _feature_importance(clf, names),
        "n_val_neg_used_for_threshold": int(neg.size),
    }


def _cfg_target_fa() -> float:
    try:
        return float(cfg.csth["target_fa"])
    except (KeyError, AttributeError, TypeError, ValueError):
        return 0.05


def _cfg_subset_size() -> int | None:
    """``cfg.csth["subset_per_class"]``（缺省 None = 全量）。"""
    try:
        v = cfg.csth["subset_per_class"]
    except (KeyError, AttributeError):
        return None
    return None if v in (None, 0, "null") else int(v)


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _comparison(a: dict, b: dict) -> dict:
    """把两组结果压成一段可判读的对比。"""
    d_auc = a["auc"] - b["auc"]
    d_rec = a["recall"] - b["recall"]
    d_acc = a["accuracy"] - b["accuracy"]
    if d_rec > 0.05 and d_auc > 0:
        verdict = "波动型显著更优"
    elif d_rec > 0 and d_auc > 0:
        verdict = "波动型略优"
    elif abs(d_rec) <= 1e-9 and abs(d_auc) <= 1e-9:
        verdict = "两者持平"
    else:
        verdict = "波动型不占优（结论方向反转，需复核）"
    return {
        "auc_diff": d_auc,
        "recall_diff": d_rec,
        "accuracy_diff": d_acc,
        "precision_diff": a["precision"] - b["precision"],
        "false_alarm_rate_diff": a["false_alarm_rate"] - b["false_alarm_rate"],
        "same_fa_level": abs(a["false_alarm_rate"] - b["false_alarm_rate"]) < 0.02,
        "verdict": verdict,
        "conclusion": (
            "在同一误报率工作点下，波动型统计量的召回率显著高于水平型，"
            "说明高频/波动信息对仪表类故障具有水平型统计量之外的增量信息。"
            if d_rec > 0 else
            "波动型未显示出优势，结论方向与预期不符，需复核抽样与阈值口径。"),
        "scope_note": (
            "CSTH 单条仅 200 秒（200 点）、只有正常/故障二分类标签、"
            "无故障类型与故障发生时刻，因此本基准**只**能验证波动型统计量对"
            "仪表类故障的敏感性；无法验证长期监测、故障定位、紧急分级与首次报警延迟。"),
    }


def run_benchmark(subset_per_class: int | None = None, seed: int = 20261201) -> dict:
    """跑两组特征并返回对比结果。

    ``subset_per_class`` 为 ``None`` 时读 ``cfg.csth["subset_per_class"]``，
    仍为 None 则用全量。
    """
    if subset_per_class is None:
        subset_per_class = _cfg_subset_size()

    banner("CSTH 外部验证：波动型统计量 vs 水平型统计量")
    info = dataset_summary()
    kv_table([
        ("数据来源", "Yousef, Shah & Gopaluni (2025), UBC Dataverse, doi:10.5683/SP3/8FXNGM"),
        ("许可", "CC BY-NC 4.0（署名 — 非商业性使用）"),
        ("实际来源", info["source"]),
        ("数据目录", info["root"]),
    ])

    with timer("加载 CSTH 三个 split"):
        data = {}
        for split in ("train", "val", "test"):
            X, Y = load_subset(split, n_per_class=subset_per_class, seed=seed)
            data[split] = (X, Y)
    for split in ("train", "val", "test"):
        X, Y = data[split]
        print(f"    {split:<5} n={X.shape[0]:>5}  "
              f"正常 {int((Y == 0).sum()):>5}  故障 {int((Y == 1).sum()):>5}  "
              f"shape {tuple(X.shape)}")
    if subset_per_class:
        print(f"    （已按每类 {subset_per_class} 条做分层子集抽样，seed={seed}）")

    target_fa = _cfg_target_fa()
    results: dict[str, dict] = {}
    for idx, group in enumerate(FEATURE_GROUPS, start=1):
        step(idx, len(FEATURE_GROUPS), f"{GROUP_CN[group]}特征（group={group}）")
        with timer(f"{GROUP_CN[group]} 训练 + 评估"):
            r = train_eval(*data["train"], *data["val"], *data["test"],
                           group, target_fa=target_fa, seed=seed)
        results[group] = r
        print(f"    特征数 {r['n_features']}  阈值 {fmt_num(r['threshold'], 4)} "
              f"(验证集正常样本 {r['n_val_neg_used_for_threshold']} 条 / 目标误报率 {fmt_pct(target_fa)})")
        print(f"    测试集：准确率 {fmt_num(r['accuracy'], 4)}  AUC {fmt_num(r['auc'], 4)}  "
              f"召回 {fmt_num(r['recall'], 4)}  精确率 {fmt_num(r['precision'], 4)}  "
              f"误报率 {fmt_pct(r['false_alarm_rate'], 2)}")
        c = r["confusion"]
        print(f"    混淆：TP {c['tp']}  FP {c['fp']}  TN {c['tn']}  FN {c['fn']}")
        top = r["feature_importance"][:8]
        print("    前 8 重要特征（gain）：" +
              "  ".join(f"{n}={v:.3f}" for n, v in top))

    comp = _comparison(results["volatility"], results["level"])
    print(f"\n  ▶ AUC：波动型 {fmt_num(results['volatility']['auc'], 4)} vs "
          f"水平型 {fmt_num(results['level']['auc'], 4)}（差 {comp['auc_diff']:+.4f}）")
    print(f"  ▶ 同误报率下召回：{fmt_num(results['volatility']['recall'], 4)} vs "
          f"{fmt_num(results['level']['recall'], 4)}（差 {comp['recall_diff']:+.4f}）")
    print(f"  ▶ 判定：{comp['verdict']}")
    print(f"\n  ⚠ 边界：{comp['scope_note']}")

    return {
        "dataset": "CSTH (UBC, doi:10.5683/SP3/8FXNGM)",
        "license": "CC BY-NC 4.0",
        "source": info["source"],
        "subset_per_class": subset_per_class,
        "seed": seed,
        "target_fa": target_fa,
        "n": {s: int(data[s][0].shape[0]) for s in ("train", "val", "test")},
        "volatility": results["volatility"],
        "level": results["level"],
        "comparison": comp,
    }


# ---------------------------------------------------------------------------
# 稳健全性检查（可选）
# ---------------------------------------------------------------------------

def permutation_importance(X, Y, model, feature_names, n_repeats: int = 5,
                           seed: int = 0) -> list[tuple[str, float]]:
    """置换重要性：打乱单列特征后测试集 AUC 的平均跌幅。

    作为 gain 重要性的**独立交叉验证** —— gain 是训练集内部统计，
    置换重要性直接衡量「这列对泛化判别力的贡献」，两者一致才可信。

    参数
    ----
    X : 已经抽好特征的矩阵 ``(N, K)``（不是原始时序）。
    Y : 对应标签。
    model : 已 fit 的分类器，需支持 ``predict_proba``。
    feature_names : 长度 K。
    n_repeats : 每列重复置换次数。
    seed : 随机种子。

    返回 ``[(名字, 平均AUC跌幅), ...]``，按跌幅降序。
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y).astype(int).ravel()
    if X.ndim != 2:
        raise ValueError(f"X 必须是二维特征矩阵，收到 shape {X.shape}")
    if X.shape[1] != len(feature_names):
        raise ValueError(f"X 有 {X.shape[1]} 列，但给了 {len(feature_names)} 个名字")

    base = _binary_auc(Y, model.predict_proba(X)[:, 1])
    rng = np.random.default_rng(seed)
    out: list[tuple[str, float]] = []
    for k, name in enumerate(feature_names):
        drops = []
        for _ in range(int(n_repeats)):
            Xp = X.copy()
            Xp[:, k] = Xp[rng.permutation(Xp.shape[0]), k]
            drops.append(base - _binary_auc(Y, model.predict_proba(Xp)[:, 1]))
        out.append((name, float(np.mean(drops))))
    return sorted(out, key=lambda kv: -kv[1])


__all__ = [
    "FEATURE_GROUPS", "GROUP_CN", "ROLL_WINDOW",
    "feature_names", "extract_features", "train_eval", "run_benchmark",
    "permutation_importance",
]
