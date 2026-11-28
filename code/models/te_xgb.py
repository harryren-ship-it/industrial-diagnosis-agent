# code/models/te_xgb.py
"""TE 多类故障诊断的模型层：训练、评估、置信度校准、单条轨迹推理。

为什么用 XGBoost 而不是深度学习：
    * 260 维手工统计量 + 2 万级窗口样本，树模型是性价比最高的选择；
    * 单条轨迹推理 0.2 s 且不需要 GPU —— 工业现场的边缘盒子才跑得动；
    * 特征重要性可读，出问题时能指回具体测点，而不是一句"黑箱说不清"。

本模块只负责"算"（给出类别与置信度），不负责"说"（自然语言诊断），
后者在 reporting/narrative.py。

一条重要口径：**样本内准确率不是成绩**。
    train() 会分别在「训练集样本内 / run 级验证集 / 独立测试集」三处评估，
    报告里只允许引用后两者。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import dump_json, ensure_dir, fmt_pct, kv_table, load_json
from features.te_window import (
    FEATURE_KEYS,
    build_baseline,
    feature_names as make_feature_names,
    top_anomalous_vars,
    vectorize,
    vectorize_one,
    window_features,
)

try:  # xgboost 是硬依赖，但仍给出可读的报错
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("缺少 xgboost，请先执行: pip install xgboost") from exc


# =============================================================================
# 1. 训练
# =============================================================================

def train_classifier(X: np.ndarray, y: np.ndarray, params: dict | None = None,
                     seed: int = 20261201, verbose: bool = True) -> "xgb.XGBClassifier":
    """训练多类 XGBoost 分类器。

    X : (n_samples, n_vars*5)   y : (n_samples,) 取值为故障编号（0=正常）
    """
    params = dict(params or {})
    params.setdefault("objective", "multi:softprob")
    params.setdefault("tree_method", "hist")
    params.setdefault("n_estimators", 400)
    params.setdefault("max_depth", 6)
    params.setdefault("learning_rate", 0.1)
    params.setdefault("subsample", 0.9)
    params.setdefault("colsample_bytree", 0.8)
    params.setdefault("reg_lambda", 1.0)
    params.setdefault("min_child_weight", 2)
    params.setdefault("random_state", seed)
    params.setdefault("n_jobs", 0)
    params.setdefault("verbosity", 0)

    model = xgb.XGBClassifier(**params)
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int))
    if verbose:
        print(f"    [模型] 训练完成：{len(y)} 个窗口，{model.n_classes_} 个类别，"
              f"{len(params)} 项超参数")
    return model


# =============================================================================
# 2. 评估
# =============================================================================

def _per_class_report(y_true, y_pred, classes) -> dict:
    out = {}
    for c in classes:
        mask = y_true == c
        n = int(mask.sum())
        if n == 0:
            continue
        correct = int((y_pred[mask] == c).sum())
        out[int(c)] = {"n": n, "correct": correct, "recall": correct / n}
    return out


def evaluate(model, X: np.ndarray, y: np.ndarray, normal_label: int = 0,
             fault_names: dict | None = None, per_class: bool = True) -> dict:
    """一次评估，返回工业现场真正关心的那组指标。

    包含：总体准确率、macro F1、Top-3 命中率、逐类召回、
          正常工况误报（把正常样本判成任一故障的比例）、混淆矩阵。
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    proba = model.predict_proba(X)
    y_pred = proba.argmax(axis=1)

    classes = np.unique(y)
    accuracy = float((y_pred == y).mean()) if len(y) else float("nan")

    # macro F1：不按样本数加权，避免"正常样本多"把分数撑起来
    f1s = []
    for c in classes:
        tp = int(((y_pred == c) & (y == c)).sum())
        fp = int(((y_pred == c) & (y != c)).sum())
        fn = int(((y_pred != c) & (y == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    macro_f1 = float(np.mean(f1s)) if f1s else float("nan")

    # Top-3 命中率：真实类别落在前三名的比例（现场允许"人工看前三名"）
    k = min(3, proba.shape[1])
    topk = np.argsort(-proba, axis=1)[:, :k]
    top3_hit = float(np.mean([y[i] in topk[i] for i in range(len(y))])) if len(y) else float("nan")

    # 正常工况误报率：把"正常"判成任何一类故障的比例
    normal_mask = y == normal_label
    n_normal = int(normal_mask.sum())
    false_alarms = int((y_pred[normal_mask] != normal_label).sum())
    false_alarm_rate = (false_alarms / n_normal) if n_normal else float("nan")

    result = {
        "n_samples": int(len(y)),
        "n_classes": int(len(classes)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "top3_accuracy": top3_hit,
        "normal": {
            "n": n_normal,
            "false_alarms": false_alarms,
            "false_alarm_rate": float(false_alarm_rate),
            "recall": (float((y_pred[normal_mask] == normal_label).mean()) if n_normal else float("nan")),
        },
    }
    if per_class:
        detail = _per_class_report(y, y_pred, classes)
        if fault_names:
            for cid, row in detail.items():
                row["name"] = fault_names.get(cid, f"IDV{cid}")
        result["per_class"] = {str(k): v for k, v in detail.items()}
        worst = sorted(detail.items(), key=lambda kv: kv[1]["recall"])[:5]
        result["worst5"] = [
            {"id": int(cid), "name": (fault_names or {}).get(cid, f"IDV{cid}"),
             "recall": row["recall"], "n": row["n"]}
            for cid, row in worst
        ]

    # 混淆矩阵（行=真实，列=预测），只保留有样本的类别，便于画图
    labels = sorted(int(c) for c in classes)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    pos = {c: i for i, c in enumerate(labels)}
    for t, p in zip(y, y_pred):
        if int(p) in pos:
            cm[pos[int(t)], pos[int(p)]] += 1
    result["confusion"] = {"labels": labels, "matrix": cm.tolist()}
    return result


def print_evaluation(res: dict, title: str = "", fault_names: dict | None = None) -> None:
    if title:
        print(f"\n  === {title} ===")
    kv_table([
        ("样本数", res["n_samples"]),
        ("类别数", res["n_classes"]),
        ("总体准确率", fmt_pct(res["accuracy"])),
        ("macro F1", f"{res['macro_f1']:.4f}"),
        ("Top-3 命中率", fmt_pct(res["top3_accuracy"])),
        ("正常工况样本", res["normal"]["n"]),
        ("正常工况误报", f"{res['normal']['false_alarms']} 例 "
                        f"（{fmt_pct(res['normal']['false_alarm_rate'])}）"),
    ], indent="    ")
    if res.get("worst5"):
        print("    最差 5 类：" + "  ".join(
            f"{w['name']}={fmt_pct(w['recall'], 0)}" for w in res["worst5"]))


# =============================================================================
# 3. 置信度校准（温度缩放）
# =============================================================================
# 背景：未校准的 XGBoost 会给出"错误但很自信"的答案
#      —— 实测里 IDV9 五条测试轨迹全部判错，置信度却高达 89.9%~99.1%。
#      工业场景下这比"判错"更危险，因为值班人员会照着高置信度的结论去操作。
# 做法：在验证集上最小化负对数似然，学一个温度 T，把 logits 除以 T 再 softmax。

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def margins(model, X: np.ndarray) -> np.ndarray:
    """取多类 logits（未经 softmax 的原始 margin）。"""
    return np.asarray(model.predict(np.asarray(X, dtype=np.float32), output_margin=True))


def fit_temperature(margins_val: np.ndarray, y_val: np.ndarray,
                    grid=None) -> tuple[float, dict]:
    """一维网格搜索温度 T（越小越保守地"压低"过度自信）。

    返回 (T, {"nll_before":..., "nll_after":..., "ece_before":..., "ece_after":...})
    """
    y_val = np.asarray(y_val, dtype=int)
    if grid is None:
        grid = np.concatenate([np.arange(0.30, 3.001, 0.05), np.arange(3.2, 8.01, 0.2)])

    def nll(T):
        p = _softmax(margins_val / T)
        return float(-np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-12, None)).mean())

    scores = [nll(T) for T in grid]
    best_idx = int(np.argmin(scores))
    best_T = float(grid[best_idx])

    before = _softmax(margins_val)
    after = _softmax(margins_val / best_T)
    info = {
        "nll_before": nll(1.0),
        "nll_after": float(scores[best_idx]),
        "ece_before": expected_calibration_error(before, y_val),
        "ece_after": expected_calibration_error(after, y_val),
        "mean_confidence_before": float(before.max(axis=1).mean()),
        "mean_confidence_after": float(after.max(axis=1).mean()),
        "grid_size": int(len(grid)),
    }
    info["ece_reduction"] = (1 - info["ece_after"] / info["ece_before"]
                             if info["ece_before"] > 0 else 0.0)
    return best_T, info


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE：把置信度分箱，比较"平均置信度"与"实际正确率"的加权差。"""
    proba = np.asarray(proba, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        gap = abs(correct[mask].mean() - conf[mask].mean())
        ece += gap * mask.sum() / n
    return float(ece)


# =============================================================================
# 4. 模型产物（模型 + 特征契约 + 基准库 一起存，缺一不可用）
# =============================================================================

MODEL_FILE = "xgb_fault_classifier.json"
BASELINE_FILE = "baseline_features.npz"
MANIFEST_FILE = "model_manifest.json"


class TEFaultModel:
    """一个可独立加载、独立推理的 TE 故障诊断模型。

    包含：XGBoost 分类器 + 正常工况基准库 + 置信度校准温度 + 标签元信息。
    """

    def __init__(self, model, baseline: dict, temperature: float = 1.0,
                 fault_names: dict | None = None, n_vars: int = 52,
                 meta: dict | None = None):
        self.model = model
        self.baseline = baseline
        self.temperature = float(temperature or 1.0)
        self.fault_names = {int(k): v for k, v in (fault_names or {}).items()}
        self.n_vars = int(n_vars)
        self.meta = meta or {}
        self._var_names = [f"Var_{i + 1}" for i in range(self.n_vars)]

    # ---- 持久化 ----
    def save(self, directory) -> Path:
        d = ensure_dir(Path(directory))
        self.model.save_model(str(d / MODEL_FILE))
        np.savez_compressed(
            d / BASELINE_FILE,
            mean=np.asarray(self.baseline["mean"]),
            std=np.asarray(self.baseline["std"]),
            scalar=np.array([self.baseline.get("window_size", 100),
                             self.baseline.get("step_size", 50),
                             self.baseline.get("n_windows", 0),
                             self.temperature], dtype=np.float64),
        )
        dump_json({
            "window_size": int(self.baseline.get("window_size", 100)),
            "step_size": int(self.baseline.get("step_size", 50)),
            "n_baseline_windows": int(self.baseline.get("n_windows", 0)),
            "n_vars": self.n_vars,
            "feature_keys": list(FEATURE_KEYS),
            "temperature": self.temperature,
            "fault_names": {str(k): v for k, v in self.fault_names.items()},
            "meta": self.meta,
        }, d / MANIFEST_FILE)
        return d

    @classmethod
    def load(cls, directory) -> "TEFaultModel":
        d = Path(directory)
        manifest = load_json(d / MANIFEST_FILE)
        model = xgb.XGBClassifier()
        model.load_model(str(d / MODEL_FILE))
        with np.load(d / BASELINE_FILE) as npz:
            baseline = {
                "mean": npz["mean"],
                "std": npz["std"],
                "window_size": int(npz["scalar"][0]),
                "step_size": int(npz["scalar"][1]),
                "n_windows": int(npz["scalar"][2]),
                "feature_keys": list(FEATURE_KEYS),
            }
        return cls(
            model=model, baseline=baseline,
            temperature=float(manifest.get("temperature", 1.0)),
            fault_names={int(k): v for k, v in manifest.get("fault_names", {}).items()},
            n_vars=int(manifest.get("n_vars", 52)),
            meta=manifest.get("meta") or {},
        )

    # ---- 推理 ----
    def predict_proba(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        if calibrated and abs(self.temperature - 1.0) > 1e-9:
            return _softmax(margins(self.model, X) / self.temperature)
        return self.model.predict_proba(np.asarray(X, dtype=np.float32))

    def fault_name(self, fault_id: int) -> str:
        return self.fault_names.get(int(fault_id), f"IDV{fault_id}" if fault_id else "正常工况")

    def classify_window(self, feats_window: np.ndarray, confidence_threshold: float = 0.7,
                        top_k: int = 3) -> dict:
        vec = vectorize_one(feats_window)
        proba = self.predict_proba(vec)[0]
        order = np.argsort(-proba)[:top_k]
        best = int(order[0])
        return {
            "fault_id": best,
            "fault_name": self.fault_name(best),
            "confidence": float(proba[best]),
            "is_confident": bool(proba[best] >= confidence_threshold),
            "calibrated": abs(self.temperature - 1.0) > 1e-9,
            "temperature": self.temperature,
            "top3_probas": [
                {"id": int(i), "name": self.fault_name(int(i)), "prob": float(proba[i])}
                for i in order
            ],
        }

    def analyze_matrix(self, arr: np.ndarray, confidence_threshold: float = 0.7,
                       top_k_variables: int = 10, shift_z_threshold: float = 1.0,
                       trend_ratio_threshold: float = 0.3, first_window_ratio: float = 0.5) -> dict:
        """对一条已经整理成矩阵的轨迹做诊断：滑窗 → 逐窗分类 → 取置信度最高的窗口。

        first_window_ratio : 丢掉前多少比例的窗口。默认 0.5 —— 前段仍有过渡过程，
            而且真机上"从头开始滑"的第一个窗口必然包含故障尚未成形的阶段。
        """
        window_size = int(self.baseline["window_size"])
        step_size = int(self.baseline["step_size"])
        feats, starts = window_features(arr, window_size, step_size)
        if feats.shape[0] == 0:
            return {"ok": False, "error": f"轨迹只有 {arr.shape[0]} 行，不足一个 {window_size} 点窗口"}

        n_keep = max(1, int(round(feats.shape[0] * (1 - first_window_ratio))))
        feats_use = feats[-n_keep:]
        starts_use = starts[-n_keep:]

        X = vectorize(feats_use)
        proba = self.predict_proba(X)
        best_local = int(proba.max(axis=1).argmax())

        fault_info = self.classify_window(feats_use[best_local], confidence_threshold)
        variables = top_anomalous_vars(
            feats_use[best_local], self.baseline,
            variable_names=self._var_names, top_k=top_k_variables,
            shift_z_threshold=shift_z_threshold,
            trend_ratio_threshold=trend_ratio_threshold,
        )
        return {
            "ok": True,
            "fault_info": fault_info,
            "anomalous_vars": variables,
            "best_window": {"start_row": int(starts_use[best_local]),
                            "window_size": window_size,
                            "n_windows_scanned": int(feats_use.shape[0])},
            "window_confidence": {
                "mean": float(proba.max(axis=1).mean()),
                "max": float(proba.max(axis=1).max()),
                "min": float(proba.max(axis=1).min()),
            },
        }


# =============================================================================
# 5. 从数据集直接构建训练矩阵（给 run_te.py 用）
# =============================================================================

def build_matrix(series_iter, window_size: int, step_size: int,
                 label_of, verbose: bool = True, tag: str = ""):
    """把一批 (序列, 标识) 拆成窗口特征矩阵。

    参数
    ----
    series_iter : 可迭代的 (DataFrame, 标识)，标识会交给 label_of 取标签
    label_of    : 标识 → int 标签

    返回
    ----
    (X, y, meta)，meta = {"labels": [...], "tags": [...], "n_windows": [...]}
    """
    xs, ys, tags, counts = [], [], [], []
    for df, ident in series_iter:
        arr = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        feats, _ = window_features(arr, window_size, step_size)
        if feats.shape[0] == 0:
            continue
        xs.append(vectorize(feats))
        ys.append(np.full(feats.shape[0], int(label_of(ident)), dtype=int))
        tags.append(str(ident))
        counts.append(int(feats.shape[0]))
    if not xs:
        raise ValueError(f"{tag} 数据集为空：没有任何轨迹长到可以切出一个窗口")
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    if verbose:
        uniq, cnt = np.unique(y, return_counts=True)
        print(f"    [{tag}] {X.shape[0]} 个窗口 / {X.shape[1]} 维特征 / {len(uniq)} 个类别")
    return X, y, {"tags": tags, "n_windows": counts, "n_vars": None}


def build_baseline_matrix(series_iter, window_size: int, step_size: int):
    """用正常工况轨迹建基准库。series_iter 产出 DataFrame。"""
    arrays = [df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
              for df in series_iter]
    return build_baseline(arrays, window_size, step_size)


def save_training_report(path, *, train_res, val_res, test_res, temperature_info,
                         params, dataset_summary, notes=None) -> Path:
    """把一次训练的完整账本写成 JSON，报告与 PPT 里的数字都从这里取。"""
    payload = {
        "train_in_sample": train_res,
        "validation": val_res,
        "test": test_res,
        "calibration": temperature_info,
        "hyperparameters": params,
        "dataset": dataset_summary,
        "notes": notes or [],
    }
    return dump_json(payload, path)


def summarize_confusion(res: dict, fault_names: dict) -> list[dict]:
    """把混淆矩阵里最严重的错分对挑出来，便于报告里点名。"""
    cm = np.asarray(res["confusion"]["matrix"])
    labels = res["confusion"]["labels"]
    rows = []
    for i in range(cm.shape[0]):
        total = cm[i].sum()
        for j in range(cm.shape[1]):
            if i == j or cm[i, j] == 0:
                continue
            rows.append({
                "true_id": int(labels[i]), "true_name": fault_names.get(labels[i], ""),
                "pred_id": int(labels[j]), "pred_name": fault_names.get(labels[j], ""),
                "count": int(cm[i, j]), "share_of_true": float(cm[i, j] / total) if total else 0.0,
            })
    rows.sort(key=lambda r: -r["count"])
    return rows[:10]
