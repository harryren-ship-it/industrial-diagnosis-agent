#!/usr/bin/env python
"""复核随包 TE 高级模型在冻结独立测试集上的 98.54% 口径。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from models.te_advanced import AdvancedTEModel  # noqa: E402


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(y: np.ndarray, scores: np.ndarray, confusion: bool = True) -> dict:
    pred = scores.argmax(axis=1)
    cm = np.bincount(y * 21 + pred, minlength=441).reshape(21, 21)
    support, predicted, correct = cm.sum(1), cm.sum(0), cm.diagonal()
    recall = np.divide(correct, support, out=np.zeros(21, float), where=support > 0)
    f1 = np.divide(2 * correct, support + predicted, out=np.zeros(21, float),
                   where=support + predicted > 0)
    normal, fault = int(support[0]), int(support[1:].sum())
    result = {
        "n": int(len(y)),
        "accuracy": float(correct.sum() / len(y)),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "normal_n": normal,
        "false_alarms": int(normal - correct[0]),
        "false_alarm_rate": float(1 - recall[0]),
        "fault_n": fault,
        "missed_fault_windows": int(cm[1:, 0].sum()),
        "fault_miss_rate": float(cm[1:, 0].sum() / fault) if fault else 0.0,
        "per_class_recall": {str(i): float(recall[i]) for i in range(21)},
    }
    if confusion:
        result["confusion"] = cm.tolist()
    return result


def evaluate(model: AdvancedTEModel, dataset: Path, quick: bool) -> dict:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ys: list[int] = []
    runs: list[int] = []
    scores: list[np.ndarray] = []
    files_checked = 0

    for entry in manifest["files"]:
        source = dataset / entry["file"]
        if digest(source) != entry["sha256"]:
            raise ValueError(f"测试数据哈希不匹配：{entry['file']}")
        files_checked += 1
        with np.load(source) as stored:
            stored_runs = stored["runs"].astype(int)
            if stored_runs.tolist() != entry["runs"]:
                raise ValueError(f"run 清单不匹配：{entry['file']}")
            indices = range(1) if quick else range(len(stored_runs))
            values = stored["values"]
            for idx in indices:
                run = int(stored_runs[idx])
                # 主口径：正常 run81..140；故障 run26..85。
                if not quick and entry["fault"] == 0 and run > 140:
                    continue
                arr = values[idx, 160:].astype(np.float64)
                result = model.predict_matrix(arr)
                n = len(result["prediction"])
                ys.extend([int(entry["fault"])] * n)
                runs.extend([run] * n)
                scores.extend(result["decision_scores"])
        print(f"  IDV{entry['fault']:>2}: {'1 run' if quick else '60 runs'}", flush=True)

    y = np.asarray(ys, dtype=int)
    score_matrix = np.asarray(scores, dtype=np.float64)
    result = metrics(y, score_matrix)
    result.update({
        "mode": "quick" if quick else "full",
        "files_checked": files_checked,
        "dataset_manifest_sha256": digest(manifest_path),
        "unique_trajectories": int(len(set(zip(y.tolist(), runs)))),
        "scope": "已知故障起点后的100点窗口分类，不等同于在线起点检测。",
    })
    return result


def compare_expected(actual: dict, expected_path: Path) -> None:
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["primary"]["selected"]
    for key in ("n", "accuracy", "balanced_accuracy", "macro_f1", "false_alarms",
                "false_alarm_rate", "missed_fault_windows", "fault_miss_rate"):
        a, b = actual[key], expected[key]
        if isinstance(b, float):
            if not np.isclose(a, b, rtol=0, atol=1e-12):
                raise AssertionError(f"{key} 不匹配：{a} != {b}")
        elif a != b:
            raise AssertionError(f"{key} 不匹配：{a} != {b}")
    if actual["confusion"] != expected["confusion"]:
        raise AssertionError("混淆矩阵与冻结结果不一致")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "results/models/te_advanced")
    parser.add_argument("--data", type=Path, default=ROOT / "data/te_advanced_test")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/te_metrics.json")
    parser.add_argument("--quick", action="store_true", help="每类只跑 1 条轨迹，仅检查链路")
    args = parser.parse_args()

    model = AdvancedTEModel.load(args.model)
    result = evaluate(model, args.data, args.quick)
    result["model_payload_sha256"] = digest(args.model / "model.joblib")
    if not args.quick:
        compare_expected(result, args.model / "results.json")
        result["matches_frozen_official_result"] = True
    else:
        result["matches_frozen_official_result"] = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": result["mode"],
        "windows": result["n"],
        "trajectories": result["unique_trajectories"],
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "normal_false_alarm_rate": result["false_alarm_rate"],
        "matches_frozen_official_result": result["matches_frozen_official_result"],
        "output": str(args.out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        raise SystemExit(main())
