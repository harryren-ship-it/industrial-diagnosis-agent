#!/usr/bin/env python
"""按已冻结的最终策略重训 TE 正常动态残差模型。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from models.te_advanced import AdvancedTEModel, NormalInnovations  # noqa: E402


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/te_advanced_train")
    parser.add_argument("--out", type=Path, default=ROOT / "results/models/te_advanced_retrained")
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()
    if (args.out / "model.joblib").exists():
        raise SystemExit(f"输出已存在，为避免覆盖已停止：{args.out}")

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    normal_entry = next(e for e in manifest["files"] if int(e["fault"]) == 0)
    with np.load(args.data / normal_entry["file"]) as stored:
        normal_arrays = [arr.astype(np.float64) for run, arr in zip(stored["runs"], stored["values"])
                         if int(run) <= 120]
    transform = NormalInnovations().fit(normal_arrays)

    features: list[np.ndarray] = []
    labels: list[int] = []
    for entry in manifest["files"]:
        source = args.data / entry["file"]
        if digest(source) != entry["sha256"]:
            raise ValueError(f"训练数据哈希不匹配：{entry['file']}")
        label = int(entry["fault"])
        with np.load(source) as stored:
            for run, arr in zip(stored["runs"], stored["values"]):
                run = int(run)
                chosen = run <= 120 if label == 0 else (run <= 30 or 41 <= run <= 130)
                if not chosen:
                    continue
                views, _, _ = transform.views(arr.astype(np.float64))
                features.append(views["residual"])
                labels.extend([label] * len(views["residual"]))
        print(f"  IDV{label:>2}: 特征完成", flush=True)

    x = np.concatenate(features)
    y = np.asarray(labels, dtype=int)
    estimator = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, max_bin=64,
        min_child_weight=2, reg_lambda=5.0, subsample=0.9,
        colsample_bytree=0.9, tree_method="hist", n_jobs=4,
        random_state=args.seed, verbosity=0,
    )
    estimator.fit(x, y)
    recipe = {"main_weight": 1.0, "normal_weight": 2.0,
              "weak_alpha": 0.0, "pair_alpha": 0.0, "ewma": 0.7}
    model = AdvancedTEModel(None, transform, [estimator], "residual", None, None, recipe)
    model.save(args.out)
    receipt = {
        "dataset_manifest_sha256": digest(args.data / "manifest.json"),
        "model_payload_sha256": digest(args.out / "model.joblib"),
        "seed": args.seed,
        "fit_windows": int(len(y)),
        "class_counts": {str(i): int((y == i).sum()) for i in range(21)},
        "recipe": recipe,
        "scope": "固定方法重训；模型选择与统计结论以随包冻结验证为准。",
    }
    (args.out / "training_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        raise SystemExit(main())
