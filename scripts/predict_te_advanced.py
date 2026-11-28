#!/usr/bin/env python
"""使用冻结的 TE 98.54% 模型预测一条连续轨迹。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from dataio import te_rieth as te  # noqa: E402
from models.te_advanced import AdvancedTEModel  # noqa: E402
from models.te_explanation import ExplanationReference  # noqa: E402


def read_csv(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    meta = {"_run_id", "_sample", "run", "sample", "simulationRun", "faultNumber"}
    cols = [c for c in frame.columns if str(c) not in meta]
    if len(cols) != 52:
        raise ValueError(f"输入必须有 52 个物理过程变量，实际为 {len(cols)}")
    arr = frame[cols].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    if len(arr) < 100 or not np.isfinite(arr).all():
        raise ValueError("输入至少需要 100 行有限数值")
    return arr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "results/models/te_advanced")
    parser.add_argument("--csv", type=Path, default=None, help="自备的52变量CSV")
    parser.add_argument("--fault", type=int, default=1, help="省略 --csv 时使用的随包故障类别")
    parser.add_argument("--run", type=int, default=26, help="省略 --csv 时使用的随包run")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    model = AdvancedTEModel.load(args.model)
    names = ExplanationReference.load(ROOT / "results/models/te_explanation")
    if args.csv is None:
        dataset = ROOT / "data/te_advanced_test"
        manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        entry = next(e for e in manifest["files"] if int(e["fault"]) == args.fault)
        with np.load(dataset / entry["file"]) as stored:
            indices = np.flatnonzero(stored["runs"].astype(int) == args.run)
            if not len(indices):
                raise ValueError(f"随包测试集中找不到 IDV{args.fault} run{args.run}")
            arr = stored["values"][int(indices[0]), 160:].astype(np.float64)
        input_path = dataset / entry["file"]
    else:
        arr = read_csv(args.csv)
        input_path = args.csv
    result = model.predict_matrix(arr)
    rows = []
    for i, start in enumerate(result["starts"]):
        pred = int(result["prediction"][i])
        rows.append({
            "start_row": int(start),
            "available_at_row": int(start + 99),
            "fault_id": pred,
            "fault_name": names.fault_name(pred),
            "decision_score": float(result["decision_scores"][i, pred]),
        })
    payload = {
        "model": str(args.model.resolve()),
        "input": str(input_path.resolve()),
        "input_contract": "52个TE物理过程变量，至少100行",
        "recipe": model.recipe,
        "n_windows": len(rows),
        "latest_complete_window": rows[-1],
        "windows": rows,
        "note": "决策分数未做外部概率校准；EWMA只使用当前及过去已完成窗口。",
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "windows"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        raise SystemExit(main())
