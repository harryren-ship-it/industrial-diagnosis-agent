#!/usr/bin/env python
"""从 Rieth TE 原始 RData 提取高级模型的完整轨迹数据。"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from te_rdata import TEReader

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/te_rieth/raw")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.out / "manifest.json").exists():
        raise SystemExit(f"完整数据已存在，为避免覆盖已停止：{args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    suffix = "Training" if args.split == "train" else "Testing"
    manifest = {
        "split": args.split,
        "input_contract": "te_physical_52_v1",
        "source_doi": "10.7910/DVN/6C3JR1",
        "source_sha256": {},
        "files": [],
        "precision": "%.6g then float32",
    }
    for normal in (True, False):
        labels = [0] if normal else list(range(1, 21))
        filename = f"TEP_{'FaultFree' if normal else 'Faulty'}_{suffix}.RData"
        source = args.raw_dir / filename
        if not source.exists():
            raise FileNotFoundError(
                f"缺少 {source}，请从 Harvard Dataverse（DOI 10.7910/DVN/6C3JR1）下载对应 RData")
        max_run = (240 if normal else 200) if args.split == "train" else (180 if normal else 85)
        manifest["source_sha256"][filename] = digest(source)
        print(f"读取 {filename}", flush=True)
        with gzip.open(source, "rb") as stream:
            obj = TEReader(stream, max_run).load()
        fault, run, sample = obj["values"][:3]
        for label in labels:
            ids = np.flatnonzero(fault == label)
            rows = 500 if args.split == "train" else 960
            values = np.empty((len(ids), 52), np.float32)
            for col in range(52):
                values[:, col] = np.char.mod("%.6g", obj["values"][col + 3][ids]).astype(np.float32)
            values = values.reshape(max_run, rows, 52)
            if args.split == "train" and label:
                values = values[:, 20:]
                samples = np.tile(np.arange(21, 501, dtype=np.int32), (max_run, 1))
            else:
                samples = np.tile(np.arange(1, rows + 1, dtype=np.int32), (max_run, 1))
            chosen = (np.arange(1, max_run + 1) if args.split == "train"
                      else np.arange(81 if normal else 26, max_run + 1))
            target = args.out / f"IDV{label}.npz"
            np.savez_compressed(target, values=values[chosen - 1],
                                runs=chosen.astype(np.int32), samples=samples[chosen - 1],
                                fault=np.int32(label))
            manifest["files"].append({
                "file": target.name, "split": args.split, "fault": label,
                "runs": chosen.tolist(), "rows_per_run": int(values.shape[1]),
                "sha256": digest(target),
            })
            print(f"  IDV{label}: {len(chosen)} 条完整轨迹", flush=True)
            del values
        del obj
        gc.collect()
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
