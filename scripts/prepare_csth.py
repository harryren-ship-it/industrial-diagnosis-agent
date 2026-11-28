#!/usr/bin/env python3
"""把上游 CSTH 的 ``.pt`` 转成本项目自包含的分层子集 ``csth_subset.npz``。

为什么要转换
------------
* 上游 ``.pt`` 在 ``data/csth/raw`` 里，**不属于本项目**，交付时不能依赖它；
* 三个 ``.pt`` 合计约 21 MB，而 ``data/csth/`` 的预算是 **< 12 MB**。

做法
----
1. 裸读 ``train/val/test.pt``（不装 torch，原理见 ``code/dataio/csth.py`` 的模块
   docstring），并计算每个源文件的 **SHA-256** 以便复现核对；
2. 按 **(split, 类别)** 做**固定种子分层抽样**，每类最多 ``n_per_class`` 条；
3. 以 float32 写 ``csth_subset.npz``（``np.savez_compressed``）；
4. 写 ``manifest.json``，记录原始条数、抽样后条数、随机种子、源文件哈希、许可。

抽样口径与 ``code/dataio/csth.py::load_subset`` **完全一致**（同一个种子派生规则），
所以「子集 npz 再抽一次」与「上游 .pt 抽一次」得到的是同一批序列。

用法::

    python scripts/prepare_csth.py                    # 每类 1500 条（默认）
    python scripts/prepare_csth.py --n-per-class 3000 # 抽得更多
    python scripts/prepare_csth.py --n-per-class 0    # 全量（约 23 MB，会超预算）
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import numpy as np  # noqa: E402

from common import PROJECT_ROOT, banner, dump_json, fmt_num, kv_table, step, timer  # noqa: E402
from config import cfg  # noqa: E402
from dataio import csth  # noqa: E402

#: 默认每类抽样条数（实测约 10.1 MB，在 12 MB 预算内）。
DEFAULT_N_PER_CLASS = 1500

#: ``data/csth/`` 的预算（字节）。
SIZE_BUDGET_BYTES = 12 * 1024 * 1024

#: 体积说明：抽样对指标的影响，写进 README 与 manifest。
SIZE_NOTE = ("子集为分层抽样结果，指标与全量略有差异；"
             "全量（9000 条，验证集定阈值）参考值见 data/csth/README.md。")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """分块算 SHA-256（大文件也不爆内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def raw_sizes(path: Path) -> dict:
    """从 zip 目录里取各裸存储的字节数（用于体积报告）。"""
    with zipfile.ZipFile(path) as z:
        prefix = z.namelist()[0].split("/")[0]
        return {n.split("/")[-1]: z.getinfo(n).file_size
                for n in z.namelist() if "/data/" in n}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=DEFAULT_N_PER_CLASS,
                    help=f"每个 (split, 类别) 最多抽多少条；0 = 全量（默认 {DEFAULT_N_PER_CLASS}）")
    ap.add_argument("--seed", type=int, default=int(cfg.project["seed"]),
                    help="分层抽样随机种子（默认取 config.yaml 的 project.seed）")
    ap.add_argument("--source-dir", default=str(csth.UPSTREAM_DIR),
                    help="上游 .pt 所在目录")
    ap.add_argument("--out-dir", default=None,
                    help="输出目录（默认 cfg.csth['data_dir']，即 data/csth）")
    args = ap.parse_args()

    n_per_class = None if args.n_per_class <= 0 else int(args.n_per_class)
    src_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir) if args.out_dir else csth.data_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / csth.SUBSET_NAME

    banner("准备 CSTH 自包含子集")
    kv_table([
        ("上游目录", str(src_dir)),
        ("输出目录", str(out_dir)),
        ("每类条数", "全量" if n_per_class is None else n_per_class),
        ("随机种子", args.seed),
    ])

    # ---- 1. 检查源文件 ----
    sources = {}
    for split, full_n in csth._FULL_N.items():
        p = src_dir / f"{split}.pt"
        if not p.exists():
            print(f"\n  缺少 {p}，无法继续。若是首次使用，请先取得 CSTH 原始数据。")
            return 2
        sources[split] = p

    # ---- 2. 裸读 + 哈希 ----
    step(1, 3, "裸读上游 .pt 并计算 SHA-256")
    raw_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    src_hashes: dict[str, dict] = {}
    with timer("读取全部 .pt"):
        for split, p in sources.items():
            with timer(f"  {p.name}", verbose=False) as box:
                X, Y = csth.read_pt(p)
            digest = sha256_of(p)
            src_hashes[split] = {
                "file": str(p),
                "bytes": int(p.stat().st_size),
                "sha256": digest,
                "raw_storages": raw_sizes(p),
                "n": int(X.shape[0]),
                "shape": [int(v) for v in X.shape],
                "dtype": str(X.dtype),
                "pos": int((Y == 1).sum()),
                "neg": int((Y == 0).sum()),
            }
            raw_data[split] = (X, Y)
            print(f"    {split:<5} {X.shape}  float32  正常 {int((Y==0).sum())} / "
                  f"故障 {int((Y==1).sum())}  sha256={digest[:16]}…  {box.elapsed:.2f} s")

    # ---- 3. 分层抽样 ----
    step(2, 3, "分层子集抽样")
    arrays: dict[str, np.ndarray] = {}
    splits_meta: dict[str, dict] = {}
    n_total = 0
    for split in ("train", "val", "test"):
        X, Y = raw_data[split]
        # 与 dataio.csth.load_subset 用同一套种子派生规则，保证「抽一次 == 抽两次」
        Xs, Ys = csth.stratified_subset(X, Y, split, n_per_class, args.seed)
        arrays[f"X_{split}"] = np.ascontiguousarray(Xs, dtype=np.float32)
        arrays[f"Y_{split}"] = np.ascontiguousarray(Ys, dtype=np.int64)
        n_total += int(Xs.shape[0])
        splits_meta[split] = {
            "n_original": int(X.shape[0]),
            "n_sampled": int(Xs.shape[0]),
            "pos": int((Ys == 1).sum()),
            "neg": int((Ys == 0).sum()),
            "keep_ratio": float(Xs.shape[0]) / max(int(X.shape[0]), 1),
            "seed_used": (None if n_per_class is None
                          else args.seed + 1000 * {"train": 0, "val": 1, "test": 2}[split]),
        }
        print(f"    {split:<5} {X.shape[0]:>5} → {Xs.shape[0]:>5} 条  "
              f"(正常 {int((Ys==0).sum())} / 故障 {int((Ys==1).sum())})  "
              f"保留率 {fmt_num(splits_meta[split]['keep_ratio']*100, 1)}%")

    # ---- 4. 写 npz ----
    step(3, 3, "写 npz + manifest.json")
    with timer("np.savez_compressed"):
        np.savez_compressed(out_npz, **arrays)
    npz_bytes = out_npz.stat().st_size
    print(f"    {out_npz.name}: {npz_bytes:,} B = {npz_bytes/1024/1024:.2f} MB")

    manifest = {
        "dataset": "CSTH (Continuous Stirred Tank Heater simulated benchmark)",
        "citation": ("Yousef, I., Shah, S. L., & Gopaluni, R. B. (2025). The CSTH Dataset "
                     "[Data set]. UBC Dataverse. https://doi.org/10.5683/SP3/8FXNGM"),
        "underlying_model": ("Thornhill, N. F., Patwardhan, S. C., & Shah, S. L. (2008). "
                             "A continuous stirred tank heater simulation model with applications. "
                             "Journal of Process Control, 18(3), 347-360."),
        "license": "CC BY-NC 4.0 (Attribution-NonCommercial)",
        "license_note": ("本数据集仅可用于课程/科研等非商业用途；使用与再分发必须保留上述"
                         "署名与许可说明。"),
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "generated_by": "scripts/prepare_csth.py",
        "seed": args.seed,
        "n_per_class": n_per_class,
        "sampling": "per-split per-class stratified random sampling (numpy default_rng)",
        "variables": {"en": list(csth.VARIABLE_NAMES), "cn": dict(csth.VARIABLE_CN)},
        "seq_len": csth.SEQ_LEN,
        "n_vars": csth.N_VARS,
        "value_range_note": "三个变量均已归一化到 [0,1]（实测 min=0.000 / max=1.000），无需再标准化。",
        "label_semantics": {"0": "normal", "1": "fault"},
        "splits": splits_meta,
        "totals": {
            "n_original": int(sum(m["n_original"] for m in splits_meta.values())),
            "n_sampled": int(n_total),
            "pos_sampled": int(sum(m["pos"] for m in splits_meta.values())),
            "neg_sampled": int(sum(m["neg"] for m in splits_meta.values())),
        },
        "source_files": src_hashes,
        "output": {"file": out_npz.name, "bytes": int(npz_bytes),
                   "arrays": {k: [int(v) for v in a.shape] for k, a in arrays.items()}},
        "size_budget_bytes": SIZE_BUDGET_BYTES,
        "size_note": SIZE_NOTE,
        "reference_full_metrics": {
            "note": ("全量 9000 条（train 6300 / val 900 / test 1800）、验证集定阈值、"
                     "XGBoost n_estimators=400 max_depth=4 lr=0.06 的参考值（来自参考实现）。"),
            "volatility": {"accuracy": 0.9644, "auc": 0.9967, "recall": 0.9823,
                           "precision": 0.9487, "false_alarm_rate": 0.0535},
            "level": {"accuracy": 0.7883, "auc": 0.9367, "recall": 0.6202,
                      "precision": 0.9365, "false_alarm_rate": 0.0424},
        },
        "scope_note": ("CSTH 每条序列仅 200 个采样点（采样 1 s → 200 秒）、只有正常/故障"
                       "二分类标签、无故障类型、无故障发生时刻。因此该数据集只能用于验证"
                       "「波动型统计量对仪表类故障的敏感性」，无法验证长期监测、故障定位、"
                       "紧急分级与首次报警延迟。"),
    }
    manifest_path = out_dir / "manifest.json"
    dump_json(manifest, manifest_path)
    print(f"    {manifest_path.name}: 已写入（{len(manifest['source_files'])} 个源文件哈希）")

    # ---- 5. 收尾与预算检查 ----
    banner("完成")
    kv_table([
        ("输出 npz", f"{out_npz}  ({npz_bytes/1024/1024:.2f} MB)"),
        ("manifest", str(manifest_path)),
        ("抽样总条数", f"{n_total} （原始 {manifest['totals']['n_original']}）"),
        ("预算", f"{SIZE_BUDGET_BYTES/1024/1024:.0f} MB"),
    ])
    if npz_bytes > SIZE_BUDGET_BYTES:
        print(f"\n  ✗ npz 体积 {npz_bytes/1024/1024:.2f} MB 超过 {SIZE_BUDGET_BYTES/1024/1024:.0f} MB 预算，"
              f"请调小 --n-per-class 后重跑。")
        return 1
    print(f"\n  ✓ 体积在预算内（{npz_bytes/1024/1024:.2f} MB < "
          f"{SIZE_BUDGET_BYTES/1024/1024:.0f} MB）")
    print("  下一步：python scripts/run_csth_bench.py 或 from monitor.csth_bench import run_benchmark")
    return 0


if __name__ == "__main__":
    sys.exit(main())
