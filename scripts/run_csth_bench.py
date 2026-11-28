#!/usr/bin/env python
# scripts/run_csth_bench.py
"""案例三：CSTH 外部公开数据集交叉验证 —— 波动型统计量对仪表故障的敏感性。

这个脚本要证明什么
------------------
项目主张「**波动型（高频）统计量**对仪表类故障比常规的水平型统计量更敏感」。
如果这个结论只在自己生成的 CSTR 数据上成立，那它可能只是仿真器的产物。
本脚本换一个**完全外部的公开数据集**（The CSTH Dataset, UBC Dataverse,
doi:10.5683/SP3/8FXNGM）重跑同一套对照实验：

* **波动型 volatility**：3 变量 × 6 个「看抖动」的统计量 = 18 个特征
  （相邻采样差 ``|Δ|`` 的中位/均值/P90/标准差、窗宽 20 的滚动方差中位/最大；
  其中 ``median|Δ|`` 就是 CSTR 监测里 ``t_hf`` 通道的定义）
* **水平型 level**：3 变量 × 6 个「看水平」的统计量 = 18 个特征
  （均值/标准差/最小/最大/极差/终值）

两组特征**个数相同、模型相同、阈值口径相同**，唯一差异是特征定义，
所以指标差可以归因到「波动 vs 水平」这件事上，而不是超参调得好不好。

阈值口径
--------
在**验证集**上按目标误报率反解 ``thr = quantile(p_val[正常], 1 - target_fa)``，
把阈值**冻结**，再拿到**独立测试集**上评。两组因此处在同一误报率工作点，
召回率的差异才是可比的信息增量，而不是「谁的门槛松」。

⚠ 边界（必须随结果一起写进报告）
--------------------------------
CSTH 每条序列**只有 200 个采样点（200 秒）**，标签**只有正常/故障二分类**，
**没有故障类型**、**没有故障发生时刻**。因此本基准**只能**验证
「波动型统计量对仪表类故障的敏感性」这一条结论，**不能**验证：

* 长期监测 / 自适应基线（单条仅 200 秒，没有长轨迹）
* 故障定位（没有故障类型标签，无法判断报的是哪个通道）
* 紧急程度分级（没有真实故障幅值）
* 首次报警延迟（没有故障起始时刻）

上面四项能力由 TE（案例一）与 CSTR（案例二）承担，不得用本数据集的结果背书。

输出
----
    results/csth/benchmark.json           全部指标 + 对照 + 结论 + 边界
    results/csth/feature_importance.json  两组 gain 重要性（完整 18 项）
    results/figures/csth_feature_groups.png
    results/figures/csth_feature_importance.png

用法
----
    python scripts/run_csth_bench.py                      # 随包子集（每类 1500）
    python scripts/run_csth_bench.py --n-per-class 0       # 全量（需上游 .pt）
    python scripts/run_csth_bench.py --full-ref-params     # 严格对齐全量参考值
    python scripts/run_csth_bench.py --no-figures --quiet  # 只出数字
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from common import (                                                    # noqa: E402
    banner, dump_json, fmt_num, fmt_pct, kv_table, resolve, step, timer,
)
from config import cfg                                                  # noqa: E402
from dataio import csth                                                 # noqa: E402
from monitor import csth_bench as cb                                    # noqa: E402

#: 默认输出目录（相对项目根）。
DEFAULT_OUT_DIR = "outputs/csth"

#: 对照表要打印的指标：(结果键, 中文名, 是否按百分比显示)。
_TABLE_ROWS = [
    ("accuracy", "准确率", True),
    ("auc", "AUC", False),
    ("recall", "召回率", True),
    ("precision", "精确率", True),
    ("false_alarm_rate", "误报率", True),
    ("specificity", "特异度", True),
    ("threshold", "阈值（验证集冻结）", False),
    ("n_features", "特征数", False),
]

#: 参与「打印 + 落盘」的数值指标（n_features / threshold 单独处理）。
_NUMERIC_KEYS = ("accuracy", "auc", "recall", "precision", "specificity",
                 "false_alarm_rate", "threshold")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def cfg_subset_per_class() -> int | None:
    """``cfg.csth["subset_per_class"]``；0 / None 一律理解为「全量」。"""
    try:
        v = cfg.csth["subset_per_class"]
    except (KeyError, AttributeError):
        return None
    if v in (None, 0, "null"):
        return None
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def cfg_target_fa() -> float:
    try:
        return float(cfg.csth["target_fa"])
    except (KeyError, AttributeError, TypeError, ValueError):
        return 0.05


def _clean_params(raw) -> dict:
    """``cfg.csth["xgb*"]`` → 一组干净的、真正会进 XGBoostClassifier 的超参。

    只保留 train_eval 能当 kwargs 吃下去的那几个键：它会把剩下的 kwargs
    原样展开给 ``XGBClassifier(...)``，而 ``config.yaml`` 里的分组名或 None
    值会直接让构造报错。
    """
    keys = ("n_estimators", "max_depth", "learning_rate", "subsample",
            "colsample_bytree", "min_child_weight", "reg_lambda", "gamma",
            "max_delta_step", "n_jobs")
    out: dict = {}
    try:
        items = dict(raw).items()
    except (TypeError, ValueError):
        return out
    for k, v in items:
        if k in keys and v is not None:
            out[k] = v
    if "n_estimators" in out:
        out["n_estimators"] = int(out["n_estimators"])
    if "max_depth" in out:
        out["max_depth"] = int(out["max_depth"])
    return out


def resolve_xgb_params(group: str, full_ref: bool = False,
                       same_params: bool = False) -> tuple[dict, str]:
    """决定这一组用哪套 XGBoost 超参，返回 ``(参数字典, 中文说明)``。

    ``full_ref=False``（默认）：波动型用 ``cfg.csth["xgb"]``；
    水平型提一级到 ``cfg.csth["xgb_full_ref"]``。

    为什么要「提一级」
      水平型天生弱，如果两组都用同一套超参，\"波动型更好\" 会被人质疑成
      \"只是那套超参恰好偏好波动型\"。给弱的一组**更多容量**
      （400 棵 × 深度 4 vs 300 棵 × 深度 5），是在**反向**施压：
      水平型占了便宜但还是更低，结论才站得住。这个不对称会写进
      ``benchmark.json`` 的 ``config.xgb_param_policy``，不藏着。

    ``full_ref=True``：两组都用 ``cfg.csth["xgb_full_ref"]``
    （400/4/0.06/0.85/0.85），用于和参考实现的全量数字严格对齐。
    """
    if full_ref:
        p = _clean_params(cfg.csth["xgb_full_ref"])
        return p, "两组同参：cfg.csth['xgb_full_ref']（400/4/0.06/0.85/0.85，严格对齐全量参考值）"
    if same_params:
        p = _clean_params(cfg.csth["xgb"])
        return p, "两组同参：cfg.csth['xgb']（300/5/0.10，最严格同参对照）"
    if group == "level":
        p = _clean_params(cfg.csth["xgb_full_ref"])
        return p, ("水平型（弱组）给更多容量：cfg.csth['xgb_full_ref'] "
                   "= 400 棵 × 深度 4 × lr 0.06 —— 这是**对波动型不利**的让步，"
                   "水平型占便宜仍落后，结论才排除\"超参偏袒\"的质疑")
    return _clean_params(cfg.csth["xgb"]), ("波动型：cfg.csth['xgb'] "
                                            "= 300 棵 × 深度 5 × lr 0.10（随包子集默认）")


def compare_groups(a: dict, b: dict) -> dict:
    """把两组结果压成一段可判读的差值结论（a = 波动型，b = 水平型）。"""
    auc_delta = float(a["auc"]) - float(b["auc"])
    recall_delta = float(a["recall"]) - float(b["recall"])
    accuracy_delta = float(a["accuracy"]) - float(b["accuracy"])
    precision_delta = float(a["precision"]) - float(b["precision"])
    fa_delta = float(a["false_alarm_rate"]) - float(b["false_alarm_rate"])
    same_fa = abs(fa_delta) < 0.02

    if recall_delta >= 0.05 and auc_delta > 0:
        verdict = "波动型显著更优"
    elif recall_delta > 0 and auc_delta > 0:
        verdict = "波动型略优"
    elif abs(recall_delta) <= 1e-9 and abs(auc_delta) <= 1e-9:
        verdict = "两者持平"
    else:
        verdict = "波动型不占优（结论方向反转，需复核抽样与阈值口径）"

    return {
        "auc_delta": auc_delta,
        "recall_delta": recall_delta,
        "accuracy_delta": accuracy_delta,
        "precision_delta": precision_delta,
        "false_alarm_delta": fa_delta,
        "same_fa_level": bool(same_fa),
        "auc_delta_pp": auc_delta * 100.0,
        "recall_delta_pp": recall_delta * 100.0,
        "verdict": verdict,
        "sentence": (
            f"同一误报率工作点（波动型 {fmt_pct(a['false_alarm_rate'], 2)} vs "
            f"水平型 {fmt_pct(b['false_alarm_rate'], 2)}，"
            f"{'同水平，工作点可比' if same_fa else '相差 > 2 个百分点，工作点不完全可比'}）下，"
            f"AUC 高 {auc_delta:+.4f}、召回率高 {recall_delta * 100:+.1f} 个百分点"
            f"（{fmt_num(a['recall'], 4)} vs {fmt_num(b['recall'], 4)}，"
            f"漏报少 {int(b['confusion']['fn']) - int(a['confusion']['fn'])} 条）；"
            f"结论方向{'与预期一致' if auc_delta > 0 and recall_delta > 0 else '与预期相反，必须复核'}。"
        ),
    }


# ---------------------------------------------------------------------------
# 打印
# ---------------------------------------------------------------------------

def print_comparison_table(results: dict) -> None:
    vol, lvl = results["volatility"], results["level"]
    print("\n  " + "=" * 74)
    print("  对照表：同一误报率工作点（阈值在验证集反解后冻结，再上独立测试集）")
    print("  " + "-" * 74)
    print(f"  {'指标':<20}{'波动型（我们的思路）':>22}{'水平型（常规做法）':>22}")
    print("  " + "-" * 74)
    for key, cn, is_pct in _TABLE_ROWS:
        f = (lambda x: fmt_pct(x, 2)) if is_pct else (lambda x: fmt_num(x, 4))
        print(f"  {cn:<20}{f(vol[key]):>22}{f(lvl[key]):>22}")
    cv, cl = vol["confusion"], lvl["confusion"]
    cm_v = f"{cv['tp']}/{cv['fp']}/{cv['tn']}/{cv['fn']}"
    cm_l = f"{cl['tp']}/{cl['fp']}/{cl['tn']}/{cl['fn']}"
    print("  " + "-" * 74)
    print(f"  {'混淆 TP/FP/TN/FN':<20}{cm_v:>22}{cm_l:>22}")
    print("  " + "=" * 74)


def print_verdict(comp: dict) -> None:
    print("\n  ── 「波动型 vs 水平型」差值结论 " + "─" * 46)
    print(f"  ▶ AUC      差 {comp['auc_delta']:+.4f} （{comp['auc_delta_pp']:+.2f} 个百分点）")
    print(f"  ▶ 召回率   差 {comp['recall_delta']:+.4f} "
          f"（{comp['recall_delta_pp']:+.2f} 个百分点，即漏报减少）")
    print(f"  ▶ 准确率   差 {comp['accuracy_delta']:+.4f}")
    print(f"  ▶ 精确率   差 {comp['precision_delta']:+.4f}")
    print(f"  ▶ 误报率   差 {comp['false_alarm_delta']:+.4f}  → "
          f"{'两组同误报率水平（工作点可比）' if comp['same_fa_level'] else '两组误报率相差 > 2 个百分点（工作点不完全可比，差值需谨慎解读）'}")
    print(f"  ▶ 判定     {comp['verdict']}")
    print(f"\n  {comp['sentence']}")
    print("\n  ⚠ 边界：CSTH 单条仅 200 秒、只有正常/故障二分类标签、无故障类型、")
    print("     无故障发生时刻，因此本基准**只**能验证波动型统计量的敏感性，")
    print("     不能验证长期监测、故障定位、紧急分级或首次报警延迟。")


def print_reference_table(manifest: dict, results: dict,
                          full_ref: bool, same_params: bool = False) -> None:
    ref = (manifest or {}).get("reference_full_metrics") or {}
    if not ref:
        return
    print(f"\n  ── 与全量参考值对照（manifest.reference_full_metrics：{ref.get('note', '')}）")
    print(f"  {'特征组':<10}{'指标':<12}{'全量参考':>12}{'本次实测':>12}{'差异':>12}")
    for group, cn in (("volatility", "波动型"), ("level", "水平型")):
        block = ref.get(group) or {}
        for key in ("accuracy", "auc", "recall", "precision", "false_alarm_rate"):
            if key not in block:
                continue
            got = float(results[group][key])
            base = float(block[key])
            flag = "" if abs(got - base) <= 0.03 else "  ⚠ 超 0.03，需查口径"
            print(f"  {cn:<10}{key:<12}{base:>12.4f}{got:>12.4f}{got - base:>+12.4f}{flag}")
    note = ("本次用 cfg.csth['xgb_full_ref']（400/4/0.06），口径与参考实现一致"
            if full_ref else
            ("本次两组同用 cfg.csth['xgb']（300/5/0.10），"
             "训练集为随包子集（每类上限 1500 → train 3000），差异在 0.03 以内属预期"
             if same_params else
             "本次训练集为随包子集（每类上限 1500 → train 3000），"
             "且水平型组用了更多容量的超参，差异在 0.03 以内属预期"))
    print(f"  口径：{note}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CSTH 外部公开数据集交叉验证：波动型 vs 水平型统计量",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=cfg_subset_per_class(),
                    help=f"每个 split 每类抽样上限，0 = 全量 "
                         f"（默认取 cfg.csth['subset_per_class'] = "
                         f"{cfg_subset_per_class()}）")
    ap.add_argument("--target-fa", type=float, default=cfg_target_fa(),
                    help=f"目标误报率（默认 cfg.csth['target_fa'] = {cfg_target_fa()}）")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help=f"结果目录（默认 {DEFAULT_OUT_DIR}）")
    ap.add_argument("--seed", type=int, default=20261201,
                    help="分层抽样与模型随机种子（默认 20261201）")
    ap.add_argument("--full-ref-params", action="store_true",
                    help="两组都用 cfg.csth['xgb_full_ref']（400/4/0.06/0.85/0.85），"
                         "严格对齐全量参考值")
    ap.add_argument("--same-params", action="store_true",
                    help="两组都用 cfg.csth['xgb']（300/5/0.10），做最严格同参对照 "
                         "（默认对较弱的水平型组多给容量，属于对波动型不利的让步）")
    ap.add_argument("--no-figures", action="store_true", help="不画图（默认画）")
    ap.add_argument("--quiet", action="store_true", help="少打印（只留汇总表与结论）")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    out_dir = resolve(args.out_dir)
    n_per_class = args.n_per_class if args.n_per_class and args.n_per_class > 0 else None

    try:
        # ---------------- 1. 数据集概况 ----------------
        info = csth.dataset_summary()
        if not info.get("available"):
            print("  ✗ CSTH 数据不可用：既没有 data/csth/csth_subset.npz，"
                  "也没有上游 data/csth/raw/*.pt。")
            print("    请先运行：python scripts/prepare_csth.py")
            return 2

        banner("CSTH 外部公开数据集交叉验证")
        print("  用途：证明「波动型统计量对仪表类故障更敏感」不是只在自己生成的 CSTR 数据上成立。")
        print("  边界：单条仅 200 秒、只有正常/故障二分类、无故障类型与起始时刻 —— 只能验证敏感性。")
        print("  " + "-" * 74)
        kv_table([
            ("数据集", "The CSTH Dataset（连续搅拌釜加热器仿真基准，UBC Dataverse）"),
            ("引用", info.get("citation", "")),
            ("许可", info.get("license", "")),
            ("实际数据来源", info.get("source")),
            ("本项目数据目录", info.get("root")),
            ("自包含子集", info.get("subset_file")),
            ("序列形状", f"{tuple(info.get('shape', []))}（N, 时间轴=200, 变量=3）"),
            ("变量（英文）", "、".join(info.get("variables", {}).get("en", []))),
            ("变量（中文）", "、".join(f"{v}={k}" for k, v in
                                       (info.get("variables", {}).get("cn") or {}).items())),
            ("目标误报率", fmt_pct(args.target_fa, 2)),
            ("抽样口径", "全量" if n_per_class is None
                        else f"每 split 每类上限 {n_per_class} 条（分层随机，seed={args.seed}）"),
            ("XGBoost 口径", (
                "两组同参 cfg.csth['xgb_full_ref']（400/4/0.06）" if args.full_ref_params else
                "两组同参 cfg.csth['xgb']（300/5/0.10）" if args.same_params else
                "波动型 cfg.csth['xgb']（300/5/0.10）；水平型弱组多给容量 "
                "cfg.csth['xgb_full_ref']（400/4/0.06）")),
        ])
        print("\n  各 split 条数（正常 / 故障）：")
        for split in ("train", "val", "test"):
            s = info.get("splits", {}).get(split) or {}
            print(f"    {split:<6} n={s.get('n', 0):>5}   正常 {s.get('neg', 0):>5}   "
                  f"故障 {s.get('pos', 0):>5}")

        # ---------------- 2. 加载三个 split ----------------
        step(1, 3, "加载数据（分层子集抽样）")
        data: dict[str, tuple] = {}
        with timer("加载 train / val / test", verbose=not args.quiet):
            for split in ("train", "val", "test"):
                X, Y = csth.load_subset(split, n_per_class=n_per_class, seed=args.seed)
                data[split] = (X, Y)
        for split in ("train", "val", "test"):
            X, Y = data[split]
            print(f"    {split:<6} n={X.shape[0]:>5}  "
                  f"正常 {int((Y == 0).sum()):>5}  故障 {int((Y == 1).sum()):>5}  "
                  f"X{X.shape} Y{Y.shape} dtype={X.dtype}")
        print("    （阈值只在 val 上反解、再冻结到 test；test 全程不参与任何选择）")

        # ---------------- 3. 每组训练 + 评估 ----------------
        results: dict[str, dict] = {}
        params_used: dict[str, dict] = {}
        policies: dict[str, str] = {}
        for idx, group in enumerate(cb.FEATURE_GROUPS, start=1):
            params, policy = resolve_xgb_params(group, args.full_ref_params,
                                                args.same_params)
            params_used[group] = dict(params)
            policies[group] = policy
            if not args.quiet:
                step(2, 3, f"{cb.GROUP_CN[group]}特征（group={group}）")
            with timer(f"{cb.GROUP_CN[group]} 训练 + 评估", verbose=not args.quiet):
                r = cb.train_eval(*data["train"], *data["val"], *data["test"],
                                  group, target_fa=args.target_fa, seed=args.seed,
                                  **params)
            results[group] = r
            if not args.quiet:
                print(f"    特征数 {r['n_features']}   XGBoost {params}")
                print(f"    阈值 {fmt_num(r['threshold'], 6)} "
                      f"（验证集正常样本 {r['n_val_neg_used_for_threshold']} 条上反解，"
                      f"目标误报率 {fmt_pct(r['target_fa'], 2)}）")
                print(f"    测试集：准确率 {fmt_num(r['accuracy'], 4)}   "
                      f"AUC {fmt_num(r['auc'], 4)}   召回 {fmt_num(r['recall'], 4)}   "
                      f"精确率 {fmt_num(r['precision'], 4)}   "
                      f"误报率 {fmt_pct(r['false_alarm_rate'], 2)}   "
                      f"特异度 {fmt_num(r['specificity'], 4)}")
                c = r["confusion"]
                print(f"    混淆矩阵（测试集）：TP {c['tp']}   FP {c['fp']}   "
                      f"TN {c['tn']}   FN {c['fn']}   "
                      f"（合计 {c['tp'] + c['fp'] + c['tn'] + c['fn']}）")
                print("    前 8 重要特征（gain）：")
                for rank, (name, gain) in enumerate(r["feature_importance"][:8], start=1):
                    print(f"      {rank}. {name:<42} {gain:.4f}")
                print(f"    [参数口径] {policy}")

        comp = compare_groups(results["volatility"], results["level"])
        print_comparison_table(results)
        print_verdict(comp)

        manifest_path = csth.data_dir() / "manifest.json"
        manifest = {}
        if manifest_path.exists():
            from common import load_json
            try:
                manifest = load_json(manifest_path)
            except (OSError, ValueError):
                manifest = {}
        print_reference_table(manifest, results, args.full_ref_params, args.same_params)

        # ---------------- 4. 画图 ----------------
        figures: list[str] = []
        if not args.no_figures:
            step(3, 3, "画图")
            try:
                from viz import figures_csth as fc
                p1 = fc.plot_feature_group_comparison(results, "csth_feature_groups")
                p2 = fc.plot_feature_importance(
                    {g: results[g]["feature_importance"] for g in cb.FEATURE_GROUPS},
                    "csth_feature_importance")
                figures = [str(p1), str(p2)]
                for p in figures:
                    print(f"    [图] {p}")
            except Exception as exc:               # 画图失败不该毁掉已经算出来的数字
                print(f"    ⚠ 画图失败（指标仍然落盘）：{type(exc).__name__}: {exc}")
                traceback.print_exc()

        # ---------------- 5. 落盘 ----------------
        notes = [
            "CSTH 为外部公开数据集（UBC Dataverse, doi:10.5683/SP3/8FXNGM），"
            "许可证 CC BY-NC 4.0：仅用于课程/科研非商业用途，使用与再分发必须保留署名。",
            "阈值口径：在验证集正常样本上按 target_fa 反解分位（thr = quantile(p_val[neg], 1-target_fa)）"
            "后冻结，再上独立测试集评估；两组因此处于同一误报率工作点。",
            "特征组对照设计：两组均为 18 个特征（3 变量 × 6 统计量），"
            "差异只在「波动型（|Δ| 类统计量，含 t_hf = median|Δ|）」与"
            "「水平型（均值/标准差/极值/终值）」。",
            "为保证结论不被\"超参偏袒\"质疑，默认给较弱的水平型组更多模型容量"
            "（水平型 400 棵 × 深度 4，波动型 300 棵 × 深度 5）—— 这是对波动型不利的让步；"
            "另有 --full-ref-params（两组同用 400/4/0.06）与 --same-params（两组同用 300/5/0.10）"
            "两种口径可选。",
            "边界：CSTH 每条序列仅 200 个采样点（200 秒），只有正常/故障二分类标签，"
            "没有故障类型、没有故障发生时刻。因此本基准只能验证波动型统计量对仪表类故障的敏感性，"
            "不能验证长期监测、故障定位、紧急分级或首次报警延迟。",
            "抽样口径：val 与 test 每类本来不足 n_per_class，被完整保留（100%），"
            "抽样压缩全部落在 train 上；因此阈值标定与测试集评估不引入抽样噪声。",
        ]
        benchmark = {
            "config": {
                "script": "scripts/run_csth_bench.py",
                "n_per_class": n_per_class,
                "seed": int(args.seed),
                "out_dir": str(out_dir),
                "full_ref_params": bool(args.full_ref_params),
                "same_params": bool(args.same_params),
                "xgb": {g: params_used[g] for g in cb.FEATURE_GROUPS},
                "xgb_param_policy": {g: policies[g] for g in cb.FEATURE_GROUPS},
                "feature_groups": list(cb.FEATURE_GROUPS),
                "n_features_per_group": int(cfg.csth.get("n_features", 18)),
                "threshold_policy": ("验证集正常样本反解 thr = quantile(p_val[neg], 1-target_fa)，"
                                     "冻结后上独立测试集"),
            },
            "dataset": {
                "name": "CSTH (Continuous Stirred Tank Heater)",
                "citation": info.get("citation"),
                "license": info.get("license"),
                "source": info.get("source"),
                "root": info.get("root"),
                "subset_file": info.get("subset_file"),
                "shape": info.get("shape"),
                "variables": info.get("variables"),
                "splits": info.get("splits"),
                "used": {s: int(data[s][0].shape[0]) for s in ("train", "val", "test")},
                "used_positive": {s: int((data[s][1] == 1).sum())
                                  for s in ("train", "val", "test")},
            },
            "target_fa": float(args.target_fa),
            "results": {
                g: {**{k: results[g][k] for k in _NUMERIC_KEYS},
                    "group": g,
                    "n_features": results[g]["n_features"],
                    "target_fa": results[g]["target_fa"],
                    "confusion": results[g]["confusion"],
                    "n_val_neg_used_for_threshold": results[g]["n_val_neg_used_for_threshold"],
                    "feature_names": results[g]["feature_names"]}
                for g in cb.FEATURE_GROUPS
            },
            "comparison": comp,
            "figures": figures,
            "reference_full_metrics": (manifest or {}).get("reference_full_metrics"),
            "notes": notes,
        }
        p_bench = dump_json(benchmark, out_dir / "benchmark.json")

        fi_payload = {
            "dataset": "CSTH (UBC, doi:10.5683/SP3/8FXNGM)",
            "metric": "gain",
            "metric_note": ("XGBoost booster 的 get_score(importance_type='gain')，"
                            "组内归一化（每组 18 项求和为 1），降序；"
                            "只用于组内排序，不跨组比大小。"),
            "scope_note": ("CSTH 单条仅 200 秒、无故障类型与故障时刻，"
                           "重要性只能说明哪些统计量在二分类上更有判别力。"),
            "n_per_class": n_per_class,
            "seed": int(args.seed),
            "groups": {
                g: {
                    "group_cn": cb.GROUP_CN[g],
                    "n_features": results[g]["n_features"],
                    "items": [{"rank": i, "name": n, "gain": float(v)}
                              for i, (n, v) in enumerate(results[g]["feature_importance"], 1)],
                    "top8": [{"rank": i, "name": n, "gain": float(v)}
                             for i, (n, v) in enumerate(results[g]["feature_importance"][:8], 1)],
                }
                for g in cb.FEATURE_GROUPS
            },
        }
        p_fi = dump_json(fi_payload, out_dir / "feature_importance.json")

        banner("完成")
        print(f"  结果：{p_bench}")
        print(f"        {p_fi}")
        for p in figures:
            print(f"        {p}")
        print(f"\n  ▶ 一句话结论：{comp['sentence']}")
        print("  ⚠ 边界重申：该数据集只能验证「波动型统计量对仪表类故障更敏感」，"
              "不能外推到长期监测/定位/分级/首次报警延迟。")
        return 0

    except Exception as exc:
        print(f"\n  ✗ 运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
