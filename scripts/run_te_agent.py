# scripts/run_te_agent.py
"""TE 故障诊断「应用层」闭环演示：一条轨迹 CSV 进，一份带来源标注的报告出。

设计原则（整个项目的骨架就在这一句上）
    数值模型只负责「算」，语言模型只负责「说」。
    * 「算」= 正常动态残差模型给类别与未校准决策分数，物理52变量正常训练参照给异常变量清单；
      这部分是确定性、可复现、可核对的，写进 diagnosis.json。
    * 「说」= 本地大模型把上面的结构化结论翻译成工程语言的自然语言诊断与
      操作建议；这部分只允许引用「算」已经给出的变量，多说一个字都不行。
    两者之间隔着 fail-closed 校验：模型输出不合格就整段退回规则兜底，
    并在正文后打上 ［来源：规则兜底 · 原因：…］ 标注，绝不静默糊过去。

闭环七步
    1. 载入冻结高级模型与物理52变量正常训练参照
    2. 读取冻结 NPZ 轨迹，或读取严格 52 个物理变量的自备 CSV
    3. 滑窗 → 正常动态创新残差 → XGBoost → 因果 EWMA → 取最新完成窗口
    4. 同一窗口与正常基准逐变量比对，给出偏离最大的 Top-K 异常变量
    5. 算出整条轨迹的逐窗决策分数曲线（落盘，供报告画图）
    6. 调本地 Ollama 生成诊断推理与操作建议（不可用则自动降级，可观察）
    7. 落盘 report.md / diagnosis.json / confidence_curve.csv

用法
    python scripts/run_te_agent.py --no-llm
    python scripts/run_te_agent.py --file path/to/physical52.csv
    python scripts/run_te_agent.py --conf 0.8 --out results/te_agent
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from config import cfg                                    # noqa: E402
from common import banner, dump_json, ensure_dir, fmt_pct, kv_table, resolve, step, timer, write_text  # noqa: E402
from dataio import te_rieth as te                         # noqa: E402
from features.te_window import (attach_variable_names, text_summary, vectorize,
                                window_features, top_anomalous_vars)  # noqa: E402
from models import te_xgb as M                            # noqa: E402
from models.te_advanced import AdvancedTEModel            # noqa: E402
from models.te_explanation import ExplanationReference    # noqa: E402
from reporting import narrative as N                      # noqa: E402

DEFAULT_CASE = "IDV1_r026"
DEFAULT_MODEL_DIR = "results/models/te_advanced"
DEFAULT_BASELINE_DIR = "results/models/te_explanation"


def enrich_variable_names(rows: list[dict]) -> list[dict]:
    """给异常变量清单补上中文测点名（``variable_name`` 变成 ``Var_3（E进料流量）``）。

    数值层只认识 ``Var_1..Var_52``；中文映射放在 ``narrative.VARIABLE_META``，
    属于「说」的那一侧，所以这一步放在应用层做，不污染模型层。
    """
    mapping = {}
    for i, name in enumerate(te.variable_names(), start=1):
        var = f"Var_{i}"
        mapping[var] = {"name": name, "var": var}
    mapping.update(N.VARIABLE_META)
    return attach_variable_names(rows, mapping)


# =============================================================================
# 1. 选轨迹：默认从 data/te_advanced_test 读取正确的物理 52 变量
# =============================================================================

def pick_case(file_arg: str | None) -> "te.TeriCase":
    """把 --file 解析成一个 TeriCase。

    接受三种写法：
        data/te_rieth/test/Fault_IDV1_r001.csv   （带目录的完整相对路径）
        Fault_IDV1_r001.csv                      （只有文件名）
        省略 → 默认取 test 里的 Fault_IDV1_r001.csv
    """
    wanted = Path(file_arg).name if file_arg else DEFAULT_CASE
    cases = te.list_cases("test")
    if not cases:
        raise SystemExit(
            f"data/te_rieth/test 下没读到任何用例，请先跑 scripts/fetch_te_dataset.py。"
            f"数据集根目录解析结果：{te.dataset_root()}"
        )
    hits = [c for c in cases if c.path.name == wanted]
    if not hits:
        names = "、".join(sorted({c.path.name for c in cases})[:4])
        raise SystemExit(f"test 里找不到轨迹文件 {wanted}。例如可用：{names} …")
    return hits[0]


def load_advanced_case(file_arg: str | None, fault: int, run: int,
                       fault_namer: "ExplanationReference"):
    """默认读取随包冻结测试集；传 --file 时读取自备CSV。"""
    if file_arg:
        path = resolve(file_arg)
        frame = pd.read_csv(path)
        meta = {"_run_id", "_sample", "run", "sample", "simulationRun", "faultNumber"}
        cols = [c for c in frame.columns if str(c) not in meta]
        if len(cols) != 52:
            raise SystemExit(f"自备CSV必须含52个物理过程变量，实际为 {len(cols)}")
        arr = frame[cols].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
        if len(arr) < 100 or not np.isfinite(arr).all():
            raise SystemExit("自备CSV至少需100行有限数值")
        case = SimpleNamespace(path=path, split="custom", tag=path.stem, fault=-1,
                               fault_name="未知（自备轨迹）", n_rows=len(arr), onset=0)
        return case, arr

    dataset = ROOT / "data/te_advanced_test"
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    entry = next((e for e in manifest["files"] if int(e["fault"]) == fault), None)
    if entry is None:
        raise SystemExit(f"冻结测试集中没有 IDV{fault}")
    path = dataset / entry["file"]
    with np.load(path) as stored:
        indices = np.flatnonzero(stored["runs"].astype(int) == run)
        if not len(indices):
            raise SystemExit(f"冻结测试集中没有 IDV{fault} run{run}")
        raw = stored["values"][int(indices[0])].astype(np.float64)
    arr = raw[160:]
    case = SimpleNamespace(path=path, split="test", tag=f"IDV{fault}_r{run:03d}", fault=fault,
                           fault_name=fault_namer.fault_name(fault), n_rows=len(raw), onset=160)
    return case, arr


def advanced_analysis(model: AdvancedTEModel, explainer: "ExplanationReference",
                      arr: np.ndarray, conf: float, top_k: int) -> tuple[dict, pd.DataFrame]:
    """高级模型负责分类；正常训练物理52变量参照定位同一窗口的统计偏离。"""
    matrix = model.predict_matrix(arr)
    scores = np.asarray(matrix["decision_scores"], dtype=np.float64)
    starts = np.asarray(matrix["starts"], dtype=int)
    if not len(starts):
        return {"ok": False, "error": "轨迹不足一个完整100点窗口"}, pd.DataFrame()
    # 因果EWMA需要按时序使用，因此用最新完成窗口作为当前结论。
    idx = len(starts) - 1
    pred = int(scores[idx].argmax())
    order = np.argsort(-scores[idx])[:3]
    fi = {
        "fault_id": pred,
        "fault_name": explainer.fault_name(pred),
        "confidence": float(scores[idx, pred]),
        "is_confident": bool(scores[idx, pred] >= conf),
        "calibrated": False,
        "score_type": "未校准决策分数",
        "top3_probas": [{"id": int(i), "name": explainer.fault_name(int(i)),
                          "prob": float(scores[idx, i])} for i in order],
    }
    feats, feature_starts = window_features(arr, 100, 50)
    if not np.array_equal(starts, feature_starts):
        raise ValueError("高级模型与异常定位的窗口起点不一致")
    anomalous = top_anomalous_vars(
        feats[idx], explainer.baseline, top_k=top_k,
        shift_z_threshold=float(cfg.te.shift_z_threshold),
        trend_ratio_threshold=float(cfg.te.trend_ratio_threshold),
    )
    curve_rows = []
    for i, start in enumerate(starts):
        fault_id = int(scores[i].argmax())
        curve_rows.append({
            "start_row": int(start), "fault_id": fault_id,
            "fault_name": explainer.fault_name(fault_id),
            "confidence": round(float(scores[i, fault_id]), 6),
            "normal_prob": round(float(scores[i, 0]), 6),
            "is_confident": bool(scores[i, fault_id] >= conf),
        })
    res = {
        "ok": True,
        "fault_info": fi,
        "anomalous_vars": anomalous,
        "best_window": {"start_row": int(starts[idx]), "window_size": 100,
                        "n_windows_scanned": int(len(starts)), "selection": "latest_complete"},
        "window_confidence": scores.tolist(),
    }
    return res, pd.DataFrame(curve_rows)


# =============================================================================
# 2. 逐窗判定得分曲线
# =============================================================================

def confidence_curve(model: "M.TEFaultModel", arr: np.ndarray) -> pd.DataFrame:
    """整条轨迹滑窗 → 每个窗口的 top-1 类别、判定得分与被判为正常的概率。

    这条曲线就是报告里那张「逐窗判定得分」图的数据源：
    x 轴是窗口起点采样点，y 轴是该窗口 top-1 的校准后概率。
    """
    ws = int(model.baseline["window_size"])
    st = int(model.baseline["step_size"])
    feats, starts = window_features(arr, ws, st)
    if feats.shape[0] == 0:
        return pd.DataFrame(columns=["start_row", "fault_id", "fault_name",
                                     "confidence", "normal_prob", "is_confident"])
    proba = model.predict_proba(vectorize(feats))
    best = proba.argmax(axis=1)
    rows = []
    for i in range(feats.shape[0]):
        rows.append({
            "start_row": int(starts[i]),
            "fault_id": int(best[i]),
            "fault_name": model.fault_name(int(best[i])),
            "confidence": round(float(proba[i, best[i]]), 6),
            "normal_prob": round(float(proba[i, 0]), 6),
            "is_confident": bool(proba[i, best[i]] >= cfg.te.confidence_threshold),
        })
    return pd.DataFrame(rows)


def curve_digest(curve: pd.DataFrame, onset_row: int | None = None) -> dict:
    """把判定得分曲线压成几个能给报告用的数字。"""
    if curve.empty:
        return {"n_windows": 0}
    conf = curve["confidence"].to_numpy(dtype=float)
    # 判为正常工况的窗口占比：现场最关心「有多少时间在误报」
    normal_share = float((curve["fault_id"] == 0).mean())
    top = curve.loc[curve["confidence"].idxmax()]
    out = {
        "n_windows": int(len(curve)),
        "confidence_mean": float(conf.mean()),
        "confidence_max": float(conf.max()),
        "confidence_min": float(conf.min()),
        "normal_decision_windows": int((curve["fault_id"] == 0).sum()),
        "normal_decision_share": normal_share,
        "peak_start_row": int(top["start_row"]),
        "peak_fault_name": str(top["fault_name"]),
        "peak_confidence": float(top["confidence"]),
        "majority_fault_id": int(curve["fault_id"].mode().iloc[0]),
        "majority_share": float((curve["fault_id"] == curve["fault_id"].mode().iloc[0]).mean()),
    }
    if onset_row is not None:
        # 窗口起点 >= 故障引入点 才算是「看到故障之后」的判断
        after = curve[curve["start_row"] >= int(onset_row)]
        if not after.empty:
            out["windows_after_onset"] = int(len(after))
            out["confidence_mean_after_onset"] = float(after["confidence"].mean())
            out["first_confident_start_row"] = (
                int(after.loc[after["is_confident"], "start_row"].iloc[0])
                if bool(after["is_confident"].any()) else None
            )
    return out


# =============================================================================
# 3. 报告排版
# =============================================================================

def _disp_width(text: str) -> int:
    """中日韩字符按 2 列算的显示宽度，用于等宽控制台里对齐。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: str, width: int) -> str:
    """按显示宽度左对齐补空格；超宽就截断到刚好放得下。"""
    s = str(text)
    while _disp_width(s) > width and len(s) > 1:
        s = s[:-1]
    return s + " " * max(0, width - _disp_width(s))


def build_report(case, arr, res, curve, summary, reasoning, advice, llm_note,
                 conf_threshold: float, elapsed: float, model_dir: str) -> str:
    fi = res["fault_info"]
    av = res["anomalous_vars"]
    dg = curve_digest(curve, onset_row=0)
    top_k = len(av)
    ws = res["best_window"]["window_size"]

    L = []
    L.append("=" * 66)
    L.append(" " * 18 + "TE 过程故障诊断报告")
    L.append("=" * 66)
    L.append("")
    L.append(f"轨迹文件    ：{case.path.name}")
    L.append(f"用例标识    ：{case.split} / {case.tag}（{case.fault_name}）")
    L.append(f"载入行数    ：{arr.shape[0]} 行 × {arr.shape[1]} 个过程变量")
    L.append(f"原始行数    ：{case.n_rows} 行（读取时已切掉前 {case.onset} 行正常工况）")
    L.append(f"模型目录    ：{model_dir}")
    L.append(f"窗口长度    ：{ws} 采样点，扫描 {res['best_window']['n_windows_scanned']} 个窗口")
    L.append(f"判定得分阈值  ：{conf_threshold:.2f}")
    L.append(f"整条耗时    ：{elapsed:.2f} s")
    L.append("")
    L.append("【故障分类】")
    L.append(f"  类型    : {fi['fault_name']}")
    L.append(f"  决策分数: {fi['confidence']:.1%}（未做外部概率校准）")
    L.append(f"  状态    : {'✅ 达到复核阈值' if fi['is_confident'] else '⚠ 需人工复核'}")
    L.append("")
    L.append("  Top-3 判定得分：")
    for item in fi.get("top3_probas", []):
        L.append(f"    {item['name']:<22} {item['prob']:.1%}")
    L.append("")
    L.append(f"【关键异常变量】（异常得分 Top-{top_k}，取值窗口起点 "
             f"{res['best_window']['start_row']}）")
    L.append(f"  {_pad('测点', 24)}{'得分':>7}{'水平':>7}{'走向':>9}"
             f"{'窗口均值':>13}{'基准均值':>13}")
    for v in av:
        L.append(f"  {_pad(v.get('variable_name') or v['variable'], 24)}"
                 f"{v['anomaly_score']:>7.2f}{v.get('shift', '—'):>7}"
                 f"{v.get('trend', '—'):>9}"
                 f"{v['mean']:>13.5f}{v.get('baseline_mean', 0.0):>13.5f}")
    L.append("")
    L.append("【逐窗判定得分摘要】")
    if dg.get("n_windows"):
        L.append(f"  扫描窗口数        : {dg['n_windows']}")
        L.append(f"  判定得分 均值/最大/最小: {dg['confidence_mean']:.1%} / "
                 f"{dg['confidence_max']:.1%} / {dg['confidence_min']:.1%}")
        L.append(f"  峰值窗口          : 起点 {dg['peak_start_row']} → "
                 f"{dg['peak_fault_name']}（{dg['peak_confidence']:.1%}）")
        L.append(f"  判为正常工况的窗口: {dg['normal_decision_windows']} / {dg['n_windows']}"
                 f"（{fmt_pct(dg['normal_decision_share'])}）")
        if "confidence_mean_after_onset" in dg:
            L.append(f"  故障引入后平均判定得分: {dg['confidence_mean_after_onset']:.1%}"
                     f"（{dg['windows_after_onset']} 个窗口）")
            first = dg.get("first_confident_start_row")
            L.append(f"  首个达阈值的已载入窗口起点: {first if first is not None else '无'}"
                     f"（源轨迹已切除前 {case.onset} 点）")
    else:
        L.append("  轨迹太短，切不出一个窗口。")
    L.append("")
    L.append("【结构化数据摘要】（交给语言模型的上下文原文）")
    for line in summary.splitlines():
        L.append(f"  {line}")
    L.append("")
    L.append("─" * 66)
    L.append("【AI 诊断推理】")
    L.append(reasoning)
    L.append("")
    L.append("─" * 66)
    L.append("【操作建议】")
    L.append(advice)
    L.append("")
    L.append("─" * 66)
    L.append("【来源与校验】")
    L.append(f"  数值结论来源: 正常动态残差 + XGBoost + 因果EWMA（results/models/te_advanced）")
    L.append(f"  异常变量来源: 正常工况窗口基准库（仅用于解释，不决定故障类别）")
    L.append(f"  语言文本来源: {llm_note}")
    L.append("  校验机制    : fail-closed —— 生成文本必须包含全部规定字段，")
    L.append("                且引用的变量必须出现在上面的异常变量清单里，")
    L.append("                否则整段退回规则兜底并在文末标注原因。")
    L.append("  口径声明    : 本条为单条轨迹的演示，不构成任何统计成绩；")
    L.append("                样本内准确率不作结论，成绩只看独立测试集。")
    L.append("=" * 66)
    return "\n".join(L)


# =============================================================================
# 4. 主流程
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="TE 故障诊断应用层闭环：一条轨迹 → 分类 + 异常定位 + 自然语言诊断",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--file", default=None,
                    help=f"自备TE轨迹 CSV（默认取冻结测试集 {DEFAULT_CASE}）")
    ap.add_argument("--fault", type=int, default=1, help="默认演示的故障类别")
    ap.add_argument("--run", type=int, default=26, help="默认演示的轨迹编号")
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="模型产物目录")
    ap.add_argument("--baseline-model", default=DEFAULT_BASELINE_DIR,
                    help="用于变量偏离解释的物理52变量训练正常参照")
    ap.add_argument("--no-llm", action="store_true", help="只跑数值分类，不调用语言模型")
    ap.add_argument("--out", default=str(cfg.paths.te_agent), help="输出根目录")
    ap.add_argument("--conf", type=float, default=float(cfg.te.confidence_threshold),
                    help="判定得分阈值，低于该值标记为需人工复核")
    args = ap.parse_args()

    # 路径统一在这里解析一次，后面全用绝对路径，避免二次 resolve 把相对路径拼错
    model_dir = resolve(args.model)
    baseline_dir = resolve(args.baseline_model)
    out_root = resolve(args.out)

    banner("TE 故障诊断应用层闭环")
    t_all = time.perf_counter()

    # ---- 阶段 1：载入模型 ----
    step(1, 6, "载入模型产物")
    if not (model_dir / "model_manifest.json").exists():
        raise SystemExit(
            f"高级模型产物不存在：{model_dir / 'model_manifest.json'}"
        )
    model = AdvancedTEModel.load(model_dir)
    explainer = ExplanationReference.load(baseline_dir)
    kv_table([
        ("模型目录", model_dir),
        ("特征配置", model.profile),
        ("窗口长度", 100),
        ("窗口步长", 50),
        ("正常决策权重", model.recipe["normal_weight"]),
        ("因果 EWMA", model.recipe["ewma"]),
    ], indent="    ")

    # ---- 阶段 2：选并读轨迹 ----
    step(2, 6, "读取轨迹")
    case, arr = load_advanced_case(args.file, args.fault, args.run, explainer)
    print(f"    {case.path.name}：{arr.shape[0]} 行 × {arr.shape[1]} 列"
          f"（{case.tag}，真实类别 {case.fault_name}）")
    if arr.shape[1] != 52:
        raise SystemExit(f"变量数不匹配：数据 {arr.shape[1]} 列，模型期望 52 列")

    # ---- 阶段 3：滑窗分类 + 异常变量定位 ----
    step(3, 6, "滑窗分类与异常变量定位")
    with timer("    分析", verbose=False) as t:
        res, curve = advanced_analysis(model, explainer, arr, args.conf,
                                       int(cfg.te.top_k_variables))
    if not res.get("ok"):
        raise SystemExit(f"分析失败：{res.get('error')}")
    print(f"    耗时 {t.elapsed:.2f} s；扫描 {res['best_window']['n_windows_scanned']} 个窗口")
    # 补中文测点名：后面报告、JSON、交给语言模型的摘要都用这一份
    res["anomalous_vars"] = enrich_variable_names(res["anomalous_vars"])
    fi = res["fault_info"]
    print(f"    结论：{fi['fault_name']}  判定得分 {fi['confidence']:.1%}"
          f"  {'达到复核阈值' if fi['is_confident'] else '需人工复核'}")

    # ---- 阶段 4：逐窗判定得分曲线 ----
    step(4, 6, "计算逐窗判定得分曲线")
    dg = curve_digest(curve, onset_row=0)
    print(f"    {dg['n_windows']} 个窗口；均值 {dg['confidence_mean']:.1%}，"
          f"峰值 {dg['confidence_max']:.1%}")

    # ---- 阶段 5：语言模型 ----
    step(5, 6, "生成自然语言诊断与操作建议")
    summary = text_summary(fi, res["anomalous_vars"])
    if args.no_llm:
        # 显式跳过语言模型：直连 narrative 的规则兜底函数，完全不触网。
        # 兜底文本自带 ［来源：规则兜底 · … ］ 之外的独立来源行，见 _with_source。
        reasoning = N.fallback_diagnosis(fi, res["anomalous_vars"])
        reasoning += "\n\n［来源：规则兜底 · 原因：显式 --no-llm，未调用语言模型］"
        advice = N.fallback_advice(reasoning)
        advice += "\n\n［来源：规则兜底 · 原因：显式 --no-llm，未调用语言模型］"
        llm_note = "显式 --no-llm，未调用语言模型，正文为规则兜底"
    else:
        health = N.llm_health()
        print(f"    本地模型：{health['model']}  可用={health['available']}")
        print(f"    {health['note']}")
        with timer("    诊断推理 + 操作建议", verbose=False) as t_llm:
            reasoning = N.diagnosis_reasoning(fi, res["anomalous_vars"], summary)
            advice = N.generate_advice(reasoning, summary)
        print(f"    耗时 {t_llm.elapsed:.1f} s")
        llm_note = (f"local-ollama · {health['model']}" if health["available"]
                    else f"规则兜底（本地模型不可用：{health['note']}）")
    for label, text in (("诊断推理", reasoning), ("操作建议", advice)):
        tag = "规则兜底" if "［来源：规则兜底" in text else "本地模型"
        print(f"    {label}：{tag}（{len(text)} 字符）")

    # ---- 阶段 6：落盘 ----
    step(6, 6, "落盘")
    out_dir = ensure_dir(out_root / f"{case.split}_{case.tag}")
    elapsed = time.perf_counter() - t_all
    report = build_report(case, arr, res, curve, summary, reasoning, advice,
                          llm_note, args.conf, elapsed, str(model_dir))
    p_md = write_text(out_dir / "report.md", report)
    curve.to_csv(out_dir / "confidence_curve.csv", index=False, encoding="utf-8")
    curve.rename(columns={"confidence": "decision_score", "normal_prob": "normal_decision_score", "is_confident": "above_review_threshold"}).to_csv(out_dir / "decision_curve.csv", index=False, encoding="utf-8")
    payload = {
        "case": {
            "file": case.path.name, "split": case.split, "tag": case.tag,
            "fault_id": case.fault, "fault_name": case.fault_name,
            "n_rows": case.n_rows, "n_rows_loaded": int(arr.shape[0]),
            "n_vars": int(arr.shape[1]), "onset": case.onset,
        },
        "model_dir": str(model_dir),
        "confidence_threshold": float(args.conf),
        "score_type": "未校准判定得分",
        "explanation_reference": {"directory": str(baseline_dir), "input_contract": explainer.manifest["input_contract"], "training_split": "train", "training_trajectories": 120, "payload_sha256": explainer.manifest["payload_sha256"]},
        "fault_info": fi,
        "anomalous_vars": res["anomalous_vars"],
        "best_window": res["best_window"],
        "window_confidence": res["window_confidence"],
        "curve_digest": dg,
        "textual_summary": summary,
        "llm": {
            "requested": not args.no_llm,
            "health": ({"available": None, "model": str(cfg.llm.model), "note": "显式 --no-llm，未探测或调用本地语言模型"} if args.no_llm else N.llm_health()),
            "diagnosis": reasoning,
            "advice": advice,
        },
        "elapsed_sec": round(elapsed, 3),
        "notes": [
            "本文件是单条轨迹的演示产物，不是统计成绩。",
            "TE统计成绩采用冻结独立测试集18900窗口的98.54%口径。",
        ],
    }
    p_json = dump_json(payload, out_dir / "diagnosis.json")
    for p in (p_md, p_json, out_dir / "confidence_curve.csv"):
        print(f"    {p.relative_to(ROOT)}  ({p.stat().st_size} 字节)")
    print(f"\n总耗时 {elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
