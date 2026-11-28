#!/usr/bin/env python
# scripts/run_cstr_monitor.py
"""案例二：CSTR 机理残差长期监测（检测 / 诊断 / 分级 / 工业指标）。

这条链路只用 `observations.csv`——也就是真实工厂里 DCS 能给你的那些测点。
`truth.csv` / `events.json` / `metadata.json` 只在**离线评分**里出现，
代码里通过"扫描阶段完全不读它们、评估阶段才读"来保证这条边界。

输出（results/cstr_monitor/）：
    results.json              全部指标（标定集/留出集误报、检出、延迟、分级、工作点曲线）
    bias_calibration.json     eta_gap → 开尔文 的系数重新拟合结果
    multifault.json           多故障叠加的通道级评估
    alarms.txt                报警样例全文（人可读）
    state_machine.json        （--state-machine）打开报警状态机的对照结果

用法
    python scripts/run_cstr_monitor.py                       # 用随包回放子集
    python scripts/run_cstr_monitor.py --data data/cstr_full # 用完整数据集
    python scripts/run_cstr_monitor.py --target-fa 1.0 --state-machine
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from common import banner, dump_json, resolve, timer                     # noqa: E402
from config import cfg                                                   # noqa: E402
from dataio import cstr as cdata                                         # noqa: E402
from monitor import cstr_monitor as cm                                   # noqa: E402
from monitor.cstr_channels import (                                      # noqa: E402
    BIAS_K_COEF, CHANNELS, FAULT_CHANNEL, PRIMARY_CHANNEL, N_CHANNELS,
    channel_table, directional_matrix, refit_bias_coefficient)

OUT_DIR = "outputs/cstr_monitor"


def build_parser() -> argparse.ArgumentParser:
    c = cfg.cstr
    sm = c.get("state_machine", {}) or {}
    ap = argparse.ArgumentParser(description="CSTR 机理残差长期监测",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+",
                    default=["data/cstr_subset"],
                    help="轨迹目录（可多个）")
    ap.add_argument("--window", type=int, default=int(c.get("window", 60)))
    ap.add_argument("--step", type=int, default=int(c.get("step", 5)))
    ap.add_argument("--head-min", type=int, default=int(c.get("head_min", 300)))
    ap.add_argument("--base-win-min", type=int, default=int(c.get("base_win_min", 1440)))
    ap.add_argument("--min-hist", type=int, default=int(c.get("min_hist", 36)))
    ap.add_argument("--provisional-thr", type=float,
                    default=float(c.get("provisional_thr", 15.0)))
    ap.add_argument("--target-fa", type=float, default=float(c.get("target_fa", 1.0)))
    ap.add_argument("--target-fa-grid", default=",".join(
        str(x) for x in (c.get("target_fa_grid") or [0.25, 0.5, 1.0, 2.0, 4.0])))
    ap.add_argument("--calib-frac", type=float, default=float(c.get("calib_frac", 0.5)))
    ap.add_argument("--calib-seed", type=int, default=int(c.get("calib_seed", 20260929)))
    ap.add_argument("--gap-merge", type=int, default=int(c.get("gap_merge", 25)))
    ap.add_argument("--min-len", type=int, default=int(c.get("min_len", 3)))
    ap.add_argument("--show-alarms", type=int, default=4, help="打印几条报警样例")
    ap.add_argument("--state-machine", action="store_true",
                    help="打开报警状态机（迟滞 + 抑制），与基线结果做对照")
    ap.add_argument("--no-working-points", action="store_true",
                    help="跳过工作点曲线（省时间）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    # 状态机参数（也可只在 config.yaml 的 cstr.state_machine 里改）
    ap.add_argument("--hysteresis", type=float, default=float(sm.get("hysteresis", 0.8)))
    ap.add_argument("--clear-consecutive", type=int,
                    default=int(sm.get("clear_consecutive", 3)))
    ap.add_argument("--suppression-min", type=float,
                    default=float(sm.get("suppression_min", 15)))
    return ap


def main() -> int:
    args = build_parser().parse_args()
    out_dir = resolve(args.out_dir)
    head = max(12, args.head_min // args.step)
    base_win = max(head + 4, args.base_win_min // args.step)

    banner("案例二：CSTR 机理残差长期监测")
    print("  在线输入：observations.csv（14 个测点）")
    print("  反解通道：" + "、".join(CHANNELS))
    print(f"  窗口 {args.window} min / 步长 {args.step} min / "
          f"基线 {args.base_win_min} min / 尺度预热 {args.head_min} min")
    print(f"  标定与评价按**整条轨迹**划分（种子 {args.calib_seed}，"
          f"标定占 {args.calib_frac:.0%}）——绝不按时间点切")
    print()

    # ------------------------------------------------------------------
    # 1. 发现轨迹
    # ------------------------------------------------------------------
    trajs = cdata.discover([resolve(d) for d in args.data])
    if not trajs:
        print("  ✗ 没找到任何 CSTR 轨迹。先跑：python scripts/gen_cstr_data.py")
        return 2
    normals = [t for t in trajs if t.is_normal]
    faults = [t for t in trajs if not t.is_normal]
    print(f"  发现轨迹 {len(trajs)} 条：正常 {len(normals)} / 故障 {len(faults)}")
    if len(normals) < 4:
        print("  ⚠ 正常轨迹太少，标定/留出集划分不稳定（建议 ≥ 10 条）")
    if not faults:
        print("  ⚠ 没有故障轨迹，只能评估误报。")
    print(f"  数据规模：{sum(t.n_rows for t in trajs):,} 个采样点 / "
          f"{sum(t.hours for t in trajs):.0f} h / "
          f"{sum(t.episodes for t in trajs)} 个故障事件\n")

    calib_tr, hold_tr = cm.split_normal_trajectories(trajs, args.calib_frac, args.calib_seed)
    print(f"  标定集 {len(calib_tr)} 条正常轨迹：{[t.name for t in calib_tr]}")
    print(f"  留出集 {len(hold_tr)} 条正常轨迹：{[t.name for t in hold_tr]}\n")

    # 单故障轨迹与多故障叠加轨迹必须**分开评**：
    #   单故障 episode 里"首报通道对不对"是合法的诊断判据；
    #   多故障时 episode 窗口互相重叠，一个故障的窗口里响的可能是**另一个**
    #   故障的通道，"窗口内有报警/首报通道对"都会把"其实没查出来"记成"查出来了"。
    def _is_multi(t) -> bool:
        md = t.metadata or {}
        return bool(md.get("multi_fault") or md.get("fault_id_is_bitmask"))
    single_ids = {id(t) for t in faults if not _is_multi(t)}
    multi_ids = {id(t) for t in faults if _is_multi(t)}
    print(f"  故障轨迹拆分：单故障 {len(single_ids)} 条 / 多故障叠加 {len(multi_ids)} 条")
    print("  （单故障用事件级判据，多故障用通道级判据——理由见 evaluate_multifault 的注释）\n")

    # ------------------------------------------------------------------
    # 2. 扫描（只读 observations）
    # ------------------------------------------------------------------
    with timer(f"扫描 {len(trajs)} 条轨迹（每窗口反解 {N_CHANNELS} 条通道）", verbose=True):
        scans = [cm.scan_trajectory(t, args.window, args.step, args.head_min)
                 for t in trajs]
    by_name = {s.name: s for s in scans}
    cs = [by_name[t.name] for t in calib_tr]
    hs = [by_name[t.name] for t in hold_tr]
    fs = [by_name[t.name] for t in faults]
    fs_single = [s for s in fs if id(s.traj) in single_ids]
    fs_multi = [s for s in fs if id(s.traj) in multi_ids]

    # ------------------------------------------------------------------
    # 3. 阈值标定（两级：逐通道 Bonferroni → 整体缩放）
    # ------------------------------------------------------------------
    with timer("阈值标定", verbose=True):
        cm.apply_thresholds(scans, args.provisional_thr, base_win, args.min_hist)
        cal = cm.calibrate(cs, target_fa=args.target_fa,
                           provisional_thr=args.provisional_thr,
                           gap_merge=args.gap_merge, min_len=args.min_len)
    print(f"\n  逐通道阈值（倍率 1.00 为准，整体缩放 alpha = {cal.alpha:.2f}）：")
    spread = cal.thr.max() / max(cal.thr.min(), 1e-9)
    for ch, v, v0 in zip(CHANNELS, cal.thr, cal.thr_base):
        print(f"    {ch:<9} {v:>7.2f} σ   （反解值 {v0:>7.2f}）")
    print(f"  ▶ 七条通道的门限跨度 {spread:.0f} 倍 —— 这就是必须逐通道标定的原因。")
    print("     若共用一个阈值，它会被最'毛'的通道（gf_est）顶到十几倍 σ，")
    print("     其余通道再强的信号也被卡死。")
    print(f"  标定集并集误报 {cal.achieved_on_calib:.2f} 次/24h（目标 ≤ {args.target_fa}）\n")

    # ------------------------------------------------------------------
    # 4. 用最终阈值重算 + 评估
    # ------------------------------------------------------------------
    sm = None
    if args.state_machine:
        sm = cm.StateMachineConfig(enabled=True, hysteresis=args.hysteresis,
                                   clear_consecutive=args.clear_consecutive,
                                   suppression_min=args.suppression_min)
        print(f"  报警状态机：开（迟滞退出线 {args.hysteresis}，"
              f"连续 {args.clear_consecutive} 点回落清警，清警后抑制 "
              f"{args.suppression_min} min）")
    cm.apply_thresholds(scans, cal.thr, base_win, args.min_hist, sm)

    fa_calib = cm.false_alarm_table(cs, cal.thr, args.gap_merge, args.min_len)
    fa_hold = cm.false_alarm_table(hs, cal.thr, args.gap_merge, args.min_len)
    fa_all = cm.false_alarm_table(cs + hs, cal.thr, args.gap_merge, args.min_len)

    print("  ── 正常轨迹误报 " + "─" * 62)
    print(f"  {'分组':<10} {'轨迹':>5} {'小时':>8} {'事件':>6} {'次/24h':>9} {'报警点占比':>11}")
    for lab, fa in (("标定集", fa_calib), ("留出集", fa_hold), ("全部", fa_all)):
        print(f"  {lab:<10} {fa['n']:>5} {fa['hours']:>8.0f} {fa['events']:>6} "
              f"{fa['per_24h']:>9.2f} {fa['alarm_frac']:>10.2%}")
    print("\n  ⚠ 事件率和报警点占比必须一起看：一个『一直在响』的检测器")
    print("     事件数反而很少（整条轨迹合并成 1 个事件），单看次/24h 会得出")
    print("     『它比能用的检测器还干净』这种荒唐结论。\n")

    det = cm.evaluate_events(fs_single, cal.thr, args.gap_merge, args.min_len) if fs_single else []
    summ = cm.summarize_detection(det) if det else {}
    det_multi = (cm.evaluate_events(fs_multi, cal.thr, args.gap_merge, args.min_len)
                 if fs_multi else [])
    summ_multi = cm.summarize_detection(det_multi) if det_multi else {}

    if det:
        print("  ── 单故障轨迹：检出与诊断 " + "─" * 52)
        print(f"  {'故障类型':<28} {'事件':>5} {'检出':>6} {'检出率':>8} "
              f"{'延迟中位':>9} {'首次诊断正确':>12}")
        name_cn = {v: k for k, v in _fault_cn().items()}
        for fname, row in sorted(summ["per_fault"].items()):
            print(f"  {name_cn.get(fname, fname):<28} {row['n']:>5} {row['detected']:>6} "
                  f"{row['rate']:>7.1%} {row['median_delay_min']:>8.0f} min "
                  f"{row['diag_ok']:>5}/{row['detected']:<5}")
        print(f"\n  ▶ 总体检出率      : {summ['n_detected']}/{summ['n_events']} "
              f"= {summ['rate']:.1%}")
        print(f"  ▶ 首次报警延迟    : 中位 {summ['median_delay_min']:.0f} min，"
              f"90 分位 {summ['p90_delay_min']:.0f} min，"
              f"最大 {summ['max_delay_min']:.0f} min")
        print(f"  ▶ 首次诊断正确率  : {summ['diag_n']}/{summ['n_detected']} "
              f"= {summ['diag_rate']:.1%}")
        print(f"  ▶ 至少含正确通道  : {summ['any_correct_rate']:.1%}"
              f"（首报那一条通道不一定排在第一位，但只要报出的通道里有对的就说明信息没丢）")
        if summ["severity_corr"] is not None:
            print(f"  ▶ 紧急程度 vs 真实幅度：r = {summ['severity_corr']:.3f}"
                  f"（只在**峰值时刻**、只认**主通道**比较 —— 首报时刻幅度还没成形）")
        print()
    if summ_multi:
        print(f"  多故障叠加轨迹（{len(multi_ids)} 条）事件级检出："
              f"{summ_multi['n_detected']}/{summ_multi['n_events']} "
              f"= {summ_multi['rate']:.1%}，延迟中位 "
              f"{summ_multi['median_delay_min']:.0f} min —— "
              f"诊断质量见下节通道级判据。\n")

    # ------------------------------------------------------------------
    # 5. 工作点曲线
    # ------------------------------------------------------------------
    curve = []
    if not args.no_working_points and fs and cs and hs:
        targets = [float(x) for x in str(args.target_fa_grid).split(",")]
        with timer("工作点曲线", verbose=True):
            curve = cm.working_point_curve(cs, hs, fs, cal.thr_base, targets,
                                           args.gap_merge, args.min_len)
        print("\n  ── 工作点曲线（目标误报 → 留出集实测 / 检出 / 延迟）" + " " * 26)
        print(f"  {'目标/24h':>9} {'alpha':>7} {'实测/24h':>10} {'检出':>12} {'延迟中位':>10}")
        for wp in curve:
            print(f"  {wp['target_fa']:>9.2f} {wp['alpha']:>7.2f} "
                  f"{wp['holdout_per_24h']:>10.2f} "
                  f"{wp['n_detected']:>5}/{wp['n_events']:<6} "
                  f"{wp['median_delay_min']:>9.0f} min")
        worst = min(curve, key=lambda w: w["target_fa"])
        if worst["det_rate"] >= 0.999:
            print(f"\n  ▶ 即使把误报压到 {worst['target_fa']:.2f} 次/24h"
                  f"（约每 {24 / max(worst['target_fa'], 1e-9):.0f} 小时一次），"
                  f"检出率仍 {worst['det_rate']:.1%}。")
        print()

    # ------------------------------------------------------------------
    # 6. 多故障叠加评估（通道级）
    # ------------------------------------------------------------------
    multi = None
    if fs:
        with timer("多故障叠加通道级评估", verbose=True):
            multi = cm.evaluate_multifault(fs, cal.thr, args.gap_merge, args.min_len)
        cl, si = multi["channel_level"], multi["simultaneous"]
        print("\n  ── 多故障叠加（通道级判据，全部故障轨迹）" + " " * 40)
        print(f"  应有事件（活跃故障 × 时刻）: {cl['active_instants']}")
        print(f"  通道级召回                  : {cl['recalled']}/{cl['active_instants']} "
              f"= {cl['recall']:.1%}")
        print(f"  诊断精确率                  : {cl['flagged_correct']}/{cl['flagged_pairs']} "
              f"= {cl['precision']:.1%}")
        print(f"  ≥2 个故障同时活跃的时刻     : {si['instants_2plus']}")
        print(f"    至少报出一个              : {si['any_found']} = {si['any_rate']:.1%}")
        print(f"    **全部同时报出**          : {si['all_found']} = "
              f"{si['all_rate']:.1%}")
        print(f"\n  ▶ 分类器是 n 选 1，这些时刻最多只能报一个故障，"
              f"『全部同时报出』恒为 0；")
        print(f"     机理通道每路独立反解，所以能同时报出 —— 这是结构性差异的实测证据。\n")

    # ------------------------------------------------------------------
    # 7. 误报归因（对齐操作计划）
    # ------------------------------------------------------------------
    attribution = None
    if cs or hs:
        plan_lookup = cm.load_plan_lookup(cs + hs)
        if any(plan_lookup.values()):
            attribution = cm.attribute_false_alarms(cs + hs, plan_lookup, cal.thr,
                                                    args.gap_merge, args.min_len)
            print("  ── 误报归因（对齐授权操作计划变更）" + " " * 44)
            print(f"  误报事件 {attribution['n_false_alarms']} 次，其中与工况切换"
                  f"（±60/120 min 内）重合 {attribution['attributed_to_plan_change']} 次 "
                  f"= {attribution['attributed_frac']:.1%}")
            print(f"  解释不了（需要算法改进）: {attribution['unexplained']} 次\n")

    # ------------------------------------------------------------------
    # 8. 偏置系数重新拟合
    # ------------------------------------------------------------------
    bias_info = None
    if fs_single:
        samples = []
        for sc in fs_single:
            for e in sc.events:
                if e["fault_type"] != "monitor_temperature_bias":
                    continue
                m = (sc.t >= e["start_min"]) & (sc.t <= e["end_min"])
                ii = np.where(m)[0]
                if not len(ii):
                    continue
                k = int(ii[int(np.argmax(np.abs(sc.X[ii, CHANNELS.index("eta_gap")])))])
                truth = cdata.load_truth(sc.traj)
                if truth.empty or "T_sensor_bias_K" not in truth.columns:
                    continue
                tmin = cdata.load_observations(sc.traj)["time_min"].to_numpy(float)
                kk = int(np.argmin(np.abs(tmin - sc.t[k])))
                samples.append((float(sc.X[k, CHANNELS.index("eta_gap")]),
                                float(sc.dT[min(k, len(sc.dT) - 1)]),
                                float(truth["T_sensor_bias_K"].iloc[kk])))
        if samples:
            bias_info = refit_bias_coefficient(samples)
            bias_info["coef_in_config"] = BIAS_K_COEF
            print("  ── 温度计偏置换算系数重新拟合 " + "─" * 46)
            print(f"  样本 {bias_info['n']} 个偏置故障，真实偏置范围 "
                  f"{bias_info['true_range_K'][0]:+.2f} ~ {bias_info['true_range_K'][1]:+.2f} K")
            print(f"  拟合 c = {bias_info['c']:.4f}（首阶理论值 {bias_info['theory_c']:.1f}），"
                  f"R² = {bias_info['r2']:.4f}")
            print(f"  残差：中位 {bias_info['median_abs_err_K']:.3f} K，"
                  f"最大 {bias_info['max_abs_err_K']:.3f} K")
            print(f"  config.yaml 里的取值 {BIAS_K_COEF} —— "
                  f"{'一致' if abs(bias_info['c'] - BIAS_K_COEF) < 0.05 else '⚠ 有偏差，建议更新'}\n")

    # ------------------------------------------------------------------
    # 9. 报警样例
    # ------------------------------------------------------------------
    alarm_text = []
    if det and args.show_alarms > 0:
        print("  ── 报警样例（每条 = 问题所在 + 紧急程度 + 建议）" + " " * 40)
        shown = 0
        for r in det:
            if not r["detected"] or not r["findings"]:
                continue
            txt = cm.format_alarm(r["findings"],
                                  t_min=r["start_min"] + r["delay_min"],
                                  traj=f"{r['traj']}（故障起点后 {r['delay_min']:.0f} min）",
                                  truth=_fault_cn().get(r["fault"], r["fault"]))
            alarm_text.append(txt)
            print(txt)
            shown += 1
            if shown >= args.show_alarms:
                break
        print()

    # ------------------------------------------------------------------
    # 10. 落盘
    # ------------------------------------------------------------------
    result = {
        "config": {
            "data": args.data, "window": args.window, "step": args.step,
            "head_min": args.head_min, "base_win_min": args.base_win_min,
            "min_hist": args.min_hist, "provisional_thr": args.provisional_thr,
            "target_fa": args.target_fa, "gap_merge": args.gap_merge,
            "min_len": args.min_len, "calib_frac": args.calib_frac,
            "calib_seed": args.calib_seed,
            "state_machine": (None if sm is None else {
                "enabled": sm.enabled, "hysteresis": sm.hysteresis,
                "clear_consecutive": sm.clear_consecutive,
                "suppression_min": sm.suppression_min}),
        },
        "dataset": {
            "n_trajectories": len(trajs), "n_normal": len(normals),
            "n_fault": len(faults),
            "n_rows": int(sum(t.n_rows for t in trajs)),
            "hours": float(sum(t.hours for t in trajs)),
            "fault_episodes": int(sum(t.episodes for t in trajs)),
            "calib": [t.name for t in calib_tr],
            "holdout": [t.name for t in hold_tr],
            "n_fault_single": len(single_ids),
            "n_fault_multi": len(multi_ids),
        },
        "channels": channel_table(),
        "calibration": cal.to_dict(),
        "false_alarm": {"calib": fa_calib, "holdout": fa_hold, "all": fa_all},
        "detection": summ,
        "detection_multi": summ_multi,
        "detection_events": _slim_events(det),
        "detection_events_multi": _slim_events(det_multi),
        "working_points": curve,
        "multifault": multi,
        "false_alarm_attribution": attribution,
        "bias_calibration": bias_info,
    }
    dump_json(result, out_dir / "results.json")
    if alarm_text:
        (out_dir / "alarms.txt").write_text("\n\n".join(alarm_text), encoding="utf-8")
    if bias_info:
        dump_json(bias_info, out_dir / "bias_calibration.json")
    if multi:
        dump_json(multi, out_dir / "multifault.json")
    if sm is not None:
        dump_json({"state_machine": {
            "enabled": sm.enabled, "hysteresis": sm.hysteresis,
            "clear_consecutive": sm.clear_consecutive,
            "suppression_min": sm.suppression_min},
            "false_alarm": {"calib": fa_calib, "holdout": fa_hold, "all": fa_all},
            "detection": summ}, out_dir / "state_machine.json")

    banner("完成", "=")
    print(f"  结果：{out_dir.relative_to(ROOT)}\\results.json")
    print(f"        {out_dir.relative_to(ROOT)}\\alarms.txt")
    return 0


def _fault_cn() -> dict:
    """{英文故障名 → 中文名}，用于报警样例抬头。"""
    return {cdata.FAULT_NAMES[i]: cdata.FAULT_ID_CN[i + 1]
            for i in range(len(cdata.FAULT_NAMES))}


def _slim_events(det: list[dict]) -> list[dict]:
    """落盘时去掉逐条 finding 明细（体积），只保留摘要字段。"""
    keep = ("traj", "fault", "start_min", "end_min", "true_severity", "detected",
            "delay_min", "first_channel", "diag_ok", "any_correct",
            "peak_channel", "peak_level", "peak_score", "peak_time_min",
            "severity_pair")
    return [{k: r.get(k) for k in keep} for r in det]


if __name__ == "__main__":
    sys.exit(main())
