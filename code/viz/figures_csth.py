# code/viz/figures_csth.py
"""CSTH 外部公开数据集交叉验证的两张图。

配套脚本：``scripts/run_csth_bench.py``。

* :func:`plot_feature_group_comparison` —— 波动型 vs 水平型 特征组在同一误报率
  工作点下的四项指标分组柱状图。
* :func:`plot_feature_importance` —— 两组各自 gain Top-8 水平条形图。

两张图都自证口径：阈值在**验证集**正常样本上按目标误报率反解后**冻结**，
再上**独立测试集**评估；两组处在同一误报率工作点，因此召回率的差距才是
「波动型统计量对仪表类故障更敏感」这一结论的信息增量。

边界（图脚同样写明）：CSTH 每条序列仅 200 秒、只有正常/故障二分类标签，
没有故障类型与故障发生时刻 —— 本基准只能验证波动型统计量的**敏感性**。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import viz.style as _style
from dataio.csth import VARIABLE_CN
from viz.style import CN, PALETTE, annotate_bar, bottom_note, save

__all__ = [
    "plot_feature_group_comparison",
    "plot_feature_importance",
    "GROUP_LABELS",
    "adapt_feature_importance",
]


def _setup() -> str:
    """调用 `viz.style.setup()` 之后**再补一次**中文字体设置。

    为什么需要这一句
      `style.setup()` 里先调 ``use_chinese_font()``（把 'Microsoft YaHei' 塞到
      ``rcParams['font.sans-serif']`` 最前面），**然后才**执行
      ``plt.style.use('seaborn-v0_8-whitegrid')``。seaborn 系样式自带
      ``font.family`` / ``font.sans-serif`` 定义，应用样式时会把
      ``font.sans-serif`` **整体重置回 ['Arial', 'Liberation Sans',
      'DejaVu Sans', ...]**，于是所有中文都落到 Arial 上，存盘时刷出成片的
      ``UserWarning: Glyph 25351 ... missing from font(s) Arial``，
      图里中文显示为方块。

      `code/viz/style.py` 是既有模块（本任务不允许改动），所以这里在
      ``setup()`` 之后再执行一次 ``use_chinese_font()`` 把中文字体补回去 ——
      它只改 ``font.sans-serif`` 与 ``axes.unicode_minus``，不会破坏 setup
      设好的网格、配色、面板风格。整个函数幂等，重复调用安全。
    """
    font = _style.setup()
    try:
        _style.use_chinese_font()
    except Exception:                      # 字体补丁失败也不该阻断画图
        pass
    return font


#: 特征组的展示名。刻意与 monitor/csth_bench.py 的 ``GROUP_CN`` 逐字一致
#: （``波动型（我们的思路）`` / ``水平型（常规做法）``），这样图里的图例/子图标题
#: 与控制台对照表、落盘 JSON 用的是同一套组名，报告里不会出现两套叫法。
GROUP_LABELS = {
    "volatility": "波动型（我们的思路）",
    "level": "水平型（常规做法）",
}

#: 变量英文名 → 中文（直接复用 dataio.csth.VARIABLE_CN，避免两处名字漂移）。
CN_VARS = dict(VARIABLE_CN)

#: `train_eval` 的 feature_importance 里可能出现的名字 → 数值 的键名。
_NAME_KEYS = ("name", "feature", "key", "label")
_VALUE_KEYS = ("gain", "importance", "value", "score", "gain_norm")
_RANK_KEYS = ("rank", "idx", "index", "order")


# ---------------------------------------------------------------------------
# 宽松适配
# ---------------------------------------------------------------------------

def _coerce_pairs(raw) -> list[tuple[str, float]]:
    """把 ``[(name, gain), ...]`` / ``[{"name":..,"gain":..}, ...]`` 统一成元组列表。"""
    out: list[tuple[str, float]] = []
    for item in raw or []:
        name = value = None
        if isinstance(item, dict):
            for k in _NAME_KEYS:
                if k in item:
                    name = item[k]
                    break
            for k in _VALUE_KEYS:
                if k in item:
                    value = item[k]
                    break
        elif isinstance(item, (list, tuple)):
            # 支持 (name, gain) / (rank, name, gain)
            parts = list(item)
            if len(parts) >= 3 and isinstance(parts[-2], str):
                name, value = parts[-2], parts[-1]
            elif len(parts) >= 2:
                name, value = parts[0], parts[-1]
        if name is None or value is None:
            continue
        try:
            out.append((str(name), float(value)))
        except (TypeError, ValueError):
            continue
    return out


def _unwrap(obj):
    """从单组包装字典里取出真正的条目列表；没有包装键就原样返回。"""
    if isinstance(obj, dict):
        for k in ("items", "features", "importance", "gain", "feature_importance"):
            if k in obj:
                inner = obj[k]
                if isinstance(inner, dict):
                    return [(str(a), float(b)) for a, b in inner.items()
                            if isinstance(b, (int, float))]
                return inner
    return obj


def adapt_feature_importance(fi) -> dict:
    """把 `feature_importance` 的各种可能结构统一成 ``{group: [(name, gain), ...]}``。

    能吃下的形状：

    * ``[(name, gain), ...]``                     —— `train_eval` 的原生返回
    * ``[{"name":.., "gain":..}, ...]``
    * ``{"volatility": [...], "level": [...]}``   —— 按组分包（值为上述任一形状）
    * ``{"items": [...]}`` / ``{"gain": {...}}``  —— 单组的字典包装
    * ``{name: gain, ...}``                       —— 名字直接当键的纯字典

    识别不到组名时会退化成 ``{"volatility": [...]}``，图里就只画一个子图。
    """
    if fi in (None, {}, []):
        return {}
    if isinstance(fi, (list, tuple)):
        return {"volatility": _coerce_pairs(fi)}
    if not isinstance(fi, dict):
        return {}

    # 情况 A：按组分包
    groups: dict[str, list] = {}
    for key in ("volatility", "level"):
        if key in fi:
            groups[key] = _coerce_pairs(_unwrap(fi[key]))
    if groups:
        return groups

    # 情况 B：单组的字典包装（items / features / gain 等显式键）
    wrapped = _unwrap(fi)
    if wrapped is not fi:
        return {"volatility": _coerce_pairs(wrapped)}

    # 情况 C：{name: gain, ...}
    pairs: list[tuple[str, float]] = []
    for k, v in fi.items():
        if isinstance(v, (int, float)):
            pairs.append((str(k), float(v)))
    if pairs:
        return {"volatility": pairs}
    return {"volatility": _coerce_pairs(list(fi.values()))}


def _cn_name(name: str) -> str:
    """把 ``tank_level:roll_std_median`` 的变量名换成中文，统计量名保持英文。

    变量名不在表里就原样返回 —— 特征名本身是英文/下划线，中文字体不影响它。
    """
    if ":" not in name:
        return name
    var, _, stat = name.partition(":")
    return f"{CN_VARS.get(var, var)}:{stat}"


# ---------------------------------------------------------------------------
# 图 1：特征组对照
# ---------------------------------------------------------------------------

def plot_feature_group_comparison(results: dict,
                                  path: str | Path = "csth_feature_groups") -> Path:
    """波动型 vs 水平型 特征组的分组柱状图（准确率 / AUC / 召回率 / 精确率）。

    参数
    ----
    results : dict
        至少含 ``{"volatility": {...}, "level": {...}}``，每组是
        `monitor.csth_bench.train_eval` 的返回（用到 ``accuracy`` / ``auc`` /
        ``recall`` / ``precision``）。

    返回
    ----
    `viz.style.save` 保存后的 :class:`pathlib.Path`（绝对路径）。
    """
    _setup()

    metrics = [
        ("accuracy", f"{CN['accuracy']}\n（测试集）"),
        ("auc", "AUC\n（排序能力）"),
        ("recall", f"{CN['recall']}\n（漏报的反面）"),
        ("precision", f"{CN['precision']}\n（报警的可信度）"),
    ]
    groups = [g for g in ("volatility", "level") if g in results]
    if not groups:
        raise ValueError("results 里既没有 volatility 也没有 level，无法画图")

    width = 0.36
    xs = list(range(len(metrics)))
    offs = {g: (i - (len(groups) - 1) / 2) * width for i, g in enumerate(groups)}
    colors = {"volatility": PALETTE["blue"], "level": PALETTE["orange"]}

    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    for g in groups:
        vals = [float(results[g][k]) for k, _ in metrics]
        bars = ax.bar([x + offs[g] for x in xs], vals, width,
                      label=GROUP_LABELS.get(g, g),
                      color=colors.get(g, PALETTE["gray"]),
                      edgecolor="white", linewidth=0.8, zorder=3)
        annotate_bar(ax, bars, fmt="{:.3f}", dy_frac=0.015, fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10)
    ax.set_ylabel("指标值（0–1，越高越好）", fontsize=10)
    ax.set_ylim(0.0, 1.25)
    ax.set_title("CSTH 外部验证：波动型 vs 水平型 特征组", fontsize=14, pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # 数值已经直接标在柱子上了，图例只做颜色说明。放在右上角的空白处
    # （y 轴上限 1.25 留出的band），既不压柱子，也不和图题中央的差值标注打架。
    ax.legend(loc="upper right", bbox_to_anchor=(0.995, 0.995), ncols=1,
              fontsize=9, framealpha=0.95, borderpad=0.5,
              facecolor="white", edgecolor="#C8D4DE")

    vm = results.get("volatility", {})
    lm = results.get("level", {})
    if vm and lm:
        ax.annotate(
            f"召回率 {float(vm['recall']):.3f} vs {float(lm['recall']):.3f}"
            f"（+{(float(vm['recall']) - float(lm['recall'])) * 100:.1f} 个百分点）",
            xy=(0.42, 0.965), xycoords="axes fraction", ha="center", fontsize=9,
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#EAF1F7",
                      edgecolor=PALETTE["blue"], linewidth=0.8))

    bottom_note(
        fig,
        "口径：同一误报率工作点；阈值在验证集按目标误报率反解后冻结，再上独立测试集。"
        "  边界：CSTH 单条仅 200 秒、只有正常/故障二分类、无故障类型与故障时刻，"
        "故仅能验证波动型统计量的敏感性，不能外推到长期监测/定位/分级/首次报警延迟。",
    )
    return save(fig, path)


# ---------------------------------------------------------------------------
# 图 2：特征重要性 Top-8
# ---------------------------------------------------------------------------

def plot_feature_importance(fi: dict,
                            path: str | Path = "csth_feature_importance") -> Path:
    """两组 gain Top-8 的水平条形图（上下两个子图）。

    参数
    ----
    fi : dict
        可以是 ``{"volatility": [...], "level": [...]}``，也可以直接给单组的
        ``[(name, gain), ...]``（见 :func:`adapt_feature_importance`）。

    返回
    ----
    `viz.style.save` 保存后的 :class:`pathlib.Path`（绝对路径）。
    """
    _setup()

    groups = adapt_feature_importance(fi)
    if not groups:
        raise ValueError("fi 里没有任何可用的特征重要性条目，无法画图")

    order = [g for g in ("volatility", "level") if g in groups] or list(groups)
    colors = {"volatility": PALETTE["blue"], "level": PALETTE["orange"]}

    fig, axes = plt.subplots(len(order), 1, figsize=(9.8, 4.3 * len(order)))
    if len(order) == 1:
        axes = [axes]

    for ax, g in zip(axes, order):
        pairs = sorted(groups[g], key=lambda kv: -kv[1])[:8]
        if not pairs:
            ax.axis("off")
            continue
        names = [_cn_name(n) for n, _ in pairs][::-1]
        gains = [v for _, v in pairs][::-1]
        ys = list(range(len(pairs)))
        bars = ax.barh(ys, gains, height=0.62,
                       color=colors.get(g, PALETTE["gray"]),
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("归一化 gain（组内 18 项求和 = 1）", fontsize=9)
        ax.set_title(f"{GROUP_LABELS.get(g, g)}  —  特征重要性（gain）Top-{len(pairs)}",
                     fontsize=12, pad=8, loc="left")
        for b, v in zip(bars, gains):
            ax.text(b.get_width() + max(gains) * 0.012,
                    b.get_y() + b.get_height() / 2,
                    f"{v:.3f}", va="center", ha="left", fontsize=8.5)
        ax.set_xlim(0, max(gains) * 1.20)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles = [Patch(facecolor=colors.get(g, PALETTE["gray"]),
                     label=GROUP_LABELS.get(g, g)) for g in order]
    fig.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.92,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("特征重要性（gain）Top-8", fontsize=14, y=0.999)
    fig.tight_layout(rect=(0, 0.045, 1, 0.975))

    bottom_note(
        fig,
        "口径：gain 取自 XGBoost booster 的 get_score(importance_type='gain')，"
        "组内归一化后降序，只用于组内排序，不跨组比大小。  "
        "边界：CSTH 无故障类型与故障时刻，重要性只能说明哪些统计量在这个"
        "二分类任务上更有判别力。",
    )
    return save(fig, path)
