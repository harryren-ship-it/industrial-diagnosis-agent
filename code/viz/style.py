# code/viz/style.py
"""统一绘图风格：中文字体、配色、坐标轴约定。

所有画图脚本都必须先 `from viz.style import setup, save, PALETTE, CN`。
这样全篇图表的字体、字号、配色一致，报告里不会出现"有的图是宋体有的图是方框"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # 无界面后端：脚本里不弹窗，直接存盘
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ensure_dir               # noqa: E402
from config import cfg                      # noqa: E402

# ---------------------------------------------------------------------------
# 中文字体：候选表见 config.yaml 的 viz.font_candidates
# ---------------------------------------------------------------------------
_FONT_CANDIDATES = list(cfg.viz.get("font_candidates") or
                        ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"])
_FONT_OK: bool | None = None
FONT_USED = ""


def use_chinese_font() -> str:
    """挑一个系统里真实存在的中文字体，全局设上去。返回字体名。"""
    global _FONT_OK, FONT_USED
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + list(plt.rcParams["font.sans-serif"])
            plt.rcParams["axes.unicode_minus"] = False   # 负号不要变方框
            _FONT_OK, FONT_USED = True, name
            return name
    _FONT_OK, FONT_USED = False, "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    print("  ⚠ 系统里没找到中文字体（候选：" + "、".join(_FONT_CANDIDATES) +
          "），图里中文可能显示为方块。")
    return FONT_USED


def setup(dpi: int | None = None) -> str:
    """设置全局风格。返回实际使用的字体名。

    ⚠ 顺序有讲究（踩过一次坑）：`plt.style.use()` 会把样式表里的
    `font.sans-serif` **整体覆盖**回 ['Arial', 'Liberation Sans', 'DejaVu Sans', ...]。
    所以中文字体必须在样式表**之后**再设一次 —— 否则中文全部落到 Arial 上，
    图上出现一片方块，而且 matplotlib 只在 stderr 里刷 191 条
    `UserWarning: Glyph 25351 missing from font(s) Arial`，很容易被日志淹没。
    """
    font = use_chinese_font()
    plt.rcParams.update({
        "figure.dpi": int(dpi or cfg.viz.get("dpi", 150)),
        "savefig.dpi": int(dpi or cfg.viz.get("dpi", 150)),
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
    })
    style = cfg.viz.get("style")
    if style:
        try:
            plt.style.use(str(style))
        except Exception:
            pass
        # 样式表会重置 font.sans-serif —— 必须在它之后再设一次中文字体
        use_chinese_font()
    # 再补一次"去掉上/右脊"，因为某些样式表（seaborn-*）会把它们打开
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    return font


# ---------------------------------------------------------------------------
# 配色：区分"通道类别"而不是"第几条线"，读者才能一眼对上语义
# ---------------------------------------------------------------------------
PALETTE = {
    "blue":   "#2E6F9E",
    "orange": "#E07B39",
    "green":  "#3F8F5B",
    "red":    "#C0392B",
    "purple": "#7D5BA6",
    "teal":   "#2A9D8F",
    "gold":   "#C9A227",
    "gray":   "#7F8C8D",
    "pink":   "#D6608C",
    "navy":   "#1F3B57",
}
CYCLE = [PALETTE[k] for k in ("blue", "orange", "green", "red",
                              "purple", "teal", "gold", "pink")]
#: 报警等级 → 颜色（与 monitor/cstr_channels.py 的 🟡🟠🔴 对应）
LEVEL_COLORS = {1: "#E8B84B", 2: "#E07B39", 3: "#C0392B"}

#: 常用中文标签，避免各处手写不一致
CN = {
    "accuracy": "准确率",
    "macro_f1": "宏平均 F1",
    "recall": "召回率",
    "precision": "精确率",
    "fault": "故障",
    "normal": "正常",
    "confidence": "置信度",
    "windows": "窗口数",
    "time_h": "运行时间 (h)",
    "time_min": "仿真时间 (min)",
    "delay_min": "首次报警延迟 (min)",
    "per_24h": "误报次数 (/24h)",
}


def colors_for(n: int) -> list:
    """取 n 个互相区分的颜色（超过色环长度就循环）。"""
    return [CYCLE[i % len(CYCLE)] for i in range(n)]


def save(fig, path, verbose: bool = True) -> Path:
    """存图。path 相对项目根解析；自动建目录、自动加扩展名。"""
    fmt = cfg.viz.get("format", "png")
    p = Path(path)
    if not p.is_absolute():
        p = Path(cfg.dir_figures()) / p
    if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"):
        p = p.with_suffix("." + fmt)
    ensure_dir(p.parent)
    fig.savefig(p)
    plt.close(fig)
    if verbose:
        print(f"    [图] {p.name}")
    return p


def annotate_bar(ax, bars, fmt="{:.3f}", dy_frac: float = 0.02, fontsize=8):
    """在柱子上标数值。"""
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + span * dy_frac, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize)


def shade_interval(ax, x0, x1, color="#C0392B", alpha=0.12, label=None, zorder=0):
    """画一条带透明底色的区间（用来标真实故障区间 / 工况切换）。"""
    return ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=zorder, label=label)


def mark_events(ax, xs, ys, marker="v", color="#C0392B", size=7, label=None, zorder=5):
    if len(xs) == 0:
        return None
    return ax.scatter(xs, ys, marker=marker, s=size ** 2, color=color,
                      zorder=zorder, label=label, edgecolors="white", linewidths=0.5)


def bottom_note(fig, text: str, y: float = -0.01):
    """在图脚加一句口径说明 —— 报告里的图必须自带口径。"""
    fig.text(0.5, y, text, ha="center", va="top", fontsize=8, color="#555555")


def dual_axis_note(ax1, ax2, l1: str, l2: str):
    ax1.set_ylabel(l1)
    ax2.set_ylabel(l2)
