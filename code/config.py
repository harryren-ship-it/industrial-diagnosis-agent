# code/config.py
"""统一配置入口：读取 config.yaml，提供带默认值的分组访问。

用法：
    from config import cfg, resolve
    cfg.te["window_size"]        # 参数
    resolve(cfg.paths["data"])   # 转成绝对路径
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from common import PROJECT_ROOT, dump_json, ensure_dir, resolve

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    """读取并缓存配置。传入不同路径时分别缓存。"""
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        raise FileNotFoundError(f"找不到配置文件 {p}")
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _with_defaults(raw)


def _with_defaults(raw: dict) -> dict:
    """补齐缺省段，避免任何调用点因为缺键而 KeyError。"""
    raw.setdefault("project", {})
    raw.setdefault("paths", {})
    raw.setdefault("te", {})
    raw.setdefault("cstr", {})
    raw.setdefault("csth", {})
    raw.setdefault("llm", {})
    raw.setdefault("viz", {})

    raw["project"].setdefault("name", "化工过程故障诊断与长期监测预警")
    raw["project"].setdefault("seed", 20261201)

    paths = raw["paths"]
    paths.setdefault("data", "data")
    paths.setdefault("models", "models")
    paths.setdefault("results", "results")
    paths.setdefault("figures", "results/figures")
    paths.setdefault("report", "report")
    paths.setdefault("ppt", "ppt")

    te = raw["te"]
    te.setdefault("dataset_dir", "data/te_rieth")
    te.setdefault("window_size", 100)
    te.setdefault("step_size", 50)
    te.setdefault("top_k_variables", 10)
    te.setdefault("shift_z_threshold", 1.0)
    te.setdefault("trend_ratio_threshold", 0.3)
    te.setdefault("onset", {"normal": 0, "fault": 160})
    te.setdefault("confidence_threshold", 0.7)
    te.setdefault(
        "xgb",
        {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "min_child_weight": 2,
            "reg_lambda": 1.0,
            "objective": "multi:softprob",
            "tree_method": "hist",
        },
    )

    cstr = raw["cstr"]
    cstr.setdefault("model_dir", "code/simulator")
    cstr.setdefault("window", 60)
    cstr.setdefault("step", 5)
    cstr.setdefault("head_min", 300)
    cstr.setdefault("base_win_min", 1440)
    cstr.setdefault("min_hist", 36)
    cstr.setdefault("provisional_thr", 15.0)
    cstr.setdefault("target_fa", 1.0)
    cstr.setdefault("target_fa_grid", [0.25, 0.5, 1.0, 2.0, 4.0])
    cstr.setdefault("calib_seed", 20260929)
    cstr.setdefault("calib_frac", 0.5)
    cstr.setdefault("gap_merge", 25)
    cstr.setdefault("min_len", 3)
    cstr.setdefault("bias_k_coef", -0.9296)
    cstr.setdefault("normal_seeds", "101-120")
    cstr.setdefault("mixed_seeds", "201-240")
    cstr.setdefault("multi2_seeds", "301-340")
    cstr.setdefault("multi3_seeds", "401-420")
    cstr.setdefault("normal_days", 7)
    cstr.setdefault("mixed_days", 5)

    csth = raw["csth"]
    csth.setdefault("data_dir", "data/csth")
    csth.setdefault("n_features", 18)
    csth.setdefault("target_fa", 0.05)

    llm = raw["llm"]
    llm.setdefault("enabled", True)
    llm.setdefault("provider", "local")
    llm.setdefault("kind", "ollama")
    llm.setdefault("native_url", "http://127.0.0.1:11434")
    llm.setdefault("model", "qwen3.5:9b-q4_K_M")
    llm.setdefault("num_ctx", 4096)
    llm.setdefault("temperature", 0.2)
    llm.setdefault("max_tokens", 700)
    llm.setdefault("timeout", 180)
    llm.setdefault("disable_thinking", True)
    llm.setdefault("keep_alive", "30m")

    viz = raw["viz"]
    viz.setdefault("dpi", 150)
    viz.setdefault("format", "png")
    viz.setdefault("style", "seaborn-v0_8-whitegrid")
    viz.setdefault("font_candidates", ["Microsoft YaHei", "SimHei", "DejaVu Sans"])

    return raw


# ---------------------------------------------------------------------------
# 一个轻量的属性式访问器，读起来比 dict["..."] 干净
# ---------------------------------------------------------------------------

class Section(dict):
    """支持 cfg.te.window_size 和 cfg.te['window_size'] 两种写法。"""

    def __getattr__(self, item):
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc
        return Section(value) if isinstance(value, dict) else value


class Config(Section):
    """配置根对象。"""

    @property
    def path(self) -> Path:
        return CONFIG_PATH

    # ----- 常用目录（自动创建） -----
    def dir_data(self, create: bool = True) -> Path:
        p = resolve(self.paths["data"])
        return ensure_dir(p) if create else p

    def dir_models(self, create: bool = True) -> Path:
        p = resolve(self.paths["models"])
        return ensure_dir(p) if create else p

    def dir_results(self, create: bool = True) -> Path:
        p = resolve(self.paths["results"])
        return ensure_dir(p) if create else p

    def dir_figures(self, create: bool = True) -> Path:
        p = resolve(self.paths["figures"])
        return ensure_dir(p) if create else p

    def result_path(self, *parts) -> Path:
        return self.dir_results() / Path(*parts)

    def figure_path(self, *parts) -> Path:
        return self.dir_figures() / Path(*parts)

    def dump(self, path=None) -> Path:
        """把实际生效的配置落盘，便于复现时核对。"""
        target = Path(path) if path else self.result_path("config_used.json")
        return dump_json(dict(self), target)


cfg = Config(load_config())


def reload_config(path: str | None = None) -> Config:
    """测试/多实验时重新加载配置。"""
    load_config.cache_clear()
    return Config(load_config(path))
