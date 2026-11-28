"""Read simulated CSTR trajectories and their offline evaluation labels."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROJECT_ROOT, dump_json, ensure_dir, load_json, resolve


FAULT_NAMES = ["heat_transfer_loss", "feed_actuator_loss", "activity_loss",
               "monitor_temperature_bias", "monitor_temperature_noise", "coolant_actuator_loss"]          # 6 类单故障，索引 0..5
FAULT_ID_CN = {
    1: "传热退化（夹套结垢）",
    2: "进料执行器增益损失",
    3: "催化剂活性衰减",
    4: "温度变送器测量偏置",
    5: "温度变送器高频噪声",
    6: "冷却剂执行器增益损失",
}

# 在线唯一可用的观测列（顺序即文件列顺序，供下游按名取用）
OBSERVATION_COLUMNS = [
    "time_min",
    "F_command_L_min", "CA_feed_spec_mol_L", "T_setpoint_K",
    "T_feed_measured_K", "T_coolant_in_measured_K",
    "F_measured_L_min", "Fc_command_L_min", "Fc_measured_L_min",
    "CA_measured_mol_L", "CB_measured_mol_L", "T_measured_K", "Tj_measured_K",
    "product_rate_derived_mol_min",
]


# =============================================================================
# 1. 轨迹对象与发现
# =============================================================================

@dataclass
class CstrTrajectory:
    """一条 CSTR 轨迹（一个目录）。"""
    path: Path
    name: str
    scenario: str          # "normal" | "mixed" | "multi" | "example"
    seed: int
    days: float = 0.0
    n_rows: int = 0
    episodes: int = 0      # 故障 episode 数（正常轨迹为 0）
    metadata: dict = field(default_factory=dict)

    @property
    def is_normal(self) -> bool:
        return self.scenario in ("normal", "example_normal")

    @property
    def hours(self) -> float:
        return self.n_rows / 60.0 if self.n_rows else 0.0

    def observations_path(self) -> Path:
        return self.path / "observations.csv"

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.name}({self.scenario}, {self.n_rows}行, {self.episodes}故障)"


def parse_seeds(spec) -> list[int]:
    """'101-120' / '101,105' / '101-110,200-205' / [1,2,3] → [int, ...]"""
    if isinstance(spec, (list, tuple)):
        return [int(s) for s in spec]
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def _classify_dirname(name: str) -> str | None:
    """目录名 → 场景。不认识的返回 None（直接跳过）。"""
    if name.startswith("_"):
        return None
    if name.startswith("example_normal"):
        return "example_normal"
    if name.startswith("normal"):
        return "normal"
    if name.startswith("example_mixed"):
        return "example_mixed"
    if name.startswith("mixed"):
        return "mixed"
    return None


def discover(data_dirs) -> list[CstrTrajectory]:
    """扫描一个或多个数据目录，返回按 (场景, 名字) 排序的轨迹列表。"""
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    found: list[CstrTrajectory] = []
    for raw in data_dirs:
        root = resolve(raw)
        if not root.exists():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            scenario = _classify_dirname(child.name)
            if scenario is None or not (child / "observations.csv").exists():
                continue
            meta = {}
            mpath = child / "metadata.json"
            if mpath.exists():
                try:
                    meta = load_json(mpath)
                except (ValueError, OSError):
                    meta = {}
            seed = int(meta.get("seed", _seed_from_name(child.name)))
            found.append(CstrTrajectory(
                path=child, name=child.name, scenario=scenario, seed=seed,
                days=float(meta.get("days", 0.0)),
                n_rows=int(meta.get("rows", 0)),
                episodes=int(meta.get("fault_episodes", 0)),
                metadata=meta,
            ))
    order = {"example_normal": 0, "normal": 1, "example_mixed": 2, "mixed": 3}
    found.sort(key=lambda t: (order.get(t.scenario, 9), t.seed, t.name))
    return found


def _seed_from_name(name: str) -> int:
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 0


# =============================================================================
# 2. 读取（在线侧只看 observations）
# =============================================================================

def load_observations(traj) -> pd.DataFrame:
    """读在线可用观测。traj 可以是 CstrTrajectory 或目录路径。"""
    path = Path(traj) if isinstance(traj, (str, Path)) else traj.observations_path()
    if path.is_dir():
        path = path / "observations.csv"
    df = pd.read_csv(path)
    return df


def load_events(traj) -> list[dict]:
    """读真实故障 episode 清单（**离线评分专用**）。"""
    path = Path(traj) if isinstance(traj, (str, Path)) else traj.path
    if path.is_file():
        path = path.parent
    f = path / "events.json"
    return load_json(f) if f.exists() else []


def load_truth(traj) -> pd.DataFrame:
    """读真值表（**离线评分专用**）。"""
    path = Path(traj) if isinstance(traj, (str, Path)) else traj.path
    if path.is_file():
        path = path.parent
    f = path / "truth.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def load_metadata(traj) -> dict:
    path = Path(traj) if isinstance(traj, (str, Path)) else traj.path
    if path.is_file():
        path = path.parent
    f = path / "metadata.json"
    return load_json(f) if f.exists() else {}


def load_operating_plan(traj) -> list[dict]:
    path = Path(traj) if isinstance(traj, (str, Path)) else traj.path
    if path.is_file():
        path = path.parent
    f = path / "operating_plan.json"
    return load_json(f) if f.exists() else []


def dataset_summary(data_dirs) -> dict:
    """给报告用的数据集体检表。"""
    trajs = discover(data_dirs)
    by_scenario: dict[str, dict] = {}
    for tr in trajs:
        row = by_scenario.setdefault(tr.scenario, {
            "n_trajectories": 0, "rows": 0, "hours": 0.0, "fault_episodes": 0, "seeds": [],
        })
        row["n_trajectories"] += 1
        row["rows"] += tr.n_rows
        row["hours"] += tr.hours
        row["fault_episodes"] += tr.episodes
        row["seeds"].append(tr.seed)
    for row in by_scenario.values():
        row["hours"] = round(row["hours"], 1)
    normal = sum(r["n_trajectories"] for s, r in by_scenario.items() if s.startswith(("normal", "example_normal")))
    fault = sum(r["n_trajectories"] for s, r in by_scenario.items() if s.startswith(("mixed", "example_mixed")))
    return {
        "data_dirs": [str(d) for d in (data_dirs if isinstance(data_dirs, (list, tuple)) else [data_dirs])],
        "n_trajectories": len(trajs),
        "n_normal": normal,
        "n_fault": fault,
        "total_rows": sum(tr.n_rows for tr in trajs),
        "total_hours": round(sum(tr.hours for tr in trajs), 1),
        "total_days": round(sum(tr.hours for tr in trajs) / 24.0, 1),
        "fault_episodes": sum(tr.episodes for tr in trajs),
        "by_scenario": by_scenario,
    }
