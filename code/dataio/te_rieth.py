# code/dataio/te_rieth.py
"""田纳西-伊斯曼（TE）过程 Rieth 数据集的数据层。

数据来源
    Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017).
    Additional Tennessee Eastman Process Simulation Data for Anomaly Detection
    Evaluation. Harvard Dataverse. doi:10.7910/DVN/6C3JR1（公有领域）
    - 20 类故障（IDV1..IDV20）+ 正常工况；
    - 每条序列前 160 个采样点（8 h）是正常工况，故障在第 160 点引入。

本模块只负责两件事
    1. 列出「用例」（case = 一条独立仿真 run）；
    2. 读出一条 run 的时序 DataFrame。
训练/验证/测试怎么切分、滑窗、特征工程都不在这里——尤其是**绝不能按窗口随机切分**，
同一条 run 的相邻窗口高度相关，按窗口切会让训练集和测试集共享同一条 run（数据泄漏）。
正确做法是按 run 切分：同一 run 的窗口只能整体进训练集或整体进测试集。

三种排布（layout）都能读
    manifest   一个 run 一个文件（本项目 test/ 目录就是这个排布）
    explicit   train/ 里一个故障一个文件，文件内部用 ``_run_id`` 列区分 run
    chunks     train/ 一个故障一个文件且**没有** run 标识列 → 按行数等分成若干段
    single     整个文件就是一条 run

关于 onset（必须按文件实况理解，不能只看标准值）
    ONSET_FAULT = 160 是 Rieth 数据集的**标准**故障引入点（测试文件的原点口径）。
    但本项目 ``scripts/fetch_te_dataset.py`` 落盘时：
      * train 故障文件在写入前就**逐条 run** 切掉了故障段之前的正常点
        （默认切 20 点，故每条 run 480 行 = 500 - 20，``_sample`` 也接着原始编号往下走）；
      * train 正常文件不切（正常工况本来就是正常，切了白扔数据）；
      * test 文件保留完整 960 点，由本模块在读取时切掉前 160 点。
    所以 ``train_onset(fault)`` 返回 0（train 的活已经在落盘时干完了）、
    ``test_onset()`` 返回 160；正常工况的 onset 恒为 0。
    ``dataset_summary()`` 会按类如实汇报「onset 是否已在源文件切掉」。
    注意测试集里的**正常**序列（``Fault_0_r00*.csv``）同样切 160 点，
    这纯粹是为了口径统一：它中段/后段本来仍是正常工况，切掉只是让所有
    测试序列的「时间原点」都对齐到故障引入时刻。

用法
    from dataio.te_rieth import is_available, list_cases, load_series, load_split
    cases = list_cases("test", faults=[1, 2], max_runs_per_class=5)
    df = load_series(cases[0])              # 列名 Var_1..Var_52，已切掉 onset
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# ===========================================================================
# 1. 常量
# ===========================================================================

N_FAULTS = 20          # 故障类数（不含正常工况）
ONSET_FAULT = 160      # Rieth 标准故障引入点（采样点，8 h × 20 点/h）
ONSET_NORMAL = 0       # 正常工况不切

#: 故障中文名：0 = 正常工况，1..20 = IDV1..IDV20。
#: 1..15 取自 tep ``utils/classification.py`` 的 ``DEFAULT_FAULT_NAMES``；
#: 16..20 原始数据集未公开物理含义，按课程口径记为「未知故障 N」。
FAULT_NAMES: dict[int, str] = {
    0: "正常工况",
    1: "A/C进料比阶跃变化",
    2: "B成分阶跃变化",
    3: "D进料温度阶跃变化",
    4: "反应器冷却水入口温度阶跃变化",
    5: "冷凝器冷却水入口温度阶跃变化",
    6: "A进料损失阶跃变化",
    7: "C压力损失阶跃变化",
    8: "A/B/C进料成分随机变化",
    9: "D进料温度随机变化",
    10: "C进料温度随机变化",
    11: "反应器冷却水入口温度随机变化",
    12: "冷凝器冷却水入口温度随机变化",
    13: "反应动力学参数缓慢漂移",
    14: "反应器冷却水阀粘滞",
    15: "冷凝器冷却水阀粘滞",
    16: "未知故障16",
    17: "未知故障17",
    18: "未知故障18",
    19: "未知故障19",
    20: "未知故障20",
}

#: 短标签（文件名/图例口径）：0 -> "Normal"，其余 -> "IDV1".."IDV20"
FAULT_SHORT: dict[int, str] = {
    0: "Normal",
    **{i: f"IDV{i}" for i in range(1, N_FAULTS + 1)},
}

#: 52 个 TE 过程变量的英文名（与 tep ``utils/preprocessing.py`` 的
#: ``DEFAULT_VARIABLE_NAMES`` 一致）。原始 CSV 表头已经是这些语义名，
#: 也可能是 ``xmeas_1``/``xmv_1``；本模块统一按**位置**重命名成 Var_1..Var_52。
_VARIABLE_NAMES: list[str] = [
    "A_feed", "D_feed", "E_feed", "A_C_feed",
    "recycle_flow", "reactor_feed_rate",
    "reactor_pressure", "reactor_level", "reactor_temp",
    "purge_rate", "sep_temp", "sep_level", "sep_pressure",
    "sep_underflow", "stripper_level", "stripper_pressure",
    "stripper_underflow", "stripper_temp", "stripper_steam_flow",
    "compressor_work", "reactor_cw_temp", "condenser_cw_temp",
    "A_reactor_feed", "B_reactor_feed", "C_reactor_feed",
    "D_reactor_feed", "E_reactor_feed", "F_reactor_feed",
    "A_purge", "B_purge", "C_purge", "D_purge",
    "E_purge", "F_purge", "G_purge", "H_purge",
    "D_product", "E_product", "F_product", "G_product", "H_product",
    "D_feed_valve", "E_feed_valve", "A_feed_valve",
    "A_C_feed_valve", "compressor_recycle_valve", "purge_valve",
    "sep_liquid_valve", "stripper_liquid_valve", "stripper_steam_valve",
    "reactor_cw_valve", "condenser_cw_valve",
]
N_VARS = len(_VARIABLE_NAMES)          # 52

#: 非过程变量列（标签 / 溯源 / 时间），读序列时一律丢弃。
META_COLUMNS: tuple[str, ...] = (
    "faultNumber", "fault_number", "label",
    "sample", "time", "_sample",
)
#: 能标识 run 的列名候选（train 文件的 ``_run_id`` 排在最前）。
RUN_ID_CANDIDATES: tuple[str, ...] = (
    "_run_id", "run_id", "simulationRun", "sim_run", "run",
)

#: 文件名解析：``Fault_0.csv`` / ``Fault_IDV12.csv`` / ``Fault_IDV1_r003.csv``
_FILE_RE = re.compile(r"^Fault_(?P<label>0|IDV\d+?)(?:_r(?P<run>\d+))?$")
_IDV_RE = re.compile(r"^IDV(?P<fault>\d+)$")

SPLITS: tuple[str, ...] = ("train", "test")


# ===========================================================================
# 2. 数据集根目录定位
# ===========================================================================

def _candidate_roots() -> list[Path]:
    """按优先级列出可能的 ``data/te_rieth`` 目录。

    1. 环境变量 ``TE_RIETH_DIR``（最高优先级，便于换机器/换盘）；
    2. **项目根的父目录**下的 ``tep/data/te_rieth``——现在数据的实际所在，
       这样不必复制 1.3 GB 原始数据、也不必改动别的项目文件；
    3. 项目根自己的 ``data/te_rieth``（跑完 ``fetch_te_dataset.py`` 后就有）。

    这里刻意不 import ``config``/``code.common``：本模块是最底层的数据层，
    应当能脱离项目配置被单独 import 和单测（例如 ``python code/dataio/te_rieth.py``）。
    """
    out: list[Path] = []

    env = os.environ.get("TE_RIETH_DIR")
    if env:
        out.append(Path(env))

    here = Path(__file__).resolve()
    for root in here.parents:                      # code/dataio → code → 项目根 → …
        if (root / "config.yaml").is_file() or (root / "code").is_dir():
            out.append(root / "data" / "te_rieth")
            out.append(root.parent / "tep" / "data" / "te_rieth")
            break

    seen, uniq = set(), []
    for p in out:
        key = str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def _has_split_dirs(root: Path) -> bool:
    return (root / "train").is_dir() and (root / "test").is_dir()


@lru_cache(maxsize=1)
def dataset_root() -> Path | None:
    """返回实际可用的数据集根目录；都不可用时返回 None。"""
    for root in _candidate_roots():
        if _has_split_dirs(root):
            return root
    return None


def is_available() -> bool:
    """数据集是否就绪（``train/`` 与 ``test/`` 目录都存在）。

    manifest.json 缺失不影响本函数，也不影响任何读取路径。
    """
    root = dataset_root()
    if root is None:
        return False
    return bool(list((root / "train").glob("*.csv"))) and bool(list((root / "test").glob("*.csv")))


# ===========================================================================
# 3. 用例（TeriCase）
# ===========================================================================

@dataclass
class TeriCase:
    """一条独立仿真 run。

    ``onset`` 是**已经作用于该 case 的行偏移**：``load_series`` 会切掉前
    ``onset`` 行。train 故障文件落盘时已切过，所以它的 onset 是 0；
    test 文件保留完整 960 点，onset 是 160。
    """

    path: Path
    fault: int                  # 0 = 正常
    split: str                  # "train" | "test"
    run: int                    # 1-based run 编号
    onset: int                  # 要切掉的前多少行
    n_rows: int                 # 原始行数（切之前）
    n_cols: int                 # 原始列数（含 _run_id/_sample 等元数据列）
    row_start: int = 0          # 该 run 在文件中的起始行（0-based，切之前）
    row_stop: int = 0           # 该 run 在文件中的结束行（不含）
    run_layout: str = "single"  # explicit | inferred_equal_chunks | single
    onset_applied_at_source: bool = False   # 该文件的 onset 是否已在落盘时切掉

    # ---------------- 展示 ----------------
    @property
    def tag(self) -> str:
        """``"Normal_r001"`` / ``"IDV1_r001"``。"""
        return f"{self.label}_r{self.run:03d}"

    @property
    def label(self) -> str:
        """``"Normal"`` / ``"IDV1"``。"""
        return FAULT_SHORT.get(self.fault, f"IDV{self.fault}")

    @property
    def fault_name(self) -> str:
        """中文故障名。"""
        return FAULT_NAMES.get(self.fault, f"未知故障{self.fault}")

    @property
    def n_rows_loaded(self) -> int:
        """``load_series`` 实际返回的行数。"""
        return max(int(self.row_stop - self.row_start) - int(self.onset), 0)

    def load(self) -> pd.DataFrame:
        """``load_series(self)`` 的等价简写。"""
        return load_series(self)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return (f"TeriCase({self.split}/{self.tag}, fault={self.fault}, "
                f"onset={self.onset}, rows={self.n_rows_loaded})")


# ===========================================================================
# 4. 文件级扫描（列名、行数、run 边界）
# ===========================================================================

def _fault_from_label(label: str) -> int:
    """``"0"`` -> 0；``"IDV7"`` -> 7。"""
    if label == "0":
        return 0
    m = _IDV_RE.match(label)
    if not m:
        raise ValueError(f"无法解析故障标签 '{label}'")
    return int(m.group("fault"))


def _read_header(path: Path) -> list[str]:
    """只读一行表头。"""
    with open(path, "r", encoding="utf-8", newline="") as fh:
        line = fh.readline()
    return [c.strip().lstrip("\ufeff").strip('"') for c in line.rstrip("\r\n").split(",")]


def _split_var_meta(columns: Iterable[str]) -> tuple[list[int], list[int]]:
    """按位置把列分成（过程变量下标, 元数据下标）。"""
    var_idx, meta_idx = [], []
    for i, name in enumerate(columns):
        low = str(name).strip().lower()
        is_meta = low in {m.lower() for m in META_COLUMNS} or low in {
            m.lower() for m in RUN_ID_CANDIDATES}
        (meta_idx if is_meta else var_idx).append(i)
    return var_idx, meta_idx


def _pick_run_column(columns: list[str]) -> str | None:
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in RUN_ID_CANDIDATES:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _count_rows(path: Path) -> int:
    """数据行数（不含表头）。"""
    n = 0
    with open(path, "r", encoding="utf-8", newline="") as fh:
        next(fh, None)
        for _ in fh:
            n += 1
    return n


def _scan_file(path: Path) -> dict:
    """扫描一个 train 文件，得到列信息 + run 边界。

    返回 ``{"columns", "n_rows", "n_cols", "run_col", "layout", "runs"}``，
    其中 ``runs`` 是 ``[(run_id, start, stop), ...]``（切之前、0-based 行号）。
    """
    columns = _read_header(path)
    n_cols = len(columns)
    run_col = _pick_run_column(columns)

    if run_col is not None:
        # explicit：直接用 _run_id 列算边界，代价只有一列
        ids = pd.read_csv(path, usecols=[run_col], dtype=np.int32)[run_col].to_numpy()
        n_rows = int(len(ids))
        runs, start = [], 0
        for i in range(1, n_rows + 1):
            if i == n_rows or ids[i] != ids[start]:
                runs.append((int(ids[start]), start, i))
                start = i
        return {"columns": columns, "n_rows": n_rows, "n_cols": n_cols,
                "run_col": run_col, "layout": "explicit", "runs": runs}

    # 没有 run 标识列 → 老实数行，按 manifest 提示或等分推断
    n_rows = _count_rows(path)
    return {"columns": columns, "n_rows": n_rows, "n_cols": n_cols,
            "run_col": None, "layout": "single", "runs": [(1, 0, n_rows)]}


def _chunk_runs(n_rows: int, n_chunks: int, rows_per_run: int | None = None) -> list[tuple[int, int, int]]:
    """把 ``n_rows`` 行等分成 ``n_chunks`` 段（或按 ``rows_per_run`` 定长切）。"""
    if rows_per_run and rows_per_run > 0:
        n_chunks = max(1, n_rows // rows_per_run)
    n_chunks = max(1, min(int(n_chunks), int(n_rows)))
    size, rest = divmod(int(n_rows), n_chunks)
    runs, start = [], 0
    for i in range(n_chunks):
        stop = start + size + (1 if i < rest else 0)
        runs.append((i + 1, start, stop))
        start = stop
    return runs


# ===========================================================================
# 5. manifest（可选加速线索，绝不作为硬依赖）
# ===========================================================================

@lru_cache(maxsize=1)
def _manifest() -> dict:
    """读 ``manifest.json``；缺失或损坏时返回空 dict（不影响读取）。"""
    root = dataset_root()
    if root is None:
        return {}
    path = root / "manifest.json"
    if not path.is_file():
        return {}
    try:
        import json
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _manifest_train_hint(fault: int) -> dict:
    """manifest 里该故障训练文件的 ``{"rows", "runs"}``（没有就空 dict）。"""
    files = _manifest().get("files") or {}
    for rel, meta in files.items():
        if not isinstance(meta, dict) or "fault" not in meta:
            continue
        if str(rel).replace("\\", "/").startswith("train/") and int(meta["fault"]) == int(fault):
            return meta
    return {}


# ===========================================================================
# 6. 列出用例
# ===========================================================================

def _train_files(root: Path) -> list[tuple[int, Path]]:
    """``train/*.csv`` → ``[(fault_id, path), ...]``，按故障号排序。"""
    out = []
    for path in (root / "train").glob("*.csv"):
        m = _FILE_RE.match(path.stem)
        if not m or m.group("run"):
            continue                      # 只认「一个文件一类」的命名
        out.append((_fault_from_label(m.group("label")), path))
    return sorted(out, key=lambda t: t[0])


def _test_files(root: Path) -> list[tuple[int, int, Path]]:
    """``test/*.csv`` → ``[(fault_id, run, path), ...]``。"""
    out = []
    for path in (root / "test").glob("*.csv"):
        m = _FILE_RE.match(path.stem)
        if not m:
            continue
        fid = _fault_from_label(m.group("label"))
        run = int(m.group("run")) if m.group("run") else 1
        out.append((fid, run, path))
    return sorted(out, key=lambda t: (t[0], t[1]))


@lru_cache(maxsize=1)
def _train_cases_all() -> tuple[TeriCase, ...]:
    """整个 train split 的用例（带磁盘扫描，缓存）。"""
    root = dataset_root()
    if root is None:
        return ()

    cases: list[TeriCase] = []
    for fault, path in _train_files(root):
        info = _scan_file(path)
        hint = _manifest_train_hint(fault) if info["run_col"] is None else {}
        runs = info["runs"]
        layout = info["layout"]

        if info["run_col"] is None:
            # 没有显式 run 列：优先按 manifest 的 runs/rows 推，其次等分
            n_hint = int(hint.get("runs") or 0)
            rpr = int(hint.get("rows") // n_hint) if n_hint and hint.get("rows") else None
            runs = _chunk_runs(info["n_rows"], n_hint or 1, rpr)
            layout = "inferred_equal_chunks" if len(runs) > 1 else "single"

        onset = train_onset(fault)
        pre_applied = fault != 0        # 故障训练文件落盘时已切掉故障前的正常段
        for run_id, start, stop in runs:
            cases.append(TeriCase(
                path=path, fault=fault, split="train", run=int(run_id), onset=onset,
                n_rows=info["n_rows"], n_cols=info["n_cols"],
                row_start=int(start), row_stop=int(stop),
                run_layout=layout, onset_applied_at_source=pre_applied))
    return tuple(cases)


@lru_cache(maxsize=1)
def _test_cases_all() -> tuple[TeriCase, ...]:
    """整个 test split 的用例（带磁盘扫描，缓存）。"""
    root = dataset_root()
    if root is None:
        return ()

    cases: list[TeriCase] = []
    for fault, run, path in _test_files(root):
        n_rows = _count_rows(path)
        n_cols = len(_read_header(path))
        cases.append(TeriCase(
            path=path, fault=fault, split="test", run=int(run), onset=test_onset(),
            n_rows=n_rows, n_cols=n_cols, row_start=0, row_stop=n_rows,
            run_layout="single", onset_applied_at_source=False))
    return tuple(cases)


def list_cases(split: str | None = None, faults: list[int] | None = None,
               normal_only: bool = False, max_runs_per_class: int | None = None) -> list[TeriCase]:
    """列出用例。

    参数
        split                ``"train"`` / ``"test"`` / ``None``（两个 split 都返回）
        faults               只保留这些故障号（``[0]`` 就是正常工况）
        normal_only         只要正常工况（等价 ``faults=[0]``）
        max_runs_per_class   每类最多取多少条 run（按 run 号升序取前 N 条）

    返回按 ``(split, fault, run)`` 排序的 list，元素是 :class:`TeriCase`。
    """
    if split is not None and split not in SPLITS:
        raise ValueError(f"split 只能是 {SPLITS} 之一，收到 {split!r}")

    want = set(SPLITS) if split is None else {split}
    ordered: list[TeriCase] = []
    for name in SPLITS:
        if name not in want:
            continue
        ordered.extend(_train_cases_all() if name == "train" else _test_cases_all())

    if normal_only:
        faults = [0]
    if faults is not None:
        keep = {int(f) for f in faults}
        ordered = [c for c in ordered if c.fault in keep]

    if max_runs_per_class is not None:
        cap = max(0, int(max_runs_per_class))
        seen: dict[tuple[str, int], int] = {}
        trimmed = []
        for c in ordered:
            key = (c.split, c.fault)
            if seen.get(key, 0) >= cap:
                continue
            seen[key] = seen.get(key, 0) + 1
            trimmed.append(c)
        ordered = trimmed

    return sorted(ordered, key=lambda c: (c.split, c.fault, c.run))


def train_onset(fault: int) -> int:
    """train split 一条 case 要切掉的行数。

    故障文件在 ``fetch_te_dataset.py`` 落盘时已逐条 run 切掉故障引入前的正常段，
    所以这里返回 0（再切就会把真正的故障段切掉）；正常工况恒为 0。
    """
    return 0


def test_onset() -> int:
    """test split 一条 case 要切掉的行数：固定的 160 点（8 h 正常工况）。

    对**故障**测试序列，切掉的是故障引入前的正常段；
    对**正常**测试序列，切掉只是为了让所有测试序列的时间原点一致，
    它切掉的那段本来也还是正常工况。
    """
    return ONSET_FAULT


def onset_for(fault: int, split: str) -> int:
    """统一口径的 onset 查询入口。"""
    return test_onset() if split == "test" else train_onset(fault)


# ===========================================================================
# 7. 读一条序列
# ===========================================================================

def variable_names() -> list[str]:
    """52 个 TE 过程变量的英文名（顺序即 ``Var_1..Var_52`` 的含义）。"""
    return list(_VARIABLE_NAMES)


def _read_frame(case: TeriCase, with_run_id: bool) -> pd.DataFrame:
    """按列位置读出 ``Var_1..Var_52``（+ 可选 ``__run_id``），已完成行切片、未切 onset。

    用 ``usecols``（列下标）跳过 ``_run_id``/``_sample`` 等元数据列，
    再用 ``iloc[row_start:row_stop]`` 切出目标 run——比 ``skiprows`` 逐行判断快得多，
    而且不依赖文件里是否有 run 标识列。
    """
    columns = _read_header(case.path)
    var_idx, _meta_idx = _split_var_meta(columns)
    if not var_idx:
        raise ValueError(f"{case.path.name}: 找不到任何过程变量列")

    run_col = _pick_run_column(columns) if with_run_id else None
    usecols = list(var_idx) + ([columns.index(run_col)] if run_col else [])

    raw = pd.read_csv(case.path, usecols=usecols, dtype=np.float32)
    block = raw.iloc[int(case.row_start):int(case.row_stop)]

    out = pd.DataFrame(
        block.iloc[:, :len(var_idx)].to_numpy(copy=True),
        columns=[f"Var_{i + 1}" for i in range(len(var_idx))],
    )

    if with_run_id:
        if run_col is not None:
            out["__run_id"] = block.iloc[:, len(var_idx)].to_numpy().astype(np.int32)
        else:
            out["__run_id"] = np.full(len(out), int(case.run), dtype=np.int32)

    return out


def load_series(case: TeriCase, include_run_id: bool = False) -> pd.DataFrame:
    """读出一条 run，返回列名 ``Var_1..Var_52`` 的 DataFrame。

    - 只取该 run 的行（train 文件内部含多条 run，用文件里的 ``_run_id`` 定位）；
    - 切掉前 ``case.onset`` 行（test 切 160，train 故障/正常都不切）；
    - **丢弃**非过程变量列（``faultNumber``/``sample``/``simulationRun``/``time``/
      ``_run_id``/``_sample`` 等），只留 52 个过程变量；
    - ``reset_index(drop=True)``，行号从 0 重新开始；
    - ``include_run_id=True`` 时额外附一列 ``__run_id``（int32）。溯源用，
      默认关掉，保证返回的列就是干净的 52 个变量。
    """
    out = _read_frame(case, with_run_id=include_run_id)
    if case.onset:
        out = out.iloc[int(case.onset):]
    out = out.reset_index(drop=True)

    if out.isnull().to_numpy().any():
        out = out.interpolate(method="linear").ffill().bfill()
    return out


def load_case(case: TeriCase) -> pd.DataFrame:
    """``load_series`` 的别名，读起来更顺。"""
    return load_series(case)


def iter_series(split: str, **kw) -> Iterable[tuple[TeriCase, pd.DataFrame]]:
    """逐个产出 ``(case, DataFrame)``，避免一次性把整个 split 读进内存。"""
    for case in list_cases(split, **kw):
        yield case, load_series(case)


def load_split(split: str, **kw) -> dict[int, list[pd.DataFrame]]:
    """读整个 split，按故障号分组：``{fault_id: [df, ...]}``。

    另外两个关键字参数（不透传给 ``list_cases``）：
        with_case   True 时把元素换成 ``(case, df)`` 元组
        faults      ``list_cases`` 的故障过滤
    """
    with_case = bool(kw.pop("with_case", False))
    out: dict[int, list] = {}
    for case in list_cases(split, **kw):
        df = load_series(case)
        out.setdefault(case.fault, []).append((case, df) if with_case else df)
    return out


def load_run(split: str, fault: int, run: int) -> pd.DataFrame:
    """按 ``(split, fault, run)`` 精确取一条序列；找不到抛 ``KeyError``。"""
    for case in list_cases(split, faults=[fault]):
        if case.run == int(run):
            return load_series(case)
    raise KeyError(f"没有找到 split={split!r}, fault={fault}, run={run} 的用例")


# ===========================================================================
# 8. 概况
# ===========================================================================

def _split_summary(cases: list[TeriCase]) -> dict:
    """一个 split 的统计。"""
    per_class: dict[int, dict] = {}
    groups: dict[int, list[TeriCase]] = {}
    for c in cases:
        slot = per_class.setdefault(int(c.fault), {"runs": 0, "rows_per_run": 0,
                                                   "rows_per_run_raw": 0})
        slot["runs"] += 1
        slot["rows_per_run"] = max(slot["rows_per_run"], int(c.n_rows_loaded))
        slot["rows_per_run_raw"] = max(slot["rows_per_run_raw"],
                                       int(c.row_stop - c.row_start))
        slot["onset_applied_at_source"] = bool(c.onset_applied_at_source)
        groups.setdefault(int(c.fault), []).append(c)

    layouts = sorted({c.run_layout for c in cases})
    return {
        "cases": len(cases),
        "classes": len(per_class),
        "rows_total": int(sum(c.n_rows_loaded for c in cases)),
        "per_class": dict(sorted(per_class.items())),
        "onset": sorted({int(c.onset) for c in cases}),
        # 按类如实汇报：故障训练文件已切过正常前缀，正常训练文件没切
        "onset_applied_at_source": {
            f: bool(slot["onset_applied_at_source"]) for f, slot in sorted(per_class.items())
        },
        "run_layout": layouts[0] if len(layouts) == 1 else layouts,
        "files": len({str(c.path) for c in cases}),
        "runs_per_class": {f: len(g) for f, g in sorted(groups.items())},
    }


def dataset_summary() -> dict:
    """数据集概况（实测结果，非静态声明）。

    结构::

        {
          "available": bool,
          "root": str,
          "splits": {"train": {"cases": int, "classes": int, "rows_total": int,
                               "per_class": {fault_id: {...}}}, "test": {...}},
          "onset": {"fault": 160, "normal": 0},
          "n_faults": 20,
        }
    （另外附带 ``n_vars`` / ``variables`` / ``manifest`` / ``fault_names`` 等辅助字段。）
    """
    root = dataset_root()
    summary: dict = {
        "available": is_available(),
        "root": str(root) if root else "",
        "splits": {},
        "onset": {"fault": ONSET_FAULT, "normal": ONSET_NORMAL},
        "n_faults": N_FAULTS,
        "n_vars": N_VARS,
        "fault_names": {str(k): v for k, v in FAULT_NAMES.items()},
    }
    if root is None:
        return summary

    m = _manifest()
    summary["manifest"] = {
        "present": bool(m),
        "path": str(root / "manifest.json") if (root / "manifest.json").is_file() else "",
        "doi": m.get("doi", ""),
        "splits": m.get("splits", {}),
    }

    for name in SPLITS:
        cases = list(_train_cases_all() if name == "train" else _test_cases_all())
        part = _split_summary(cases)
        fault_pre = [f for f, ok in part["onset_applied_at_source"].items() if f != 0 and ok]
        if name == "train":
            if fault_pre:
                part["onset_note"] = (
                    f"故障训练文件在 fetch_te_dataset.py 落盘时已逐条 run 切掉故障前的正常段"
                    f"（原始标准化 onset={ONSET_FAULT}，文件内 _sample 从 {ONSET_FAULT // 8 + 1} 起），"
                    f"因此读取时不再切（故障 run = 480 行 = 500 - 20）；"
                    f"正常训练文件不切（run = 500 行，onset=0）。"
                )
            else:
                part["onset_note"] = (
                    "train 文件里每条 run 仍是完整的 960 点，读取时按 onset 切掉前 "
                    f"{ONSET_FAULT} 点。"
                )
        else:
            part["onset_note"] = (
                f"test 文件保留完整 960 点，读取时统一切掉前 {ONSET_FAULT} 点；"
                f"故障序列切掉的是故障引入前的正常段，正常序列切掉只为统一时间原点。"
            )
        summary["splits"][name] = part

    summary["variables"] = list(_VARIABLE_NAMES)
    return summary


# ===========================================================================
# 9. 自检
# ===========================================================================

def main() -> int:
    """``python code/dataio/te_rieth.py`` → 打印概况（不依赖项目其它模块）。"""
    print("=" * 74)
    print("  TE / Rieth 数据集概况")
    print("=" * 74)
    s = dataset_summary()
    if not s["available"]:
        print("❌ 数据集不可用。请先跑：python scripts/fetch_te_dataset.py --all")
        print("   已尝试的候选目录：")
        for p in _candidate_roots():
            print(f"     - {p}")
        return 1

    print(f"  数据根目录 : {s['root']}")
    print(f"  故障类数   : {s['n_faults']}（+ 正常工况），变量数 {s['n_vars']}")
    print(f"  manifest   : {'有' if s['manifest']['present'] else '无（按目录扫描）'}")
    for name, part in s["splits"].items():
        print(f"\n  [{name}] {part['cases']} 条用例 / {part['classes']} 类 / "
              f"总行数 {part['rows_total']:,}")
        print(f"      run 排布   : {part['run_layout']}")
        print(f"      onset      : {part['onset']}"
              f"（落盘时已切掉: {part['onset_applied_at_source']}）")
        print(f"      每类 run 数: {part['runs_per_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
