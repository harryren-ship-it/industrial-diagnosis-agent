# code/dataio/csth.py
"""CSTH 外部公开数据集加载层（自包含，不依赖 torch）。

数据来源
--------
Yousef, I., Shah, S. L., & Gopaluni, R. B. (2025). *The CSTH Dataset* [Data set].
UBC Dataverse. https://doi.org/10.5683/SP3/8FXNGM
协议：**CC BY-NC 4.0**（署名 — 非商业性使用）。仅用于课程/科研，禁止商业用途，
使用与再分发必须保留上述署名。
底层模型：Thornhill, N. F., Patwardhan, S. C., & Shah, S. L. (2008).
*A continuous stirred tank heater simulation model with applications.*
Journal of Process Control, 18(3), 347-360.

数据结构
--------
9000 条序列 × 200 个采样点（采样周期 1 s，即单条仅 200 秒）× 3 个变量，
正常/故障二分类（全量 3151 / 3149）。

**取值范围**：三个变量都已归一化到 [0, 1]（实测 min=0.000 / max=1.000），
所以不需要再做标准化；若将来换成原始量纲，请在使用前自行 z-score。

读取策略
--------
1. 优先读本项目自己生成的 ``data/csth/csth_subset.npz``（由 ``scripts/prepare_csth.py``
   从上游 ``.pt`` 转换而来的分层子集，体积可控）。
2. 读不到时回落到直接裸读 ``data/csth/raw/<split>.pt``。

裸读 ``.pt`` 的原理（**不需要安装 torch**）
------------------------------------------
``torch.save`` 写出的 ``.pt`` 其实就是一个 zip 容器::

    <prefix>/data.pkl            对象 pickle（含 tensor 元数据，反序列化需要 torch）
    <prefix>/data/0, 1, ...      各 tensor 的**裸存储字节**
    <prefix>/byteorder           字节序，实测 b'little'
    <prefix>/version, .data/...  版本与序列号

其中 ``<prefix>`` 是 zip 内第一层目录名（实测为 ``train`` / ``val`` / ``test``）。
从 ``data.pkl`` 里能读到真实结构（实测）::

    {'samples': torch.FloatStorage,  shape (6300, 200, 3)}   → data/0
    {'labels':  torch.LongStorage,   shape (6300,)}          → data/1

于是只要知道 dtype 与 shape，直接 ``np.frombuffer`` 即可，省掉 2 GB 的 torch::

    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]
    X = np.frombuffer(z.read(f"{prefix}/data/0"), dtype="<f4").reshape(n, 200, 3)
    Y = np.frombuffer(z.read(f"{prefix}/data/1"), dtype="<i8").reshape(n)

本模块对 shape 做的是「先按 pickle 里抠出的提示试读、失败就按字节数兜底反推，
最后用变量数 × 200 校正」，避免把维数写死。
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

from common import PROJECT_ROOT, resolve
from config import cfg

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: 三个变量的英文名，顺序与 ``X[:, :, j]`` 的最后一维一一对应。
VARIABLE_NAMES = ["cooling_water_flow", "tank_level", "temperature"]

#: 中文名，写报告/画图时用。
VARIABLE_CN = {
    "cooling_water_flow": "冷却水流量",
    "tank_level": "罐液位",
    "temperature": "温度",
}

#: 每条序列的时间步数（采样 1 s → 200 s）。
SEQ_LEN = 200

#: 变量个数。
N_VARS = 3

#: 上游数据集的默认位置（``.pt`` 原始文件所在目录）。
UPSTREAM_DIR = PROJECT_ROOT / "data/csth/raw"

#: 本项目自包含子集的文件名。
SUBSET_NAME = "csth_subset.npz"

#: ``.pt`` 内层裸存储的 dtype（实测 <f4 / <i8；byteorder == b'little'）。
_PT_DTYPES = ("<f4", "<f8", "<i8", "<i4", "<i2", "<u1")

#: 三个 split 在全量里的条数（实测 6300 / 900 / 1800）。
_FULL_N = {"train": 6300, "val": 900, "test": 1800}


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------

def data_dir() -> Path:
    """本项目 CSTH 数据目录（``cfg.csth["data_dir"]``，缺省 ``data/csth``）。"""
    try:
        raw = cfg.csth["data_dir"]
    except (KeyError, AttributeError):
        raw = "data/csth"
    return resolve(raw)


def subset_path() -> Path:
    """本项目自包含子集的绝对路径。"""
    return data_dir() / SUBSET_NAME


# ---------------------------------------------------------------------------
# 可用性
# ---------------------------------------------------------------------------

def _pt_path(split: str) -> Path:
    return UPSTREAM_DIR / f"{split}.pt"


def is_available() -> bool:
    """子集 npz 或上游 ``.pt`` 至少有一个可用时返回 True。"""
    if subset_path().exists():
        return True
    return all(_pt_path(s).exists() for s in ("train", "val", "test"))


def available_source() -> str:
    """返回当前实际生效的数据来源：``"subset"`` / ``"pt"`` / ``"none"``。"""
    if subset_path().exists():
        return "subset"
    if all(_pt_path(s).exists() for s in ("train", "val", "test")):
        return "pt"
    return "none"


# ---------------------------------------------------------------------------
# 裸读 .pt
# ---------------------------------------------------------------------------

def _parse_pkl_shapes(pkl: bytes) -> list[tuple[int, ...]]:
    """从 ``data.pkl`` 字节里抠出可疑的 shape 元组（按出现顺序）。

    pickle 是私有格式，这里不做完整反序列化，只用启发式：
    可打印 ASCII 串（键名、storage 类型名）之间夹着的**短整数序列**（1~4 个、
    数值在 1..1e7 之间）就是 tensor 形状。实测能抠出 ``(6300, 200, 3)`` 与
    ``(6300,)``，恰好对应 samples / labels。
    """
    tokens = re.split(rb"[\x20-\x7e]{2,}", pkl)
    shapes: list[tuple[int, ...]] = []
    for tok in tokens:
        nums: list[int] = []
        i = 0
        while i < len(tok) and len(nums) <= 4:
            b = tok[i]
            if b in (0x4B, 0x4D):  # 'K' = BININT1, 'M' = BININT2
                if b == 0x4B and i + 1 < len(tok):
                    nums.append(tok[i + 1]); i += 2; continue
                if b == 0x4D and i + 2 < len(tok):
                    nums.append(int.from_bytes(tok[i + 1:i + 3], "little")); i += 3; continue
            if b == 0x4A and i + 4 < len(tok):  # 'J' = BININT (signed 4B)
                v = int.from_bytes(tok[i + 1:i + 5], "little", signed=True)
                if 0 < v < 10 ** 7:
                    nums.append(v); i += 5; continue
            i += 1
        if 1 <= len(nums) <= 4 and all(0 < v < 10 ** 7 for v in nums):
            t = tuple(nums)
            if t not in shapes:
                shapes.append(t)
    return shapes


def _looks_like_binary_labels(a: np.ndarray) -> bool:
    """语义校验：这段存储是否像 0/1 类别标签。

    必须同时满足：有限、值域 ⊆ {0,1}、且**至少出现过一个 1**。
    最后一条很关键 —— 实测把 ``<i8`` 的标签存储误按 ``<f8`` 解释时，
    整段会退化成 ``4.94e-324`` 与 ``0.0``（1 的位模式被当成极小非规格化数），
    加上「必须有 1」就能把这种错误解释挡掉。
    """
    a = np.asarray(a)
    if a.size == 0 or not np.isfinite(a).all():
        return False
    if a.min() < 0 or a.max() > 1:
        return False
    return bool((a == 1).any())


def _read_storage(z: zipfile.ZipFile, prefix: str, index: int,
                  shape_hint: tuple[int, ...] | None = None,
                  as_labels: bool = False) -> np.ndarray:
    """读 ``<prefix>/data/<index>`` 这段裸存储，返回一维数组。

    dtype 的判定顺序：

    1. 若有 pickle 抠出的 shape 提示，用 ``file_size / prod(shape)`` 反推 itemsize
       —— 这是最可信的一条路（实测能拿到 6300×200×3 与 6300）。
    2. 否则按 itemsize 从大到小兜底试。

    ``as_labels=True`` 时额外做**语义校验**（见 :func:`_looks_like_binary_labels`）：
    优先试 ``<i8``，若整段不是 0/1 就回退到其它候选。这是为了避开
    「50400 字节既是合法 ``<i8`` 又是合法 ``<f8``」造成的歧义。
    """
    name = f"{prefix}/data/{index}"
    size = z.getinfo(name).file_size
    raw = z.read(name)

    declared: list[str] = []
    if shape_hint:
        prod = 1
        for d in shape_hint:
            prod *= int(d)
        if prod > 0 and size % prod == 0:
            itemsize = size // prod
            for dt in _PT_DTYPES:
                if np.dtype(dt).itemsize == itemsize:
                    declared.append(dt)
                    break

    fallback = [dt for dt in _PT_DTYPES if size % np.dtype(dt).itemsize == 0]

    if as_labels:
        # 整数型优先（标签通常是 int64），先试 <i8 再试其它
        ordered = [dt for dt in ("<i8", "<i4", "<i2") if dt in declared + fallback]
        ordered += [dt for dt in declared + fallback if dt not in ordered]
        first: np.ndarray | None = None
        for dt in ordered:
            arr = np.frombuffer(raw, dtype=dt)
            if first is None:
                first = arr
            if _looks_like_binary_labels(arr):
                return arr
        if first is not None:
            return first
    else:
        for dt in declared:
            return np.frombuffer(raw, dtype=dt)
        for dt in fallback:
            return np.frombuffer(raw, dtype=dt)

    raise ValueError(f"{name} 大小 {size} 无法匹配任何已知 dtype")


def read_pt(path) -> tuple[np.ndarray, np.ndarray]:
    """裸读一个 ``.pt``，返回 ``(X, Y)``，``X`` 为 ``(N, 200, 3)`` float32。

    不依赖 torch：把 zip 里的 ``data/0`` / ``data/1`` 当裸数组读出来再 reshape。
    shape 先按 pickle 提示试读，失败则按字节数反推，最后用 200 × 3 校正。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}")

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        prefix = names[0].split("/")[0]
        try:
            hints = _parse_pkl_shapes(z.read(f"{prefix}/data.pkl"))
        except KeyError:
            hints = []

        # --- X：samples，data/0，期望 (N, 200, 3) ---
        shape0 = None
        for h in hints:
            if len(h) == 3 and h[-2:] == (SEQ_LEN, N_VARS):
                shape0 = h
                break
        flat = _read_storage(z, prefix, 0, shape0)
        if shape0 is not None and flat.size == int(np.prod(shape0)):
            X = flat.reshape(shape0)
        else:
            if flat.size % (SEQ_LEN * N_VARS):
                raise ValueError(
                    f"{path.name}: data/0 有 {flat.size} 个元素，"
                    f"不是 {SEQ_LEN}×{N_VARS} 的整数倍，结构假设不成立")
            X = flat.reshape(-1, SEQ_LEN, N_VARS)

        # --- Y：labels，data/1，期望 (N,) ---
        shape1 = None
        for h in hints:
            if h == (X.shape[0],):
                shape1 = h
                break
        flat_y = _read_storage(z, prefix, 1, shape1, as_labels=True)
        if flat_y.size != X.shape[0]:
            raise ValueError(
                f"{path.name}: labels 有 {flat_y.size} 个元素，"
                f"与 samples 的 {X.shape[0]} 条不匹配")
        Y = flat_y.reshape(-1)

    # 统一成 float32 / int64，去掉可能存在的 NaN（实测 0 个）
    X = np.asarray(X, dtype=np.float32)
    Y = (np.asarray(Y, dtype=np.int64) != 0).astype(np.int64)

    if not np.isfinite(X).all():
        raise ValueError(f"{path.name}: X 里存在 NaN/Inf")
    uniq = np.unique(Y)
    if not set(uniq.tolist()) <= {0, 1}:
        raise ValueError(f"{path.name}: 标签取值异常 {uniq.tolist()}，应为 {{0,1}}")
    if not ((Y == 0).any() and (Y == 1).any()):
        raise ValueError(
            f"{path.name}: 标签只有 {uniq.tolist()} 一类，"
            f"说明 data/1 的 dtype 判错了（很可能是被当成了 float64）")
    return X, Y


# ---------------------------------------------------------------------------
# 子集 npz
# ---------------------------------------------------------------------------

def _load_npz(split: str) -> tuple[np.ndarray, np.ndarray]:
    p = subset_path()
    with np.load(p) as npz:
        X = np.asarray(npz[f"X_{split}"], dtype=np.float32)
        Y = np.asarray(npz[f"Y_{split}"], dtype=np.int64)
    if X.ndim != 3 or X.shape[1:] != (SEQ_LEN, N_VARS):
        raise ValueError(f"{p.name}: X_{split} 形状 {X.shape} 不是 (N, {SEQ_LEN}, {N_VARS})")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"{p.name}: X_{split}({X.shape[0]}) 与 Y_{split}({Y.shape[0]}) 条数不一致")
    return X, Y


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------

def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """加载一个 split，返回 ``(X, Y)``。

    ``X`` 形状 ``(N, 200, 3)`` float32，``Y`` 取值 ``{0, 1}``（0=正常，1=故障）。
    优先读项目自包含子集，读不到再裸读上游 ``.pt``。
    """
    split = str(split).lower()
    if split not in _FULL_N:
        raise ValueError(f"split 只能是 train/val/test，收到 {split!r}")

    p = subset_path()
    if p.exists():
        try:
            return _load_npz(split)
        except (KeyError, OSError, ValueError):
            pass  # 子集损坏或不完整 → 静默回落到 .pt

    pt = _pt_path(split)
    if pt.exists():
        return read_pt(pt)

    raise FileNotFoundError(
        f"既没有 {p}，也没有 {pt}。请先运行 scripts/prepare_csth.py 生成自包含子集。")


def _split_salt(split: str) -> int:
    """不同 split 用不同的派生种子，避免抽到同一批序列。"""
    return {"train": 0, "val": 1, "test": 2}.get(str(split).lower(), 3)


def stratified_indices(Y: np.ndarray, split: str, n_per_class: int,
                       seed: int = 20261201) -> np.ndarray:
    """``(split, 类别)`` 分层抽样的**下标**（已排序），供外部复现同一批序列。

    种子按 ``seed + 1000 * salt(split)`` 派生，与 :func:`load_subset` 完全一致。
    """
    rng = np.random.default_rng(seed + 1000 * _split_salt(split))
    picked: list[np.ndarray] = []
    for cls in (0, 1):
        idx = np.flatnonzero(np.asarray(Y).ravel() == cls)
        if idx.size == 0:
            continue
        take = min(int(n_per_class), idx.size)
        picked.append(rng.choice(idx, size=take, replace=False))
    if not picked:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(picked)).astype(np.int64)


def stratified_subset(X: np.ndarray, Y: np.ndarray, split: str, n_per_class: int,
                      seed: int = 20261201) -> tuple[np.ndarray, np.ndarray]:
    """对**已加载**的数组做分层抽样（``scripts/prepare_csth.py`` 用）。

    口径与 :func:`load_subset` 一致：同一 ``(split, seed, n_per_class)`` 得到同一批序列。
    """
    X = np.asarray(X)
    Y = np.asarray(Y).ravel()
    if n_per_class is None or n_per_class <= 0:
        return X, Y
    if n_per_class >= max(int((Y == 0).sum()), int((Y == 1).sum())):
        return X, Y
    idx = stratified_indices(Y, split, n_per_class, seed)
    return X[idx], Y[idx]


def load_subset(split: str, n_per_class: int | None = None,
                seed: int = 20261201) -> tuple[np.ndarray, np.ndarray]:
    """加载 split 并做**分层子集抽样**（每类各 ``n_per_class`` 条）。

    ``n_per_class=None`` → 返回该 split 的全部数据。
    抽样固定随机种子（默认 ``20261201``，与 ``config.yaml`` 的 ``project.seed`` 一致），
    同一 split + 同一种子可完全复现。
    """
    split = str(split).lower()
    X, Y = load_split(split)
    return stratified_subset(X, Y, split, n_per_class, seed) if n_per_class \
        else (X, Y)


def _count_classes(Y: np.ndarray) -> dict:
    return {"n": int(Y.size), "pos": int((Y == 1).sum()), "neg": int((Y == 0).sum())}


def dataset_summary() -> dict:
    """数据集概况，供报告与自检直接打印。

    返回::

        {
          "available": bool,
          "source": "subset" | "pt" | "none",
          "root": "<项目 data/csth 绝对路径>",
          "upstream": "<上游 .pt 目录>",
          "subset_file": "<npz 路径或 None>",
          "splits": {"train": {"n","pos","neg"}, "val": ..., "test": ...},
          "shape": [200, 3],
          "variables": {"en": [...], "cn": {...}},
          "license": "CC BY-NC 4.0",
          "citation": "..."
        }
    """
    src = available_source()
    out = {
        "available": src != "none",
        "source": src,
        "root": str(data_dir()),
        "upstream": str(UPSTREAM_DIR),
        "subset_file": str(subset_path()) if subset_path().exists() else None,
        "shape": [SEQ_LEN, N_VARS],
        "variables": {"en": list(VARIABLE_NAMES), "cn": dict(VARIABLE_CN)},
        "license": "CC BY-NC 4.0",
        "citation": ("Yousef, I., Shah, S. L., & Gopaluni, R. B. (2025). "
                     "The CSTH Dataset. UBC Dataverse. doi:10.5683/SP3/8FXNGM"),
        "splits": {},
    }
    if src == "none":
        return out

    for split in ("train", "val", "test"):
        try:
            _, Y = load_split(split)
            out["splits"][split] = _count_classes(Y)
        except (OSError, ValueError, KeyError) as exc:  # pragma: no cover
            out["splits"][split] = {"n": 0, "pos": 0, "neg": 0, "error": str(exc)}
    return out


__all__ = [
    "VARIABLE_NAMES", "VARIABLE_CN", "SEQ_LEN", "N_VARS", "SUBSET_NAME", "UPSTREAM_DIR",
    "is_available", "available_source", "data_dir", "subset_path",
    "read_pt", "load_split", "load_subset", "stratified_indices", "stratified_subset",
    "dataset_summary",
]
