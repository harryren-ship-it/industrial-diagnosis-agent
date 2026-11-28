# code/common.py
"""公共基础设施：UTF-8 控制台、路径解析、JSON 读写、计时与日志。

放在最底层，不依赖本项目其它模块，任何模块都可以安全导入。
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. 编码：Windows 控制台默认 GBK，直接 print 中文/emoji 会抛 UnicodeEncodeError，
#    统一在导入时就地把 stdout/stderr 切成 UTF-8。
# ---------------------------------------------------------------------------

def setup_console() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # 非 TextIOWrapper（如被重定向到管道）
            pass


setup_console()

# ---------------------------------------------------------------------------
# 2. 路径
# ---------------------------------------------------------------------------

# common.py 位于 <项目根>/code/common.py
CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent


def resolve(*parts) -> Path:
    """把相对路径按项目根目录解析；绝对路径原样返回。"""
    if not parts:
        return PROJECT_ROOT
    candidate = Path(*parts)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# 3. 文件读写
# ---------------------------------------------------------------------------

def dump_json(obj, path) -> Path:
    """写 JSON，中文不转义，便于直接人读。"""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)
    return p


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj):
    """numpy 标量 / 数组 → 原生类型，避免 json.dump 报 TypeError。"""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def write_text(path, text) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def read_text(path) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# 4. 计时与日志
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = "", verbose: bool = True):
    """with timer("训练"): ... → 结束时打印耗时，并把秒数放在 .elapsed。"""
    started = time.perf_counter()
    box = type("TimerBox", (), {"elapsed": 0.0})()
    try:
        yield box
    finally:
        box.elapsed = time.perf_counter() - started
        if verbose:
            print(f"    [耗时] {label or '耗时'} {box.elapsed:.1f} s")


def banner(title: str, char: str = "=") -> None:
    line = char * 78
    print(f"\n{line}\n  {title}\n{line}")


def step(index, total, title: str) -> None:
    print(f"\n[{index}/{total}] {title}")


def kv_table(rows, indent: str = "  ") -> None:
    """rows = [(键, 值), ...]，按最长键对齐打印。"""
    if not rows:
        return
    width = max(len(str(k)) for k, _ in rows)
    for key, value in rows:
        print(f"{indent}{str(key):<{width}} : {value}")


def fmt_pct(x, digits: int = 1) -> str:
    """0.924 → '92.4%'；容忍 None / NaN。"""
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def fmt_num(x, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "—"
