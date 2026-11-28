# code/reporting/llm.py
"""本地 LLM 调用层：只负责"说"，不负责"算"。

设计原则（与项目整体一致）：
1. 默认全程本地 —— 只调用本机 Ollama，不触网、不需要任何云端 API key；
2. 失败可见 —— 任何异常都抛带可读中文原因的 LLMError，绝不静默返回空串；
3. 可审计 —— 每次调用返回 后端 / 模型 / 耗时 / 生成速度，可写进报告；
4. 兼容老版本 —— 老 Ollama 不认识 think / keep_alive，会自动去掉后重试一次。

对外接口：
    TE_VAR_COUNT, LLMError
    clean_text / extract_variables / is_invented_variable
    list_local_models / resolve_local_model
    local_chat / chat
    backend_is_available / describe_backend
"""
from __future__ import annotations

import re
import time

try:
    import httpx
except ImportError as e:  # pragma: no cover - 环境缺依赖时给出可读提示
    raise ImportError("缺少 httpx，请先执行: pip install httpx") from e

from config import cfg

TE_VAR_COUNT = 52                      # TE 过程共 52 个变量
NO_THINK_SUFFIX = "\n/no_think"        # Qwen3 的软开关，配合 think=false 双保险

_TAGS_PATH = "/api/tags"               # Ollama 原生列模型接口
_V1_MODELS_PATH = "/v1/models"         # OpenAI 兼容列模型接口
_CHAT_PATH = "/api/chat"               # Ollama 原生对话接口

_VAR_RE = re.compile(r"[Vv][Aa][Rr][_\- ]?(\d+)")
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)


class LLMError(RuntimeError):
    """带可读中文原因的 LLM 调用异常。"""


# ============================================================
# 1. 文本工具
# ============================================================

def clean_text(text: str) -> str:
    """去掉思考块 <think...>...</think...>、去掉 ``` 代码围栏，再 strip。

    小模型经常把推理过程或代码围栏一起吐出来，必须在送校验前清掉。
    """
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    text = re.sub(r"^\s*```[a-zA-Z0-9_+-]*\s*$", "", text, flags=re.M)   # 独占一行的 ```lang
    text = text.replace("```", "")                                        # 行内残留
    return text.strip()


def extract_variables(text: str) -> set:
    """正则抓出文本里提到的 TE 变量，统一成 Var_N 形式。

    能识别 Var_12 / var12 / VAR-12 / Var 12 等写法，便于做变量白名单校验。
    """
    return {f"Var_{int(m)}" for m in _VAR_RE.findall(text or "")}


def is_invented_variable(var: str) -> bool:
    """判断变量是否凭空编造：编号不在 1..52 之内（含无法解析的情况）即算编造。"""
    parts = str(var or "").split("_")
    if len(parts) < 2:
        return True
    try:
        index = int(parts[1])
    except (TypeError, ValueError):
        return True
    return not (1 <= index <= TE_VAR_COUNT)


# ============================================================
# 2. 本地服务探测与模型名解析
# ============================================================

def _llm_conf(overrides: dict = None) -> dict:
    """取配置里的 llm 段（浅拷贝成普通 dict），再用 overrides 覆盖。

    这样调用方可以传 {"native_url": "http://127.0.0.1:59999"} 做故障注入测试，
    而 resolve_local_model 的缓存 key 也随之变化，不会读到旧结果。
    """
    base = dict(cfg.llm or {})
    base.update(overrides or {})
    return base


def list_local_models(native_url: str = None, timeout: float = 5.0) -> list:
    """列出本地推理服务里的模型名；探测失败返回空列表（不抛异常）。"""
    url = (native_url if native_url is not None else (cfg.llm or {}).get("native_url") or "") or ""
    url = url.rstrip("/")
    if not url:
        return []
    probes = (
        (_TAGS_PATH, lambda j: [m.get("name") or m.get("model") for m in j.get("models", [])]),
        (_V1_MODELS_PATH, lambda j: [m.get("id") for m in j.get("data", [])]),
    )
    for path, picker in probes:
        try:
            resp = httpx.get(url + path, timeout=timeout)
            resp.raise_for_status()
            names = [n for n in picker(resp.json()) if n]
            if names:
                return names
        except Exception:
            continue    # 换下一个探测接口；两个都失败说明服务不可用
    return []


def _pick_model(configured: str, available: list) -> tuple:
    """在可用模型列表里定位配置的模型名，返回 (最终使用名, 中文说明)。

    匹配顺序：精确匹配 → 忽略大小写匹配 → 模糊匹配（去 tag 前缀相等或互为子串）
    → 都不中就用配置名原样尝试并给出警告。
    """
    if not available:
        return configured, "本地服务未返回模型列表，直接按配置名调用"
    if not configured:
        return available[0], f"未配置模型名，自动选用 {available[0]}"
    if configured in available:
        return configured, "配置名精确匹配"
    low = configured.lower()
    for name in available:
        if name.lower() == low:
            return name, "忽略大小写匹配"
    for name in available:
        name_low = name.lower()
        if low.split(":")[0] == name_low.split(":")[0] or low in name_low or name_low in low:
            return name, f"模糊匹配到 {name}"
    return configured, f"警告：{configured} 不在本地模型列表 {available} 中，仍按配置名尝试"


_MODEL_CACHE = {}      # key=(native_url, model) -> (最终名, 说明, 可用列表)


def resolve_local_model(cfg: dict = None) -> tuple:
    """解析本地模型名并缓存，避免每次调用都去探测。返回 (模型名, 说明, 可用列表)。

    :param cfg: 可选，覆盖 config.yaml 的 llm 段（如 {"native_url": "...", "model": "..."}）
    """
    conf = _llm_conf(cfg)
    key = (conf.get("native_url"), conf.get("model"))
    if key not in _MODEL_CACHE:
        available = list_local_models(conf.get("native_url") or "")
        name, note = _pick_model(conf.get("model") or "", available)
        _MODEL_CACHE[key] = (name, note, available)
    return _MODEL_CACHE[key]


# ============================================================
# 3. 底层 HTTP 调用
# ============================================================

def _post(url: str, payload: dict, timeout: float):
    """POST JSON；把网络层异常统一翻译成带操作指引的 LLMError。"""
    try:
        return httpx.post(url, json=payload, timeout=timeout)
    except httpx.ConnectError as e:
        raise LLMError(
            f"连不上本地模型服务 {url}；请确认 Ollama 已启动：ollama serve"
            f"（或检查 config.yaml 的 llm.native_url）。原始错误: {e}"
        ) from e
    except httpx.TimeoutException as e:
        raise LLMError(
            f"本地模型 {timeout:.0f}s 内没有返回（首次加载模型或上下文过长都会这样）；"
            f"可调大 config.yaml 的 llm.timeout。原始错误: {e}"
        ) from e
    except Exception as e:
        raise LLMError(f"请求 {url} 失败: {e}") from e


def _ollama_chat(conf: dict, messages: list, temperature: float,
                 max_tokens: int, timeout: float) -> dict:
    """调用 Ollama /api/chat（stream=False），返回原始统计字段。"""
    url = (conf.get("native_url") or "").rstrip("/") + _CHAT_PATH
    payload = {
        "model": conf.get("model"),
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": int(conf.get("num_ctx") or 4096),
        },
    }
    if conf.get("keep_alive"):
        payload["keep_alive"] = conf["keep_alive"]
    if conf.get("disable_thinking"):
        payload["think"] = False        # 关掉 Qwen3 的思考块

    resp = _post(url, payload, timeout)
    if resp.status_code >= 400 and ("think" in payload or "keep_alive" in payload):
        # 老版本 Ollama 不认识 think / keep_alive，去掉后重试一次
        payload.pop("think", None)
        payload.pop("keep_alive", None)
        resp = _post(url, payload, timeout)
    if resp.status_code >= 400:
        raise LLMError(f"本地模型返回 HTTP {resp.status_code}: {resp.text[:300]}")

    try:
        data = resp.json()
    except ValueError as e:
        raise LLMError(f"本地模型返回的不是 JSON: {resp.text[:300]}") from e
    if data.get("error"):
        raise LLMError(f"本地模型报错: {data['error']}")

    content = (data.get("message") or {}).get("content") or ""
    return {
        "text": clean_text(content),
        "eval_count": int(data.get("eval_count") or 0),
        "eval_duration": float(data.get("eval_duration") or 0) / 1e9,
        "load_duration": float(data.get("load_duration") or 0) / 1e9,
        "done_reason": data.get("done_reason") or "",
    }


# ============================================================
# 4. 对外调用入口
# ============================================================

def local_chat(messages: list, model: str = None, temperature: float = None,
               max_tokens: int = None, timeout: float = None, **overrides) -> dict:
    """调用本地小模型。

    参数（None 表示用 config.yaml 的 llm 段）：
        messages    : [{"role": "system"/"user", "content": "..."}]
        model       : 显式指定模型名，覆盖配置
        temperature / max_tokens / timeout : 覆盖配置里的同名项
        **overrides : 其它 llm 段覆盖（如 native_url、num_ctx），故障注入测试用

    返回：
        {"text", "backend", "model", "note", "elapsed",
         "eval_count", "tokens_per_sec", "load_seconds"}

    失败一律抛 LLMError（带可读中文原因），绝不静默返回空串。
    """
    if not (cfg.llm or {}).get("enabled", True):
        raise LLMError("config.yaml 里 llm.enabled 为 false，已关闭本地模型调用")

    conf = _llm_conf(overrides)
    if model:
        conf["model"] = model                     # 显式指定优先，且跳过列表解析
        resolved, note, available = model, "调用方显式指定模型名", \
            list_local_models(conf.get("native_url") or "")
    else:
        resolved, note, available = resolve_local_model(conf)
    if not resolved:
        raise LLMError(
            "没有配置本地模型名；请在 config.yaml 的 llm.model 填写"
            "（可用 `ollama list` 查看本机已有模型）"
        )
    conf["model"] = resolved

    temperature = float(conf.get("temperature", 0.2)) if temperature is None else float(temperature)
    max_tokens = int(conf.get("max_tokens", 700)) if max_tokens is None else int(max_tokens)
    timeout = float(conf.get("timeout", 180)) if timeout is None else float(timeout)

    started = time.time()
    kind = (conf.get("kind") or "ollama").lower()
    if kind != "ollama":
        raise LLMError(f"本项目只支持本地 Ollama（kind=ollama），当前 kind={kind}")
    out = _ollama_chat(conf, messages, temperature, max_tokens, timeout)
    backend = "local-ollama"
    elapsed = time.time() - started

    if not out["text"]:
        raise LLMError(
            f"本地模型 {resolved} 返回了空内容（{elapsed:.1f}s）；"
            f"可能是模型仍在加载或 num_predict 太小，可重试一次"
        )

    gen_seconds = out.get("eval_duration") or 0.0
    return {
        "text": out["text"],
        "backend": backend,
        "model": resolved,
        "note": note,
        "elapsed": elapsed,
        "eval_count": out.get("eval_count") or 0,
        "tokens_per_sec": (out.get("eval_count") or 0) / gen_seconds if gen_seconds > 0 else 0.0,
        "load_seconds": out.get("load_duration") or 0.0,
        "done_reason": out.get("done_reason") or "",
        "available_models": available,
    }


def chat(system: str, user: str, **kw) -> dict:
    """便捷包装：把 system / user 拼成 messages 后调 local_chat。

    kw 直接透传给 local_chat（model / temperature / max_tokens / timeout / 其它覆盖项）。
    """
    messages = [
        {"role": "system", "content": system or ""},
        {"role": "user", "content": user or ""},
    ]
    return local_chat(messages, **kw)


def no_think_suffix(model: str = None) -> str:
    """Qwen3 且 disable_thinking 为真时，返回 user 末尾要追加的 /no_think 软开关。"""
    conf = _llm_conf()
    if not conf.get("disable_thinking"):
        return ""
    name = (model or conf.get("model") or "").lower()
    return NO_THINK_SUFFIX if "qwen3" in name else ""


def backend_is_available() -> bool:
    """探测 Ollama 是否在跑、且真的有可用模型。"""
    return bool(list_local_models((cfg.llm or {}).get("native_url") or ""))

def describe_backend() -> str:
    """一行中文描述，给启动横幅 / 报告用。"""
    conf = _llm_conf()
    url = conf.get("native_url")
    if not conf.get("enabled", True):
        return "本地大模型已关闭（config.yaml: llm.enabled=false），全部输出走规则兜底"
    model, note, available = resolve_local_model(conf)
    if available:
        return (f"本地小模型 {model} @ {url}"
                f"（{note}；本地共 {len(available)} 个模型：{'、'.join(available)}）")
    return (f"本地小模型 {model or '(未配置)'} @ {url}"
            f"（未探测到服务，请确认 Ollama 已启动：ollama serve；{note}）")
