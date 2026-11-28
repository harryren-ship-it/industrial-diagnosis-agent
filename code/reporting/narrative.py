# code/reporting/narrative.py
"""提示词 + fail-closed 校验 + 规则兜底：把数值模型的结论翻译成中文诊断叙述。

角色分离（全项目一致）：
    数值模型负责"算" —— 故障类别、置信度、异常变量清单都由上游给出；
    本模块负责"说" —— 只把上面这些结论组织成自然语言，绝不额外推断。

fail-closed：
    模型输出必须过结构校验（字段齐全、长度合理、不得编造变量名）；
    不合格就退回确定性规则摘要，绝不把可疑文本当成诊断结论。

输入数据结构（上游按此传入）：
    fault_info = {
        "fault_id": 1,
        "fault_name": "A/C进料比阶跃变化",
        "confidence": 0.96,
        "is_confident": True,
        "top3_probas": [{"id": 1, "name": "...", "prob": 0.96}, ...],
    }
    anomalous_vars = [
        {"variable": "Var_3", "anomaly_score": 2.4, "shift": "high",
         "shift_score": 1.8, "trend": "rising", "trend_score": 1.2},
        ...
    ]
    shift ∈ {high, low, normal}，trend ∈ {rising, falling, stable}

对外接口：
    DIAG_FIELDS, ADVICE_FIELDS, VARIABLE_META
    build_prompt / check_diagnosis / check_advice
    fallback_diagnosis / fallback_advice
    diagnosis_reasoning / generate_advice / llm_health
"""
from __future__ import annotations

from config import cfg
from reporting.llm import (
    LLMError,
    backend_is_available,
    chat,
    clean_text,
    extract_variables,
    is_invented_variable,
    no_think_suffix,
    resolve_local_model,
)

DIAG_FIELDS = ("故障源头", "支持证据", "不确定部分", "建议检查")
ADVICE_FIELDS = ("立即措施", "排查步骤", "监控指标", "注意事项")

MIN_LEN = 40        # 少于这个字符数说明模型没好好回答
MAX_LEN = 2000      # 多于这个字符数说明模型跑题了
MAX_VARS_IN_PROMPT = 10     # 清单最多喂前 10 个变量，避免超上下文

# ============================================================
# TE 过程 52 个变量的中文名 / 类型 / 单位（内联，保持本模块自包含）
#   measured = 测量变量，composition = 成分，manipulated = 操纵变量
# ============================================================

VARIABLE_META = {
    "Var_1": {"name": "A进料流量", "type": "measured", "unit": "kscmh"},
    "Var_2": {"name": "D进料流量", "type": "measured", "unit": "kg/h"},
    "Var_3": {"name": "E进料流量", "type": "measured", "unit": "kg/h"},
    "Var_4": {"name": "A/C总进料流量", "type": "measured", "unit": "kscmh"},
    "Var_5": {"name": "循环流量", "type": "measured", "unit": "kscmh"},
    "Var_6": {"name": "反应器进料率", "type": "measured", "unit": "kscmh"},
    "Var_7": {"name": "反应器压力", "type": "measured", "unit": "kPa"},
    "Var_8": {"name": "反应器液位", "type": "measured", "unit": "%"},
    "Var_9": {"name": "反应器温度", "type": "measured", "unit": "℃"},
    "Var_10": {"name": "放空率", "type": "measured", "unit": "kscmh"},
    "Var_11": {"name": "分离器温度", "type": "measured", "unit": "℃"},
    "Var_12": {"name": "分离器液位", "type": "measured", "unit": "%"},
    "Var_13": {"name": "分离器压力", "type": "measured", "unit": "kPa"},
    "Var_14": {"name": "分离器底流", "type": "measured", "unit": "m³/h"},
    "Var_15": {"name": "汽提塔液位", "type": "measured", "unit": "%"},
    "Var_16": {"name": "汽提塔压力", "type": "measured", "unit": "kPa"},
    "Var_17": {"name": "汽提塔底流", "type": "measured", "unit": "m³/h"},
    "Var_18": {"name": "汽提塔温度", "type": "measured", "unit": "℃"},
    "Var_19": {"name": "汽提塔蒸汽流量", "type": "measured", "unit": "kg/h"},
    "Var_20": {"name": "压缩机功率", "type": "measured", "unit": "kW"},
    "Var_21": {"name": "反应器冷却水出口温度", "type": "measured", "unit": "℃"},
    "Var_22": {"name": "冷凝器冷却水出口温度", "type": "measured", "unit": "℃"},
    "Var_23": {"name": "成分A(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_24": {"name": "成分B(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_25": {"name": "成分C(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_26": {"name": "成分D(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_27": {"name": "成分E(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_28": {"name": "成分F(反应器进料)", "type": "composition", "unit": "mol%"},
    "Var_29": {"name": "成分A(放空)", "type": "composition", "unit": "mol%"},
    "Var_30": {"name": "成分B(放空)", "type": "composition", "unit": "mol%"},
    "Var_31": {"name": "成分C(放空)", "type": "composition", "unit": "mol%"},
    "Var_32": {"name": "成分D(放空)", "type": "composition", "unit": "mol%"},
    "Var_33": {"name": "成分E(放空)", "type": "composition", "unit": "mol%"},
    "Var_34": {"name": "成分F(放空)", "type": "composition", "unit": "mol%"},
    "Var_35": {"name": "成分G(放空)", "type": "composition", "unit": "mol%"},
    "Var_36": {"name": "成分H(放空)", "type": "composition", "unit": "mol%"},
    "Var_37": {"name": "成分D(产品)", "type": "composition", "unit": "mol%"},
    "Var_38": {"name": "成分E(产品)", "type": "composition", "unit": "mol%"},
    "Var_39": {"name": "成分F(产品)", "type": "composition", "unit": "mol%"},
    "Var_40": {"name": "成分G(产品)", "type": "composition", "unit": "mol%"},
    "Var_41": {"name": "成分H(产品)", "type": "composition", "unit": "mol%"},
    "Var_42": {"name": "D进料阀", "type": "manipulated", "unit": "%"},
    "Var_43": {"name": "E进料阀", "type": "manipulated", "unit": "%"},
    "Var_44": {"name": "A进料阀", "type": "manipulated", "unit": "%"},
    "Var_45": {"name": "A/C进料阀", "type": "manipulated", "unit": "%"},
    "Var_46": {"name": "压缩机循环阀", "type": "manipulated", "unit": "%"},
    "Var_47": {"name": "放空阀", "type": "manipulated", "unit": "%"},
    "Var_48": {"name": "分离器液体阀", "type": "manipulated", "unit": "%"},
    "Var_49": {"name": "汽提塔液体阀", "type": "manipulated", "unit": "%"},
    "Var_50": {"name": "汽提塔蒸汽阀", "type": "manipulated", "unit": "%"},
    "Var_51": {"name": "反应器冷却水阀", "type": "manipulated", "unit": "%"},
    "Var_52": {"name": "冷凝器冷却水阀", "type": "manipulated", "unit": "%"},
}

# ============================================================
# 提示词
# ============================================================

DIAGNOSIS_SYSTEM_PROMPT = """你是化工过程故障诊断助手。你只能使用用户给出的故障分类结果和异常变量清单。

硬性规则：
1. 只允许引用【异常变量清单】里出现过的变量编号，禁止编造任何变量名、数值或设备名称；
2. 禁止凭猜测断言阀门损坏、管路堵塞、泵故障、传感器故障等具体器件结论；
3. 禁止把下游响应变量说成故障源头；
4. 禁止输出 markdown 标题、表格、代码块、开场白或结束语，也不要复述本规则；
5. 清单已经给出每个变量的变化方向（偏高/偏低、上升/下降/平稳），直接使用，不要声称缺少方向信息。

必须严格输出下面四行，顺序不变，每行以字段名加中文冒号开头：
故障源头：一句话说明最可能的源头
支持证据：引用清单里的变量编号及其变化方向
不确定部分：一句话；若没有就写"无"
建议检查：2~4 个检查项，用分号分隔"""

ADVICE_SYSTEM_PROMPT = """你是化工操作指导助手。你只能基于给定的诊断结论写操作建议。

硬性规则：
1. 禁止引入新的故障假设，禁止编造变量名、数值或设定值；
2. 禁止输出 markdown 标题、表格、代码块、开场白或结束语，也不要复述本规则；
3. 建议必须可执行，并明确说明结论尚未经现场确认。

必须严格输出下面四行，顺序不变，每行以字段名加中文冒号开头：
立即措施：一句话
排查步骤：2~3 步，用分号分隔
监控指标：引用变量编号及其物理含义
注意事项：一句话"""

# 方向的中文说法：清单里已给方向，提示词里要直接说明，避免模型说"缺少方向信息"
_TREND_CN = {"rising": "上升", "falling": "下降", "stable": "平稳"}
_SHIFT_CN = {"high": "偏高", "low": "偏低", "normal": "接近正常"}


def _var_label(var_id: str) -> str:
    """变量编号 → 中文名；查不到就原样返回编号。"""
    return (VARIABLE_META.get(var_id) or {}).get("name") or var_id


def _var_name_unit(var_id: str) -> str:
    """变量编号 → 「中文名/单位」，用于兜底摘要。"""
    meta = VARIABLE_META.get(var_id) or {}
    name = meta.get("name") or var_id
    unit = meta.get("unit")
    return f"{name}/{unit}" if unit else name


def _num_tag(value, template: str) -> str:
    """数值型注释，非数字就返回空串（小模型不需要 None/NaN）。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return template.format(value)
    return ""


def _build_diagnosis_user_prompt(fault_info: dict, anomalous_vars: list, context: str = "") -> str:
    """拼诊断提示词的 user 部分（中文）。"""
    fault_info = fault_info or {}
    conf = float(fault_info.get("confidence", 0.0) or 0.0)
    score_label = "未校准判定得分" if fault_info.get("calibrated") is False else "置信度"
    uncertain_tag = "达到复核阈值" if fault_info.get("is_confident") else "低于阈值，需人工确认"

    lines = [
        "【故障分类结果】",
        f"类别：故障 {fault_info.get('fault_id')} - {fault_info.get('fault_name', '未知')}",
        f"{score_label}：{conf:.1%}（{uncertain_tag}）",
    ]
    top3 = fault_info.get("top3_probas") or []
    if top3:
        lines.append("Top-3：" + "；".join(
            f"{t.get('name')} {float(t.get('prob', 0.0) or 0.0):.1%}" for t in top3[:3]
        ))

    shown = (anomalous_vars or [])[:MAX_VARS_IN_PROMPT]
    lines += [
        "",
        f"【异常变量清单】（只能引用以下 {len(shown)} 个变量，编号原样抄写）",
        "字段说明：偏离得分=相对正常工况的偏离强度；"
        "水平=当前值相对正常是偏高还是偏低（括号内是 σ）；"
        "走向=窗口内是在上升、下降还是已停在新水平（平稳）。"
        "清单已给出方向，不要声称缺少方向信息。",
    ]
    if not shown:
        lines.append("- （本窗口没有检出显著异常变量）")
    for v in shown:
        vid = v.get("variable") or ""
        trend = _TREND_CN.get(v.get("trend"), v.get("trend") or "未知")
        shift = _SHIFT_CN.get(v.get("shift"), v.get("shift") or "未知")
        s_tag = _num_tag(v.get("shift_score"), "（{:+.1f}σ）")
        t_tag = _num_tag(v.get("trend_score"), "（{:.1f}×自身波动）")
        score = v.get("anomaly_score")
        score = f"{score}" if score is not None else "—"
        lines.append(f"- {vid}（{_var_label(vid)}）偏离得分={score} 水平={shift}{s_tag} 走向={trend}{t_tag}")

    if context:
        lines += ["", "【数据摘要】", str(context)[:500]]

    lines += ["", "请按四行格式输出诊断。"]
    return "\n".join(lines)


def build_prompt(fault_info: dict, anomalous_vars: list, context: str = "") -> tuple:
    """构造诊断提示词。

    返回 (system, user)，两者都是中文提示词。
    模型名含 qwen3 且 llm.disable_thinking 为真时，system 追加 /no_think 软开关
    （配合请求体里的 think:false 双保险）。
    """
    model_name, _, _ = resolve_local_model()
    system = DIAGNOSIS_SYSTEM_PROMPT + no_think_suffix(model_name)
    if (fault_info or {}).get("calibrated") is False:
        system += "\n分类数值是未校准判定得分，不是真实概率；不得写成概率置信度。异常变量是正常参照偏离线索，不能单独证明根因。"
    user = _build_diagnosis_user_prompt(fault_info, anomalous_vars or [], context)
    return system, user


def build_advice_prompt(diagnosis_text: str, current_params: str = "") -> tuple:
    """构造建议提示词。返回 (system, user)。"""
    model_name, _, _ = resolve_local_model()
    system = ADVICE_SYSTEM_PROMPT + no_think_suffix(model_name)
    user = (f"【诊断结论】\n{diagnosis_text}\n\n"
            f"请按四行格式输出操作建议。")
    if current_params:
        user += f"\n\n【当前主要参数】\n{str(current_params)[:400]}"
    return system, user


# ============================================================
# fail-closed 校验
# ============================================================

def _problems(text: str, fields, allowed: set) -> list:
    """返回不通过的原因列表；空列表表示通过。"""
    issues = []
    if not text or not text.strip():
        return ["内容为空"]
    if len(text) < MIN_LEN:
        issues.append(f"内容过短（{len(text)} 字符，<{MIN_LEN}）")
    if len(text) > MAX_LEN:
        issues.append(f"内容过长（{len(text)} 字符，>{MAX_LEN}），可能跑题")
    missing = [f for f in fields if f not in text]
    if missing:
        issues.append("缺少字段：" + "、".join(missing))
    invented = sorted((v for v in extract_variables(text) if is_invented_variable(v)),
                      key=lambda v: int(v.split("_")[1]))
    if invented:
        issues.append("编造了不存在的变量（超出 Var_1~Var_52）：" + "、".join(invented))
    return issues


def _warnings(text: str, allowed: set) -> list:
    """通过校验，但值得记录的提示（例如引用了清单外、但确实存在的变量）。"""
    if not allowed:
        return []
    outside = extract_variables(text) - set(allowed)
    outside = sorted((v for v in outside if not is_invented_variable(v)),
                     key=lambda v: int(v.split("_")[1]))
    if outside:
        return [f"引用了清单外但确实存在的变量：{'、'.join(outside)}"]
    return []


def check_diagnosis(text: str) -> tuple:
    """校验诊断输出。返回 (problems, warnings)；problems 非空 → 判不合格。

    注意：本函数按接口约定只接收文本；"引用了清单外变量"这类需要白名单的提示，
    由 diagnosis_reasoning() 内部用 _warnings() 补充。
    """
    return _problems(text, DIAG_FIELDS, set()), []


def check_advice(text: str) -> tuple:
    """校验建议输出。返回 (problems, warnings)；problems 非空 → 判不合格。"""
    return _problems(text, ADVICE_FIELDS, set()), []


# ============================================================
# 确定性规则兜底（模型不可用 / 输出不可信时使用）
# ============================================================

def fallback_diagnosis(fault_info: dict, anomalous_vars: list) -> str:
    """确定性规则摘要：完全由上游数值结论拼出，不依赖任何模型。

    仍然严格输出 DIAG_FIELDS 四行，格式与模型输出一致。
    """
    fault_info = fault_info or {}
    anomalous_vars = anomalous_vars or []
    name = fault_info.get("fault_name") or f"故障 {fault_info.get('fault_id')}"
    conf = float(fault_info.get("confidence", 0.0) or 0.0)

    evidence = "；".join(
        f"{v.get('variable')}（{_var_label(v.get('variable'))}）"
        f"水平{_SHIFT_CN.get(v.get('shift'), '异常')}、走向{_TREND_CN.get(v.get('trend'), '异常')}，"
        f"偏离得分 {v.get('anomaly_score')}"
        for v in anomalous_vars[:3]
    ) or "本窗口未检出显著异常变量"

    checks = [
        f"核对 {v.get('variable')}（{_var_name_unit(v.get('variable'))}）的测量回路与相应调节阀"
        for v in anomalous_vars[:3]
    ]
    checks.append("与正常工况基准对比，确认偏离是否持续")
    checks.append("复核分类器输入窗口，排除工况切换造成的假象")

    uncalibrated = fault_info.get("calibrated") is False
    score_label = "未校准判定得分" if uncalibrated else "置信度"
    uncertain = ("判定得分未校准为真实概率；统计偏离线索不能单独证明故障根因。" if uncalibrated
                 else "分类结果仍需结合工况复核。")
    if not fault_info.get("is_confident"):
        uncertain += f" {score_label} {conf:.1%} 低于复核阈值。"

    return "\n".join([
        f"故障源头：当前窗口判定为「{name}」（{score_label} {conf:.1%}），需结合实际工况确认。",
        f"支持证据：{evidence}。",
        f"不确定部分：{uncertain}",
        "建议检查：" + "；".join(checks[:4]),
    ])


def fallback_advice(diagnosis_text: str) -> str:
    """确定性操作建议：从诊断文本里抽出变量编号，拼出四行建议。"""
    used = sorted((v for v in extract_variables(diagnosis_text or "")
                   if not is_invented_variable(v)), key=lambda v: int(v.split("_")[1]))[:3]
    monitor = "、".join(f"{v}（{_var_name_unit(v)}）" for v in used) or "关键工艺变量与产品质量指标"

    return "\n".join([
        "立即措施：保持工艺运行在安全边界内，暂不擅自调整设定值，通知工艺工程师复核诊断结论。",
        "排查步骤：按支持证据列出的变量逐一核对现场测量与控制回路；"
        "确认测量可信后再判断是否为真实工艺偏差；必要时调取同工况历史数据横向比对。",
        f"监控指标：持续监视 {monitor} 的均值与波动趋势。",
        "注意事项：本建议由分类器结果推导，未经现场确认，不得作为直接操作依据。",
    ])


# ============================================================
# 来源标注（可审计）
# ============================================================

def _short(text, limit: int = 120) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _with_source(text: str, res: dict = None, fallback_reason: str = None,
                 warnings=None) -> str:
    """在正文后追加全角方括号来源标注，便于审计每段文字从哪来。"""
    if fallback_reason is not None:
        notes = [f"［来源：规则兜底 · 原因：{_short(fallback_reason)}］"]
    else:
        res = res or {}
        notes = [f"［来源：local-ollama · {res.get('model')} · "
                 f"{float(res.get('elapsed') or 0.0):.1f}s · 校验通过］"]
    if warnings:
        notes.append("［提示：" + "；".join(warnings) + "］")
    return text.rstrip() + "\n\n" + "\n".join(notes)


# ============================================================
# 两个主入口（永远返回可用文本，绝不抛异常）
# ============================================================

def diagnosis_reasoning(fault_info: dict, anomalous_vars: list,
                        context: str = "", **kw) -> str:
    """诊断叙述主入口。

    流程：构造提示词 → 调本地模型 → clean_text → fail-closed 校验
          → 通过则附来源标注返回；不通过则退回 fallback_diagnosis()。

    kw 透传给 llm.chat（model / temperature / max_tokens / timeout / max_tokens 等）。

    :param fault_info: 上游分类器结论，见模块开头的数据结构说明
    :param anomalous_vars: 上游异常变量清单
    :param context: 可选的数据摘要文本（会截断到 500 字符）
    :return: 四行诊断 + 一行全角方括号来源标注；任何失败都降级而非抛异常
    """
    anomalous_vars = anomalous_vars or []
    allowed = {v.get("variable") for v in anomalous_vars if v.get("variable")}
    system = build_prompt(fault_info, anomalous_vars, context)[0]
    user = _build_diagnosis_user_prompt(fault_info, anomalous_vars, context)

    try:
        res = chat(system, user, **kw)
        text = clean_text(res.get("text") or "")
        issues = _problems(text, DIAG_FIELDS, allowed)
        if issues:
            raise LLMError("；".join(issues))
        return _with_source(text, res, warnings=_warnings(text, allowed))
    except Exception as e:
        return _with_source(fallback_diagnosis(fault_info, anomalous_vars),
                            fallback_reason=str(e))


def generate_advice(diagnosis_text: str, current_params: str = "", **kw) -> str:
    """操作建议主入口。流程与 diagnosis_reasoning 一致，校验字段换成 ADVICE_FIELDS。

    :param diagnosis_text: 上一步的诊断叙述（可以带来源标注行）
    :param current_params: 可选，当前主要工艺参数文本
    :return: 四行建议 + 一行全角方括号来源标注；任何失败都降级而非抛异常
    """
    system, user = build_advice_prompt(diagnosis_text, current_params)

    try:
        res = chat(system, user, **kw)
        text = clean_text(res.get("text") or "")
        issues = _problems(text, ADVICE_FIELDS, set())
        if issues:
            raise LLMError("；".join(issues))
        return _with_source(text, res)
    except Exception as e:
        return _with_source(fallback_advice(diagnosis_text), fallback_reason=str(e))


# ============================================================
# 健康检查（给入口脚本打印用）
# ============================================================

def llm_health() -> dict:
    """探测本地模型是否可用。返回 {"available": bool, "model": str, "note": str}。"""
    model, note, available = resolve_local_model()
    ok = backend_is_available()
    if ok:
        return {"available": True, "model": model,
                "note": f"{note}；本地共 {len(available)} 个模型：{'、'.join(available)}"}
    return {"available": False, "model": model,
            "note": f"未探测到本地 Ollama（{cfg.llm.native_url}）；"
                    f"请确认已启动：ollama serve。{note}"}
