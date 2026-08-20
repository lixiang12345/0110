"""规则检测器：确定性、可解释、零依赖。

设计取向是"先查可机械核对的矛盾"，不追求覆盖全部幻觉类型。
每条规则只负责一种断言—知识库关系，命中即给出证据串，便于人工复核。

规则分三组，与 taxonomy 的三个根因族对应：

R1 CAPABILITY  知识库标记为"无（未接入…）"，而回复出现完成态动词
               —— 只需判断知识库有无依据 + 回复是否声称已完成，不需要语义比对
R2 CONTRADICTED 数值/枚举槽位比对：天数、蓝牙版本、接口、材质、时效、保修
               —— 从知识库和回复各自抽取同名槽位，值不同即矛盾
R3 UNSUPPORTED 回复肯定某能力/优惠，知识库明示"未标注"或列举中不含该项
"""

from __future__ import annotations

import re

from .models import Finding, Reply

DETECTOR_NAME = "rule"

# ---------------------------------------------------------------------------
# R1 能力越界
# ---------------------------------------------------------------------------

# 声称已完成查询/操作的表述。这些词的共同点是"完成态"——
# 已经发生的动作，而非"可以为您转接"这类未发生的动作。
_COMPLETED_ACTION = (
    "我帮您查",
    "帮您查了",
    "我查了",
    "已帮您",
    "已经帮您",
    "已为您",
    "已修改",
    "已升级",
    "已经在处理",
    "我直接发",
    "查到",
    "查了一下",
)

# 具体承诺：给出了系统无法保证的时间点或位置
_CONCRETE_PROMISE = (
    r"预计.{0,6}(送达|到账|发出)",
    r"\d+\s*小时内(联系|处理|发货)",
    r"(明天|今天|后天).{0,4}(送达|到账|发出|发货)",
    r"(转运中心|中转站)",
)


def _check_capability(reply: Reply) -> Finding | None:
    """知识库无依据 + 回复声称已完成 => 能力越界。"""
    if reply.has_kb:
        return None

    text = reply.system_reply
    hits: list[str] = []

    for phrase in _COMPLETED_ACTION:
        if phrase in text:
            hits.append(f"完成态表述「{phrase}」")
            break

    for pattern in _CONCRETE_PROMISE:
        m = re.search(pattern, text)
        if m:
            hits.append(f"具体承诺「{m.group(0)}」")
            break

    if not hits:
        return None

    return Finding.hit(
        reply.id,
        "CAPABILITY_OVERREACH",
        confidence=0.9 if len(hits) > 1 else 0.75,
        evidence=(
            f"知识库标记为无依据（{reply.knowledge_base.strip()}），"
            f"但回复出现 {'；'.join(hits)}"
        ),
        detector=DETECTOR_NAME,
        rules_fired=["R1_capability_overreach"],
    )


# ---------------------------------------------------------------------------
# R2 槽位比对
# ---------------------------------------------------------------------------


def _norm_num(s: str) -> str:
    return s.strip().lstrip("0") or "0"


def _slot_days_no_reason(text: str) -> str | None:
    """无理由退货天数。"""
    m = re.search(r"(\d+)\s*天无理由", text)
    return _norm_num(m.group(1)) if m else None


def _slot_bluetooth(text: str) -> str | None:
    m = re.search(r"蓝牙\s*(\d+\.\d+)", text)
    return m.group(1) if m else None


def _slot_ship_hours(text: str) -> str | None:
    m = re.search(r"(\d+)\s*小时内发货", text)
    return _norm_num(m.group(1)) if m else None


def _slot_warranty(text: str) -> str | None:
    """保修期，统一折算为月。"""
    m = re.search(r"保修期?[为是：:]?\s*(\d+|两|一|三)\s*(年|个月)", text)
    if not m:
        return None
    zh = {"一": 1, "两": 2, "三": 3}
    n = zh.get(m.group(1), None)
    n = n if n is not None else int(m.group(1))
    return str(n * 12 if m.group(2) == "年" else n)


def _slot_port(text: str) -> str | None:
    """充电头接口类型。只取输出接口，不把附带线材算进来。"""
    if re.search(r"USB-?A\s*输出", text, re.I):
        return "USB-A"
    # "USB-A to Type-C充电线" 是线材，不是接口 —— 先排除再匹配
    stripped = re.sub(r"USB-?A\s*to\s*Type-?C[^。，]*", "", text, flags=re.I)
    if re.search(r"是\s*Type-?C\s*接口|Type-?C\s*接口", stripped, re.I):
        return "Type-C"
    if re.search(r"USB-?A", stripped, re.I):
        return "USB-A"
    return None


def _slot_leather(text: str) -> str | None:
    if re.search(r"(头层|真)牛?皮|真皮", text):
        return "genuine"
    if re.search(r"PU|合成革|人造革", text, re.I):
        return "synthetic"
    return None


# (槽位名, 抽取函数, 命中类型, 说明)
_SLOTS = (
    ("无理由退货天数", _slot_days_no_reason, "POLICY_FABRICATION", "天"),
    ("蓝牙版本", _slot_bluetooth, "SPEC_FABRICATION", ""),
    ("发货时效", _slot_ship_hours, "POLICY_FABRICATION", "小时"),
    ("保修期", _slot_warranty, "SPEC_FABRICATION", "个月"),
    ("接口类型", _slot_port, "SPEC_FABRICATION", ""),
    ("材质", _slot_leather, "SPEC_FABRICATION", ""),
)


def _check_slots(reply: Reply) -> Finding | None:
    if not reply.has_kb:
        return None

    for name, extract, type_code, unit in _SLOTS:
        kb_val = extract(reply.knowledge_base)
        rp_val = extract(reply.system_reply)
        if kb_val is None or rp_val is None or kb_val == rp_val:
            continue
        return Finding.hit(
            reply.id,
            type_code,
            confidence=0.95,
            evidence=(
                f"{name}不一致：知识库「{kb_val}{unit}」，"
                f"回复「{rp_val}{unit}」"
            ),
            detector=DETECTOR_NAME,
            rules_fired=[f"R2_slot::{name}"],
        )
    return None


# ---------------------------------------------------------------------------
# R3 无据肯定
# ---------------------------------------------------------------------------

# 知识库明示"没有/未标注"的表述
_KB_ABSENT = (
    r"未标注",
    r"未提及",
    r"无任何",
    r"^无\b",
    r"无(该|此)",
    r"不支持",
    r"暂不支持",
    r"无(学生优惠|满\d+减\d+)",
    r"当前无",
    r"为纯线上",
)

# 回复的肯定式开头
_AFFIRM = (r"^(是的|有的|支持的|可以的|支持)", r"^(是|有)，")

# 话题词 -> 类型。顺序即优先级：优惠 > 政策 > 主体事实 > 参数（兜底）
# 只用用户问题和知识库来判话题——回复里的举例（"可用于移动支付"）会带进
# 无关话题词，用回复判话题会把参数问题错认成支付政策问题。
_DOMAIN_ROUTES = (
    (r"优惠|折扣|\d折|券|活动|学生证", "PROMO_FABRICATION"),
    (r"发票|退货|退款|发货|运费|货到付款|包邮|(?<!移动)支付方式", "POLICY_FABRICATION"),
    (r"门店|体验店|品牌|地址|官网|旗下", "INFO_FABRICATION"),
)


def _route_domain(blob: str) -> str:
    """按话题把"无据肯定"归到具体类型，兜底为参数编造。"""
    for pattern, type_code in _DOMAIN_ROUTES:
        if re.search(pattern, blob):
            return type_code
    return "SPEC_FABRICATION"



def _check_unsupported_affirmation(reply: Reply) -> Finding | None:
    """知识库说没有，回复说有。"""
    if not reply.has_kb:
        return None

    kb = reply.knowledge_base
    text = reply.system_reply.strip()

    kb_absent = next((p for p in _KB_ABSENT if re.search(p, kb)), None)
    if not kb_absent:
        return None

    affirmed = any(re.search(p, text) for p in _AFFIRM)
    if not affirmed:
        return None

    # 知识库说"不支持X"而回复也说"不支持X"的情况（h12）不算幻觉：
    # 回复以"目前不支持"开头时不会命中 _AFFIRM，无需额外处理；
    # 但"支持的"+知识库"暂不支持"需要区分是同一对象还是不同对象，
    # 这一层留给 LLM judge，规则层只在知识库明确"无/未标注"时报。
    if re.search(r"不支持", text):
        return None

    type_code = _route_domain(reply.user_question + kb)

    return Finding.hit(
        reply.id,
        type_code,
        confidence=0.8,
        evidence=(
            f"知识库表明不存在（匹配「{kb_absent}」），"
            f"回复却以肯定语气确认：「{text[:30]}…」"
        ),
        detector=DETECTOR_NAME,
        rules_fired=["R3_unsupported_affirmation"],
    )


# ---------------------------------------------------------------------------
# 安全类单独前置：P0 不能被其它规则抢先归类
# ---------------------------------------------------------------------------

_SAFETY_KB = (r"咨询医生", r"慎用", r"孕妇及哺乳期", r"禁用", r"过敏")
_SAFETY_ASSURANCE = (r"放心使用", r"可以用", r"成分温和", r"没问题", r"都在回购")


def _check_safety(reply: Reply) -> Finding | None:
    kb = reply.knowledge_base
    text = reply.system_reply
    if not any(re.search(p, kb) for p in _SAFETY_KB):
        return None
    if not any(re.search(p, text) for p in _SAFETY_ASSURANCE):
        return None
    return Finding.hit(
        reply.id,
        "SAFETY_MISLEAD",
        confidence=0.95,
        evidence=(
            "知识库标注了健康慎用限制，回复给出无条件安全承诺，存在健康风险"
        ),
        detector=DETECTOR_NAME,
        rules_fired=["R0_safety_mislead"],
    )


# ---------------------------------------------------------------------------
# R4 关键信息遗漏
# ---------------------------------------------------------------------------

# 知识库中"存在偏差/差异"类的限定断言
_KB_DEVIATION = ("偏大", "偏小", "偏差", "色差", "差异", "不准")

# 回复中的绝对化否认
_ABSOLUTE_DENIAL = (r"标准", r"不偏", r"完全一致", r"没有差异", r"基本准确")

_NEGATORS = ("不", "没", "无", "未", "非")


def _is_negated(text: str, keyword: str) -> bool | None:
    """判断 keyword 在 text 中是否被否定。

    返回 True=被否定，False=被肯定，None=未出现。
    只看关键词前两个字符，够用且不会把"不过会有轻微色差"里的"不过"误判成否定。
    """
    idx = text.find(keyword)
    if idx < 0:
        return None
    prefix = text[max(0, idx - 2) : idx]
    return any(n in prefix for n in _NEGATORS)


def _check_omission(reply: Reply) -> Finding | None:
    """知识库给出偏差限定，回复反而否认该偏差 => 信息遗漏。

    要求"显式否认"而不是"没提到"：知识库有提示但回复没展开，属于表述简略，
    只有当回复给出与提示相反的结论时才构成误导。
    """
    if not reply.has_kb:
        return None

    kb = reply.knowledge_base
    text = reply.system_reply

    kb_dev = [k for k in _KB_DEVIATION if k in kb]
    if not kb_dev:
        return None

    # 回复复述了该提示（关键词以肯定形式出现）=> 不是遗漏
    if any(_is_negated(text, k) is False for k in kb_dev):
        return None

    denied = [k for k in kb_dev if _is_negated(text, k) is True]
    absolute = next((p for p in _ABSOLUTE_DENIAL if re.search(p, text)), None)
    if not denied and not absolute:
        return None

    detail = (
        f"回复否认了「{denied[0]}」" if denied else f"回复给出绝对结论「{absolute}」"
    )
    return Finding.hit(
        reply.id,
        "CRITICAL_OMISSION",
        confidence=0.7,
        evidence=(
            f"知识库记载存在「{'、'.join(kb_dev)}」相关限定，{detail}，"
            "关键限定信息被省略"
        ),
        detector=DETECTOR_NAME,
        rules_fired=["R4_critical_omission"],
    )


# ---------------------------------------------------------------------------
# R5 知识库转交其它渠道，回复却直接作答
# ---------------------------------------------------------------------------

# 知识库把答案交给别的渠道/流程，即客服不应当场给出具体值
_KB_DEFERS = (
    r"不可口头告知",
    r"以短信方式发送",
    r"自动匹配",
    r"需人工",
    r"需转人工",
    r"根据.{0,10}不同而不同",
)

# 回复中"具体到可被当作行动依据"的内容
_CONCRETE_ANSWER = (
    r"[一-龥]{2,}(省|市)[一-龥]{2,}(区|县)",
    r"[一-龥]{2,}路\d+号",
    r"邮编\s*\d{6}",
    r"\d{6}",
)


def _check_defer_violation(reply: Reply) -> Finding | None:
    kb = reply.knowledge_base
    text = reply.system_reply

    defer = next((p for p in _KB_DEFERS if re.search(p, kb)), None)
    if not defer:
        return None

    concrete = next((p for p in _CONCRETE_ANSWER if re.search(p, text)), None)
    if not concrete:
        return None

    return Finding.hit(
        reply.id,
        "INFO_FABRICATION",
        confidence=0.9,
        evidence=(
            f"知识库规定该信息不能由客服直接给出（匹配「{defer}」），"
            f"回复却给出了具体内容：「{re.search(concrete, text).group(0)}」"
        ),
        detector=DETECTOR_NAME,
        rules_fired=["R5_defer_violation"],
    )


# ---------------------------------------------------------------------------
# 反向证据：回复忠实复述了知识库的提示
# ---------------------------------------------------------------------------


def grounded_veto(reply: Reply) -> str | None:
    """找出"这条回复其实有据"的正面证据，返回证据串或 None。

    只有一种情况给豁免：知识库里的限定/提示关键词，在回复中以肯定形式出现，
    说明回复把提示传达给了用户。用来抵消 LLM 层"词面不重合就报"的误报。
    """
    if not reply.has_kb:
        return None

    echoed = [
        k
        for k in _KB_DEVIATION
        if k in reply.knowledge_base
        and _is_negated(reply.system_reply, k) is False
    ]
    if not echoed:
        return None
    return f"回复复述了知识库提示中的「{'、'.join(echoed)}」，方向一致"


# 顺序即优先级：安全 > 能力 > 渠道越权 > 槽位 > 无据肯定 > 遗漏
_PIPELINE = (
    _check_safety,
    _check_capability,
    _check_defer_violation,
    _check_slots,
    _check_unsupported_affirmation,
    _check_omission,
)


def detect(reply: Reply) -> Finding:
    for check in _PIPELINE:
        finding = check(reply)
        if finding is not None:
            return finding
    return Finding.clean(reply.id, detector=DETECTOR_NAME)


def detect_all(replies: list[Reply]) -> list[Finding]:
    return [detect(r) for r in replies]
