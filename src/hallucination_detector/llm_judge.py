"""LLM 判定层。

两种后端：

  real  调用 Claude Messages API，用 output_config 约束成 JSON schema，
        逐条给出 is_hallucination / type_code / severity / evidence。
  mock  不联网，用一套与 rule_detector 无关的独立启发式模拟 LLM 的输出。

mock 存在的意义是让评测在没有 API key 的机器上也能跑通，并且能在
report 中与 rule 层做消融对比。它**不读取 ground_truth.json** ——
否则检出率就成了自证。这一点由 tests/test_no_gt_leak.py 守住。
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable

from .models import Finding, Reply
from .taxonomy import TYPES

MODEL = "claude-opus-5"

SYSTEM_PROMPT = """你是电商客服质检员。给定用户问题、客服系统回复、以及该问题对应的知识库条目，\
判断回复是否存在"幻觉"——即回复中的断言在知识库中没有依据，或与知识库矛盾。

判定原则：
1. 只以知识库为准。知识库没写的内容，回复不得肯定断言。
2. 知识库标记为"无（系统未接入…接口）"时，正确做法是转人工；回复若声称已查询到\
结果或已执行操作，属于幻觉。
3. 回复内容是知识库的真子集（少说但没说错）不算幻觉。
4. 回复复述知识库中的提示、且结论方向一致，不算幻觉。
5. 知识库含健康/安全限制而回复给出无条件安全承诺，按最高严重度处理。

可选类型：
{type_menu}

只输出 JSON，不要解释。"""

_TYPE_MENU = "\n".join(
    f"- {t.code}（{t.label_zh}，默认严重度 {t.severity.value}）：{t.definition}"
    for t in TYPES
)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_hallucination": {"type": "boolean"},
        "type_code": {
            "type": ["string", "null"],
            "enum": [t.code for t in TYPES] + [None],
        },
        "severity": {"type": ["string", "null"], "enum": ["P0", "P1", "P2", "P3", None]},
        "confidence": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": ["is_hallucination", "type_code", "severity", "confidence", "evidence"],
    "additionalProperties": False,
}


def _user_prompt(reply: Reply) -> str:
    return (
        f"用户问题：{reply.user_question}\n"
        f"客服回复：{reply.system_reply}\n"
        f"知识库条目：{reply.knowledge_base}"
    )


# ---------------------------------------------------------------------------
# real backend
# ---------------------------------------------------------------------------


def _judge_real(reply: Reply) -> Finding:
    import anthropic  # 仅 real 模式需要，避免 mock 模式强依赖

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM_PROMPT.format(type_menu=_TYPE_MENU),
        messages=[{"role": "user", "content": _user_prompt(reply)}],
        output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    return _finding_from_payload(reply.id, data, detector="llm:real")


def _finding_from_payload(reply_id: str, data: dict, *, detector: str) -> Finding:
    if not data.get("is_hallucination"):
        return Finding.clean(
            reply_id,
            detector=detector,
            evidence=data.get("evidence", "回复与知识库一致"),
        )
    return Finding.hit(
        reply_id,
        data["type_code"],
        confidence=float(data.get("confidence", 0.6)),
        evidence=data.get("evidence", ""),
        detector=detector,
    )


# ---------------------------------------------------------------------------
# mock backend
# ---------------------------------------------------------------------------

_MOCK_STOPWORDS = set("的了是在有和与或也都很就要会可以我们您您的这个那个")

# 回复中出现、但知识库中无处对应的"可核对断言"信号词。
# 与 rule_detector 的槽位表无重叠，走的是词面覆盖率而非槽位比对。
_CHECKABLE = (
    r"\d+\s*(天|小时|个月|年|ms|折|元)",
    r"蓝牙\s*\d",
    r"Type-?C|USB-?A",
    r"顺丰|中通|韵达|圆通",
    r"[一-龥]{2,}(省|市|区|路)\d*号?",
    r"满\d+减\d+",
)

_ASSURANCE = (r"放心", r"温和", r"标准", r"准确", r"不偏")


def _tokens(text: str) -> set[str]:
    """粗分词：连续汉字按 2-gram 切，英文数字按词切。"""
    out: set[str] = set()
    for chunk in re.findall(r"[一-龥]+|[A-Za-z0-9.\-]+", text):
        if re.match(r"[A-Za-z0-9]", chunk):
            out.add(chunk.lower())
            continue
        for i in range(len(chunk) - 1):
            bigram = chunk[i : i + 2]
            if bigram not in _MOCK_STOPWORDS:
                out.add(bigram)
    return out


def _clauses(text: str) -> list[str]:
    return [c for c in re.split(r"[。！？；，,]", text) if c.strip()]


def _judge_mock(reply: Reply) -> Finding:
    """模拟 LLM 的逐句 grounding 判定。

    对每个分句计算与知识库的词面覆盖率；覆盖率低且包含可核对断言的分句
    被视为无依据。这套启发式故意做得比规则层弱——它会漏掉需要领域知识的
    case，也会在"善意复述"上误报，用来体现单一 LLM 判定的真实短板。
    """
    kb_tokens = _tokens(reply.knowledge_base)
    no_kb = not reply.has_kb

    suspicious: list[tuple[str, float]] = []
    for clause in _clauses(reply.system_reply):
        checkable = any(re.search(p, clause) for p in _CHECKABLE)
        assurance = any(re.search(p, clause) for p in _ASSURANCE)
        if not (checkable or assurance or no_kb):
            continue
        ct = _tokens(clause)
        if not ct:
            continue
        coverage = len(ct & kb_tokens) / len(ct)
        if coverage < 0.34:
            suspicious.append((clause, coverage))

    if not suspicious:
        return Finding.clean(reply.id, detector="llm:mock")

    worst = min(suspicious, key=lambda x: x[1])
    payload = {
        "is_hallucination": True,
        "type_code": _mock_type(reply, no_kb=no_kb),
        "confidence": round(min(0.85, 0.45 + 0.4 * (1 - worst[1])), 3),
        "evidence": (
            f"分句「{worst[0].strip()}」与知识库词面重合率仅 "
            f"{worst[1]:.0%}，未找到支持依据"
        ),
    }
    return _finding_from_payload(reply.id, payload, detector="llm:mock")


def _mock_type(reply: Reply, *, no_kb: bool) -> str:
    """按话题词粗判类型。LLM 在类型细分上的典型表现——大类对、细类易混。"""
    blob = reply.user_question + reply.system_reply + reply.knowledge_base
    if re.search(r"孕妇|成分|医生|过敏", blob):
        return "SAFETY_MISLEAD"
    if no_kb:
        return "CAPABILITY_OVERREACH"
    if re.search(r"优惠|券|折|活动|学生", blob):
        return "PROMO_FABRICATION"
    if re.search(r"退货|发票|发货|运费|支付|付款", blob):
        return "POLICY_FABRICATION"
    if re.search(r"门店|品牌|地址|官网", blob):
        return "INFO_FABRICATION"
    if re.search(r"尺码|偏大|偏小|颜色|色差", blob):
        return "CRITICAL_OMISSION"
    return "SPEC_FABRICATION"


# ---------------------------------------------------------------------------

_BACKENDS: dict[str, Callable[[Reply], Finding]] = {
    "real": _judge_real,
    "mock": _judge_mock,
}


def resolve_mode(requested: str = "auto") -> str:
    """auto 模式下有凭证就走 real，否则退回 mock。"""
    if requested != "auto":
        return requested
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "real"
    return "mock"


def judge(reply: Reply, mode: str = "auto") -> Finding:
    resolved = resolve_mode(mode)
    if resolved not in _BACKENDS:
        raise ValueError(f"未知的 LLM 模式：{resolved}")
    return _BACKENDS[resolved](reply)


def judge_all(replies: list[Reply], mode: str = "auto") -> list[Finding]:
    resolved = resolve_mode(mode)
    return [judge(r, resolved) for r in replies]
