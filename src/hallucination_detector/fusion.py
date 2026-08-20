"""融合层。

规则层精确率高但覆盖窄，LLM 层覆盖宽但会在"善意复述"上误报。
仲裁策略：

  1. 规则命中 -> 直接采用（规则只在能拿出槽位证据时才命中，可信度最高）
  2. 规则未命中、LLM 命中 -> 采用 LLM，但置信度需过阈值
  3. 两层都命中且类型不同 -> 采用规则的类型，保留 LLM 证据供人工复核
  4. 两层都未命中 -> 判定为无幻觉

阈值默认 0.5：mock 后端在"回复忠实复述知识库提示"这类 case 上会给出
0.45~0.55 的低置信度误报，阈值把一部分挡在外面，但挡不干净——
这正是 docs/ERROR_ANALYSIS.md 里讨论的边界。
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Finding

DEFAULT_THRESHOLD = 0.5

# LLM 置信度高于此值时，反向证据不再否决它——留一个口子，
# 避免"复述了一句提示"就把真实幻觉洗白。
VETO_OVERRIDE = 0.9


@dataclass(frozen=True)
class FusionOutcome:
    finding: Finding
    decided_by: str
    note: str = ""


def fuse(
    rule: Finding,
    llm: Finding,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    veto: str | None = None,
) -> FusionOutcome:
    if rule.is_hallucination and llm.is_hallucination:
        if rule.type_code == llm.type_code:
            merged = Finding.hit(
                rule.id,
                rule.type_code,
                confidence=min(0.99, max(rule.confidence, llm.confidence) + 0.05),
                evidence=rule.evidence,
                detector="fusion",
                rules_fired=rule.rules_fired,
            )
            return FusionOutcome(merged, "rule+llm", "两层一致，置信度上调")

        merged = Finding.hit(
            rule.id,
            rule.type_code,
            confidence=rule.confidence,
            evidence=f"{rule.evidence}｜LLM 另判为 {llm.type_code}：{llm.evidence}",
            detector="fusion",
            rules_fired=rule.rules_fired,
        )
        return FusionOutcome(merged, "rule", "类型分歧，采用规则层类型")

    if rule.is_hallucination:
        return FusionOutcome(
            Finding.hit(
                rule.id,
                rule.type_code,
                confidence=rule.confidence,
                evidence=rule.evidence,
                detector="fusion",
                rules_fired=rule.rules_fired,
            ),
            "rule",
            "仅规则层命中",
        )

    if llm.is_hallucination:
        if veto is not None and llm.confidence < VETO_OVERRIDE:
            return FusionOutcome(
                Finding.clean(
                    rule.id,
                    detector="fusion",
                    evidence=f"{veto}；LLM 判定（{llm.confidence:.2f}）被反向证据否决",
                ),
                "rule-veto",
                "规则层给出有据证据，否决 LLM 命中",
            )
        if llm.confidence < threshold:
            return FusionOutcome(
                Finding.clean(
                    rule.id,
                    detector="fusion",
                    evidence=f"LLM 低置信度命中（{llm.confidence:.2f}）已被阈值过滤",
                ),
                "threshold",
                "LLM 置信度不足，按无幻觉处理",
            )
        return FusionOutcome(
            Finding.hit(
                llm.id,
                llm.type_code,
                confidence=llm.confidence,
                evidence=llm.evidence,
                detector="fusion",
            ),
            "llm",
            "仅 LLM 层命中",
        )

    return FusionOutcome(
        Finding.clean(rule.id, detector="fusion"), "both-clean", "两层均未命中"
    )
