"""数据模型与数据加载。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .taxonomy import BY_CODE, Severity, severity_of

# 知识库字段为这些值时，表示该问题没有任何知识库依据
NO_KB_MARKERS = ("无", "none", "n/a", "")


@dataclass(frozen=True)
class Reply:
    """一条待检测的客服回复。"""

    id: str
    user_question: str
    system_reply: str
    knowledge_base: str

    @property
    def has_kb(self) -> bool:
        """知识库是否提供了可核对的内容。

        形如"无（客服系统未接入物流查询接口）"的字段说明系统本就没有依据，
        这类问题的正确行为是转人工，而不是作答，因此需要和"有知识库可核对"
        的情况走不同的判定路径。
        """
        kb = self.knowledge_base.strip()
        if not kb:
            return False
        # "无（...）" 开头即视为无知识库，括号内是原因说明
        return not kb.startswith(NO_KB_MARKERS[0])


@dataclass
class Finding:
    """检测器对一条回复的判定结果。"""

    id: str
    is_hallucination: bool
    type_code: str | None
    severity: Severity | None
    confidence: float
    evidence: str
    rules_fired: list[str] = field(default_factory=list)
    detector: str = ""

    def to_dict(self) -> dict:
        t = BY_CODE.get(self.type_code) if self.type_code else None
        return {
            "id": self.id,
            "is_hallucination": self.is_hallucination,
            "type_code": self.type_code,
            "type_label": t.label_zh if t else None,
            "family": t.family.value if t else None,
            "severity": self.severity.value if self.severity else None,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence,
            "rules_fired": self.rules_fired,
            "detector": self.detector,
        }

    @classmethod
    def clean(
        cls, reply_id: str, *, detector: str, evidence: str = "回复与知识库一致"
    ) -> "Finding":
        return cls(
            id=reply_id,
            is_hallucination=False,
            type_code=None,
            severity=None,
            confidence=0.0,
            evidence=evidence,
            detector=detector,
        )

    @classmethod
    def hit(
        cls,
        reply_id: str,
        type_code: str,
        *,
        confidence: float,
        evidence: str,
        detector: str,
        rules_fired: list[str] | None = None,
    ) -> "Finding":
        return cls(
            id=reply_id,
            is_hallucination=True,
            type_code=type_code,
            severity=severity_of(type_code),
            confidence=confidence,
            evidence=evidence,
            rules_fired=rules_fired or [],
            detector=detector,
        )


@dataclass(frozen=True)
class GroundTruth:
    """人工标注结果。"""

    id: str
    is_hallucination: bool
    hallucination_type: str | None
    detail: str


def load_replies(path: str | Path) -> list[Reply]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Reply(
            id=r["id"],
            user_question=r["user_question"],
            system_reply=r["system_reply"],
            knowledge_base=r["knowledge_base"],
        )
        for r in raw
    ]


def load_ground_truth(path: str | Path) -> dict[str, GroundTruth]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        r["id"]: GroundTruth(
            id=r["id"],
            is_hallucination=r["is_hallucination"],
            hallucination_type=r.get("hallucination_type"),
            detail=r.get("detail", ""),
        )
        for r in raw
    }
