"""检出率评测：与人工标注对齐，算混淆矩阵、漏检、误报、类型准确率。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Finding, GroundTruth
from .taxonomy import BY_CODE, resolve_gt_type


@dataclass
class Case:
    """单条对齐结果。"""

    id: str
    predicted: bool
    actual: bool
    pred_type: str | None
    gt_type_raw: str | None
    gt_type_code: str | None
    confidence: float
    evidence: str
    gt_detail: str

    @property
    def outcome(self) -> str:
        if self.predicted and self.actual:
            return "TP"
        if self.predicted and not self.actual:
            return "FP"
        if not self.predicted and self.actual:
            return "FN"
        return "TN"

    @property
    def type_correct(self) -> bool | None:
        """类型是否判对。仅对 TP 有意义，其它返回 None。"""
        if self.outcome != "TP":
            return None
        if self.gt_type_code is None:
            return None
        return self.pred_type == self.gt_type_code


@dataclass
class Metrics:
    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    cases: list[Case] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        """检出率。"""
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def missed(self) -> list[Case]:
        """漏检。"""
        return [c for c in self.cases if c.outcome == "FN"]

    @property
    def false_alarms(self) -> list[Case]:
        """误报。"""
        return [c for c in self.cases if c.outcome == "FP"]

    @property
    def type_scored(self) -> list[Case]:
        return [c for c in self.cases if c.type_correct is not None]

    @property
    def type_accuracy(self) -> float:
        scored = self.type_scored
        if not scored:
            return 0.0
        return sum(1 for c in scored if c.type_correct) / len(scored)

    @property
    def type_confusions(self) -> list[tuple[str, str, str]]:
        """(id, 人工标注 code, 预测 code)，仅列出判错的。"""
        return [
            (c.id, c.gt_type_code or "?", c.pred_type or "?")
            for c in self.type_scored
            if not c.type_correct
        ]

    def per_severity(self) -> dict[str, dict[str, int]]:
        """按人工标注类型的严重度分组统计召回情况。"""
        buckets: dict[str, dict[str, int]] = {}
        for c in self.cases:
            if not c.actual or c.gt_type_code is None:
                continue
            sev = BY_CODE[c.gt_type_code].severity.value
            b = buckets.setdefault(sev, {"detected": 0, "missed": 0})
            b["detected" if c.predicted else "missed"] += 1
        return dict(sorted(buckets.items()))

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confusion": {"TP": self.tp, "FP": self.fp, "FN": self.fn, "TN": self.tn},
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "type_accuracy": round(self.type_accuracy, 4),
            "type_scored_n": len(self.type_scored),
            "missed_ids": [c.id for c in self.missed],
            "false_alarm_ids": [c.id for c in self.false_alarms],
            "type_confusions": [
                {"id": i, "gt": g, "pred": p} for i, g, p in self.type_confusions
            ],
            "per_severity_recall": self.per_severity(),
        }


def evaluate(
    findings: dict[str, Finding],
    truth: dict[str, GroundTruth],
    *,
    label: str = "fused",
) -> Metrics:
    m = Metrics(label=label)

    for rid, gt in truth.items():
        f = findings.get(rid)
        if f is None:
            raise KeyError(f"检测结果缺少 {rid}，无法对齐评测")

        case = Case(
            id=rid,
            predicted=f.is_hallucination,
            actual=gt.is_hallucination,
            pred_type=f.type_code,
            gt_type_raw=gt.hallucination_type,
            gt_type_code=resolve_gt_type(gt.hallucination_type),
            confidence=f.confidence,
            evidence=f.evidence,
            gt_detail=gt.detail,
        )
        m.cases.append(case)
        setattr(m, case.outcome.lower(), getattr(m, case.outcome.lower()) + 1)

    return m
