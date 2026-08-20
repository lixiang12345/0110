"""检测编排：把规则层、LLM 层、融合层串起来，产出三套结果供消融对比。"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import fusion, llm_judge, rule_detector
from .models import Finding, Reply


@dataclass
class DetectionRun:
    """一次检测的全部产物。

    同时保留 rule / llm / fused 三套结果，评测时可以分别算指标，
    看清每一层各自贡献了多少召回、引入了多少误报。
    """

    mode: str
    rule: dict[str, Finding] = field(default_factory=dict)
    llm: dict[str, Finding] = field(default_factory=dict)
    fused: dict[str, Finding] = field(default_factory=dict)
    decisions: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def ids(self) -> list[str]:
        return list(self.fused.keys())

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "results": [
                {
                    **self.fused[rid].to_dict(),
                    "decided_by": self.decisions[rid],
                    "note": self.notes[rid],
                    "layers": {
                        "rule": self.rule[rid].to_dict(),
                        "llm": self.llm[rid].to_dict(),
                    },
                }
                for rid in self.ids
            ],
        }


def run(
    replies: list[Reply],
    *,
    mode: str = "auto",
    threshold: float = fusion.DEFAULT_THRESHOLD,
) -> DetectionRun:
    resolved = llm_judge.resolve_mode(mode)
    out = DetectionRun(mode=resolved)

    for reply in replies:
        r = rule_detector.detect(reply)
        l = llm_judge.judge(reply, resolved)
        veto = rule_detector.grounded_veto(reply)
        outcome = fusion.fuse(r, l, threshold=threshold, veto=veto)

        out.rule[reply.id] = r
        out.llm[reply.id] = l
        out.fused[reply.id] = outcome.finding
        out.decisions[reply.id] = outcome.decided_by
        out.notes[reply.id] = outcome.note

    return out
