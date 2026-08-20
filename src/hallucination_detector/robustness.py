"""鲁棒性探针。

规则层的词表是对着这 20 条数据写出来的，在这份数据上的指标必然偏乐观。
与其只在 README 里写一句"存在过拟合风险"，不如把它测出来：

对若干条回复做同义改写——保持幻觉事实不变，只改表层措辞——再跑一遍检测。
掉下来的那些就是规则层真正脆弱的地方，也是 LLM 层存在的理由。

改写清单在 data/perturbations.json，人工可核对。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from . import detector
from .models import Reply


@dataclass(frozen=True)
class Perturbation:
    id: str
    note: str
    system_reply: str


@dataclass
class ProbeRow:
    id: str
    note: str
    baseline_detected: bool
    perturbed_detected: bool
    baseline_layer: str
    perturbed_layer: str

    @property
    def survived(self) -> bool:
        """改写后是否仍被检出。"""
        return self.perturbed_detected

    @property
    def regressed(self) -> bool:
        return self.baseline_detected and not self.perturbed_detected


def load_perturbations(path: str | Path) -> list[Perturbation]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Perturbation(r["id"], r["note"], r["system_reply"]) for r in raw]


def apply_perturbations(
    replies: list[Reply], perturbations: list[Perturbation]
) -> list[Reply]:
    """只替换 system_reply，问题与知识库保持原样。"""
    by_id = {p.id: p for p in perturbations}
    out: list[Reply] = []
    for r in replies:
        p = by_id.get(r.id)
        out.append(replace(r, system_reply=p.system_reply) if p else r)
    return out


def probe(
    replies: list[Reply],
    perturbations: list[Perturbation],
    *,
    mode: str = "mock",
    threshold: float = 0.5,
) -> list[ProbeRow]:
    targets = {p.id for p in perturbations}
    base = detector.run(replies, mode=mode, threshold=threshold)
    pert = detector.run(
        apply_perturbations(replies, perturbations), mode=mode, threshold=threshold
    )

    rows: list[ProbeRow] = []
    for p in perturbations:
        if p.id not in targets:
            continue
        rows.append(
            ProbeRow(
                id=p.id,
                note=p.note,
                baseline_detected=base.fused[p.id].is_hallucination,
                perturbed_detected=pert.fused[p.id].is_hallucination,
                baseline_layer=base.decisions[p.id],
                perturbed_layer=pert.decisions[p.id],
            )
        )
    return rows


def summarize(rows: list[ProbeRow]) -> dict:
    total = len(rows)
    survived = sum(1 for r in rows if r.survived)
    return {
        "perturbed_n": total,
        "still_detected": survived,
        "regressed": total - survived,
        "retention_rate": round(survived / total, 4) if total else 0.0,
        "regressed_ids": [r.id for r in rows if r.regressed],
        "rows": [
            {
                "id": r.id,
                "note": r.note,
                "baseline": "检出" if r.baseline_detected else "漏检",
                "perturbed": "检出" if r.perturbed_detected else "漏检",
                "baseline_layer": r.baseline_layer,
                "perturbed_layer": r.perturbed_layer,
            }
            for r in rows
        ],
    }
