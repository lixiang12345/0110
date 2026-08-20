"""终端与 Markdown 报告渲染。"""

from __future__ import annotations

import io
from typing import Iterable

from .detector import DetectionRun
from .evaluate import Metrics
from .models import GroundTruth
from .taxonomy import BY_CODE

BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
RESET = "\033[0m"

_OUTCOME_COLOR = {"TP": GREEN, "TN": GREEN, "FP": YELLOW, "FN": RED}
_OUTCOME_ZH = {"TP": "命中", "TN": "正确放行", "FP": "误报", "FN": "漏检"}


def _c(text: str, color: str, enable: bool) -> str:
    return f"{color}{text}{RESET}" if enable else text


def _width(s: str) -> int:
    """按终端列宽计算：汉字占两列。"""
    return sum(2 if "一" <= ch <= "鿿" or ch in "（）：、，。" else 1 for ch in s)


def _pad(s: str, n: int) -> str:
    return s + " " * max(0, n - _width(s))


def render_terminal(
    run: DetectionRun,
    metrics: Metrics,
    truth: dict[str, GroundTruth],
    *,
    color: bool = True,
) -> str:
    out = io.StringIO()
    w = out.write

    w(_c(f"\n幻觉检测结果  (LLM 后端: {run.mode})\n", BOLD, color))
    w("─" * 96 + "\n")
    w(
        _pad("ID", 6)
        + _pad("判定", 8)
        + _pad("类型", 12)
        + _pad("严重度", 8)
        + _pad("置信", 7)
        + _pad("裁决", 11)
        + "对照人工标注\n"
    )
    w("─" * 96 + "\n")

    for rid in run.ids:
        f = run.fused[rid]
        case = next(c for c in metrics.cases if c.id == rid)
        t = BY_CODE.get(f.type_code) if f.type_code else None

        verdict = "幻觉" if f.is_hallucination else "正常"
        outcome = _c(
            _OUTCOME_ZH[case.outcome], _OUTCOME_COLOR[case.outcome], color
        )

        w(
            _pad(rid, 6)
            + _pad(verdict, 8)
            + _pad(t.label_zh if t else "—", 12)
            + _pad(f.severity.value if f.severity else "—", 8)
            + _pad(f"{f.confidence:.2f}" if f.is_hallucination else "—", 7)
            + _pad(run.decisions[rid], 11)
            + outcome
            + "\n"
        )

    w("─" * 96 + "\n")

    w(_c("\n检出率指标（融合层）\n", BOLD, color))
    w(
        f"  召回率/检出率  {_c(f'{metrics.recall:.1%}', CYAN, color)}"
        f"   ({metrics.tp}/{metrics.tp + metrics.fn} 条真实幻觉被检出)\n"
    )
    w(
        f"  精确率         {_c(f'{metrics.precision:.1%}', CYAN, color)}"
        f"   ({metrics.tp}/{metrics.tp + metrics.fp} 条告警属实)\n"
    )
    w(f"  F1             {metrics.f1:.3f}\n")
    w(f"  整体准确率     {metrics.accuracy:.1%}   ({metrics.tp + metrics.tn}/{metrics.total})\n")
    w(
        f"  类型判对率     {metrics.type_accuracy:.1%}"
        f"   ({sum(1 for c in metrics.type_scored if c.type_correct)}/{len(metrics.type_scored)} 条命中项类型正确)\n"
    )
    w(f"  混淆矩阵       TP={metrics.tp}  FP={metrics.fp}  FN={metrics.fn}  TN={metrics.tn}\n")

    if metrics.missed:
        w(_c("\n漏检 (FN)\n", RED if color else "", color))
        for c in metrics.missed:
            w(f"  {c.id}  人工标注: {c.gt_type_raw}\n")
            w(f"        {_c(c.gt_detail, DIM, color)}\n")
    else:
        w(_c("\n漏检 (FN)  无\n", GREEN, color))

    if metrics.false_alarms:
        w(_c("\n误报 (FP)\n", YELLOW if color else "", color))
        for c in metrics.false_alarms:
            w(f"  {c.id}  检测器认为: {BY_CODE[c.pred_type].label_zh if c.pred_type else '?'}"
              f"  (置信 {c.confidence:.2f})\n")
            w(f"        检测器依据: {c.evidence}\n")
            w(f"        人工判定 : {_c(c.gt_detail, DIM, color)}\n")
    else:
        w(_c("\n误报 (FP)  无\n", GREEN, color))

    if metrics.type_confusions:
        w(_c("\n类型判错（已检出但归类不同）\n", YELLOW if color else "", color))
        for rid, gt_code, pred_code in metrics.type_confusions:
            gt_label = BY_CODE[gt_code].label_zh if gt_code in BY_CODE else gt_code
            pred_label = BY_CODE[pred_code].label_zh if pred_code in BY_CODE else pred_code
            raw = truth[rid].hallucination_type
            w(f"  {rid}  人工「{raw}」→ 本体系 {gt_label}；检测器判为 {pred_label}\n")

    w(_c("\n按严重度的检出情况\n", BOLD, color))
    for sev, b in metrics.per_severity().items():
        total = b["detected"] + b["missed"]
        w(f"  {sev}  {b['detected']}/{total} 检出\n")

    return out.getvalue()


def render_ablation(rows: Iterable[Metrics], *, color: bool = True) -> str:
    out = io.StringIO()
    out.write(_c("\n分层消融对比\n", BOLD, color))
    out.write("─" * 74 + "\n")
    out.write(
        _pad("层", 16)
        + _pad("检出率", 10)
        + _pad("精确率", 10)
        + _pad("F1", 8)
        + _pad("漏检", 8)
        + "误报\n"
    )
    out.write("─" * 74 + "\n")
    for m in rows:
        out.write(
            _pad(m.label, 16)
            + _pad(f"{m.recall:.1%}", 10)
            + _pad(f"{m.precision:.1%}", 10)
            + _pad(f"{m.f1:.3f}", 8)
            + _pad(str(m.fn), 8)
            + str(m.fp)
            + "\n"
        )
    out.write("─" * 74 + "\n")
    return out.getvalue()


def render_markdown(
    run: DetectionRun,
    metrics: Metrics,
    truth: dict[str, GroundTruth],
    ablation: list[Metrics],
) -> str:
    out = io.StringIO()
    w = out.write

    w("# 检测运行报告\n\n")
    w(f"- LLM 后端：`{run.mode}`\n")
    w(f"- 样本量：{metrics.total} 条\n")
    w(f"- 真实幻觉：{metrics.tp + metrics.fn} 条；正常回复：{metrics.tn + metrics.fp} 条\n\n")

    w("## 检出率\n\n")
    w("| 指标 | 数值 | 说明 |\n|---|---|---|\n")
    w(f"| 召回率（检出率） | {metrics.recall:.1%} | {metrics.tp}/{metrics.tp + metrics.fn} 条真实幻觉被检出 |\n")
    w(f"| 精确率 | {metrics.precision:.1%} | {metrics.tp}/{metrics.tp + metrics.fp} 条告警属实 |\n")
    w(f"| F1 | {metrics.f1:.3f} | |\n")
    w(f"| 整体准确率 | {metrics.accuracy:.1%} | {metrics.tp + metrics.tn}/{metrics.total} |\n")
    w(f"| 类型判对率 | {metrics.type_accuracy:.1%} | 命中项中类型归类正确的比例 |\n\n")
    w(f"混淆矩阵：TP={metrics.tp}，FP={metrics.fp}，FN={metrics.fn}，TN={metrics.tn}\n\n")

    w("## 分层消融\n\n")
    w("| 层 | 检出率 | 精确率 | F1 | 漏检 | 误报 |\n|---|---|---|---|---|---|\n")
    for m in ablation:
        w(f"| {m.label} | {m.recall:.1%} | {m.precision:.1%} | {m.f1:.3f} | {m.fn} | {m.fp} |\n")
    w("\n")

    w("## 逐条结果\n\n")
    w("| ID | 判定 | 类型 | 严重度 | 置信 | 裁决层 | 对照人工 | 依据 |\n")
    w("|---|---|---|---|---|---|---|---|\n")
    for rid in run.ids:
        f = run.fused[rid]
        case = next(c for c in metrics.cases if c.id == rid)
        t = BY_CODE.get(f.type_code) if f.type_code else None
        w(
            f"| {rid} | {'幻觉' if f.is_hallucination else '正常'} "
            f"| {t.label_zh if t else '—'} "
            f"| {f.severity.value if f.severity else '—'} "
            f"| {f.confidence:.2f} "
            f"| {run.decisions[rid]} "
            f"| {_OUTCOME_ZH[case.outcome]} "
            f"| {f.evidence.replace('|', '/')} |\n"
        )
    w("\n")

    w("## 漏检 (FN)\n\n")
    if metrics.missed:
        for c in metrics.missed:
            w(f"- **{c.id}** 人工标注「{c.gt_type_raw}」：{c.gt_detail}\n")
    else:
        w("无。\n")
    w("\n")

    w("## 误报 (FP)\n\n")
    if metrics.false_alarms:
        for c in metrics.false_alarms:
            label = BY_CODE[c.pred_type].label_zh if c.pred_type else "?"
            w(f"- **{c.id}** 检测器判为「{label}」（置信 {c.confidence:.2f}）\n")
            w(f"  - 检测器依据：{c.evidence}\n")
            w(f"  - 人工判定：{c.gt_detail}\n")
    else:
        w("无。\n")
    w("\n")

    w("## 类型判错\n\n")
    if metrics.type_confusions:
        for rid, gt_code, pred_code in metrics.type_confusions:
            gt_label = BY_CODE[gt_code].label_zh if gt_code in BY_CODE else gt_code
            pred_label = BY_CODE[pred_code].label_zh if pred_code in BY_CODE else pred_code
            w(f"- **{rid}** 人工「{truth[rid].hallucination_type}」→ 本体系 {gt_label}；检测器判为 {pred_label}\n")
    else:
        w("无。\n")
    w("\n")

    w("## 按严重度检出\n\n")
    w("| 严重度 | 检出 | 漏检 |\n|---|---|---|\n")
    for sev, b in metrics.per_severity().items():
        w(f"| {sev} | {b['detected']} | {b['missed']} |\n")

    return out.getvalue()
