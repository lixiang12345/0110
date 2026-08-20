"""命令行入口。

    python -m hallucination_detector detect     检测并打印结果
    python -m hallucination_detector evaluate   检测 + 对照人工标注算检出率
    python -m hallucination_detector taxonomy   打印分类体系
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import detector, report, robustness
from .evaluate import evaluate
from .models import load_ground_truth, load_replies
from .taxonomy import TYPES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLIES = ROOT / "data" / "replies.json"
DEFAULT_TRUTH = ROOT / "data" / "ground_truth.json"
DEFAULT_PERTURB = ROOT / "data" / "perturbations.json"
DEFAULT_OUT = ROOT / "reports"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hallucination_detector",
        description="客服回复幻觉检测工具",
    )
    p.add_argument(
        "command",
        choices=("detect", "evaluate", "taxonomy", "robustness"),
        help=(
            "detect=仅检测；evaluate=检测并对照人工标注；"
            "taxonomy=打印分类体系；robustness=同义改写鲁棒性探针"
        ),
    )
    p.add_argument("--replies", default=str(DEFAULT_REPLIES), help="回复数据 JSON")
    p.add_argument("--truth", default=str(DEFAULT_TRUTH), help="人工标注 JSON")
    p.add_argument(
        "--perturbations", default=str(DEFAULT_PERTURB), help="同义改写清单 JSON"
    )
    p.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "mock", "real"),
        help="LLM 后端。auto=有凭证走 real，否则 mock",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="融合层采纳 LLM 判定的最低置信度",
    )
    p.add_argument("--out", default=str(DEFAULT_OUT), help="产物输出目录")
    p.add_argument("--no-color", action="store_true", help="关闭终端颜色")
    p.add_argument("--no-write", action="store_true", help="不写文件，仅打印")
    return p


def _print_taxonomy() -> None:
    print(f"\n{report.BOLD}幻觉分类体系{report.RESET}")
    print("─" * 92)
    for t in TYPES:
        print(f"{report.BOLD}{t.label_zh}{report.RESET}  ({t.code})")
        print(f"  根因族   {t.family.value}")
        print(f"  严重度   {t.severity.value}")
        print(f"  判定标准 {t.definition}")
        print(f"  人工标注对应 {'、'.join(t.gt_aliases) or '—'}")
        print()


def _render_robustness(rows, summary: dict, *, color: bool) -> str:
    lines = [
        f"\n{report.BOLD}同义改写鲁棒性探针{report.RESET}" if color else "\n同义改写鲁棒性探针",
        "改写只动措辞，不动幻觉事实——仍应全部检出。",
        "─" * 92,
        report._pad("ID", 6)
        + report._pad("原始", 8)
        + report._pad("改写后", 10)
        + report._pad("裁决层变化", 24)
        + "改写手法",
        "─" * 92,
    ]
    for r in rows:
        mark = "保持" if r.survived else "退化"
        tint = report.GREEN if r.survived else report.RED
        # 先按纯文本补齐宽度再上色：_pad 只会数字符宽度，
        # 把带转义序列的字符串交给它会算出错误的列宽。
        perturbed = report._c(
            report._pad("检出" if r.perturbed_detected else "漏检", 10), tint, color
        )
        lines.append(
            report._pad(r.id, 6)
            + report._pad("检出" if r.baseline_detected else "漏检", 8)
            + perturbed
            + report._pad(f"{r.baseline_layer} → {r.perturbed_layer}", 24)
            + f"{mark}｜{r.note}"
        )
    lines.append("─" * 92)
    lines.append(
        f"\n改写 {summary['perturbed_n']} 条，仍检出 {summary['still_detected']} 条，"
        f"退化 {summary['regressed']} 条，留存率 {summary['retention_rate']:.1%}"
    )
    if summary["regressed_ids"]:
        lines.append(f"退化 ID：{'、'.join(summary['regressed_ids'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    color = not args.no_color and sys.stdout.isatty()

    if args.command == "taxonomy":
        _print_taxonomy()
        return 0

    replies = load_replies(args.replies)

    if args.command == "robustness":
        rows = robustness.probe(
            replies,
            robustness.load_perturbations(args.perturbations),
            mode=args.mode,
            threshold=args.threshold,
        )
        summary = robustness.summarize(rows)
        print(_render_robustness(rows, summary, color=color))
        if not args.no_write:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "robustness.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"已写出：{out_dir/'robustness.json'}")
        return 0

    run = detector.run(replies, mode=args.mode, threshold=args.threshold)

    if args.command == "detect":
        print(json.dumps(run.to_dict(), ensure_ascii=False, indent=2))
        return 0

    truth = load_ground_truth(args.truth)
    fused_metrics = evaluate(run.fused, truth, label="fusion（规则+LLM）")
    ablation = [
        evaluate(run.rule, truth, label="rule 仅规则"),
        evaluate(run.llm, truth, label=f"llm 仅 {run.mode}"),
        fused_metrics,
    ]

    print(report.render_terminal(run, fused_metrics, truth, color=color))
    print(report.render_ablation(ablation, color=color))

    if args.no_write:
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "detections.json").write_text(
        json.dumps(run.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {m.label: m.to_dict() for m in ablation}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        report.render_markdown(run, fused_metrics, truth, ablation), encoding="utf-8"
    )
    print(f"已写出：{out_dir/'detections.json'}")
    print(f"已写出：{out_dir/'metrics.json'}")
    print(f"已写出：{out_dir/'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
