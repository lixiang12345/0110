"""报告渲染测试。

重点是"上色不能破坏列宽"：_pad 只数字符宽度，如果把已经带 ANSI 转义序列的
字符串交给它，算出来的宽度会包含转义字符，列就会错位——而且只在开了颜色时错，
不开颜色的测试环境发现不了。这里用"去掉转义后两种模式逐行等宽"来锁住这一点。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hallucination_detector import detector, report, robustness
from hallucination_detector.cli import _render_robustness
from hallucination_detector.evaluate import evaluate
from hallucination_detector.models import load_ground_truth, load_replies

DATA = Path(__file__).resolve().parents[1] / "data"

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


@pytest.fixture(scope="module")
def run_bundle():
    replies = load_replies(DATA / "replies.json")
    truth = load_ground_truth(DATA / "ground_truth.json")
    run = detector.run(replies, mode="mock")
    return run, truth, evaluate(run.fused, truth)


def test_width_counts_cjk_as_two_columns():
    assert report._width("abc") == 3
    assert report._width("中文") == 4
    assert report._width("a中") == 3


def test_pad_reaches_target_width():
    assert report._width(report._pad("中文", 10)) == 10
    assert report._width(report._pad("h01", 6)) == 6


def test_terminal_report_alignment_is_color_independent(run_bundle):
    run, truth, metrics = run_bundle
    plain = report.render_terminal(run, metrics, truth, color=False)
    colored = report.render_terminal(run, metrics, truth, color=True)
    assert strip_ansi(colored) == plain


def test_robustness_view_alignment_is_color_independent():
    replies = load_replies(DATA / "replies.json")
    rows = robustness.probe(
        replies, robustness.load_perturbations(DATA / "perturbations.json"), mode="mock"
    )
    summary = robustness.summarize(rows)
    plain = _render_robustness(rows, summary, color=False)
    colored = _render_robustness(rows, summary, color=True)
    assert strip_ansi(colored) == plain


def test_markdown_report_contains_key_sections(run_bundle):
    run, truth, metrics = run_bundle
    ablation = [evaluate(run.rule, truth, label="rule"), metrics]
    md = report.render_markdown(run, metrics, truth, ablation)
    for heading in ("## 检出率", "## 分层消融", "## 逐条结果", "## 漏检 (FN)", "## 误报 (FP)"):
        assert heading in md
    assert "| h01 |" in md


def test_markdown_escapes_pipes_in_evidence(run_bundle):
    """证据串里出现 | 会破坏 Markdown 表格。"""
    run, truth, metrics = run_bundle
    md = report.render_markdown(run, metrics, truth, [metrics])
    for line in md.splitlines():
        if line.startswith("| h"):
            assert line.count("|") == 9, f"表格列数异常：{line}"
