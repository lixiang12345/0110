"""评测指标与端到端回归测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from hallucination_detector import detector, robustness
from hallucination_detector.evaluate import evaluate
from hallucination_detector.models import (
    Finding,
    GroundTruth,
    load_ground_truth,
    load_replies,
)

DATA = Path(__file__).resolve().parents[1] / "data"


# --- 指标计算 ---------------------------------------------------------------


def _finding(rid: str, hit: bool, type_code: str | None = None) -> Finding:
    if not hit:
        return Finding.clean(rid, detector="test")
    return Finding.hit(rid, type_code or "SPEC_FABRICATION", confidence=0.9,
                       evidence="", detector="test")


def _gt(rid: str, hit: bool, type_zh: str | None = None) -> GroundTruth:
    return GroundTruth(id=rid, is_hallucination=hit, hallucination_type=type_zh, detail="")


def test_confusion_matrix_math():
    findings = {
        "a": _finding("a", True),
        "b": _finding("b", True),
        "c": _finding("c", False),
        "d": _finding("d", False),
    }
    truth = {
        "a": _gt("a", True, "参数编造"),   # TP
        "b": _gt("b", False),              # FP
        "c": _gt("c", True, "参数编造"),   # FN
        "d": _gt("d", False),              # TN
    }
    m = evaluate(findings, truth)
    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 1)
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.accuracy == 0.5
    assert [c.id for c in m.missed] == ["c"]
    assert [c.id for c in m.false_alarms] == ["b"]


def test_type_accuracy_only_scores_true_positives():
    findings = {
        "a": _finding("a", True, "SPEC_FABRICATION"),
        "b": _finding("b", True, "SPEC_FABRICATION"),
    }
    truth = {
        "a": _gt("a", True, "参数编造"),      # TP, 类型对
        "b": _gt("b", True, "能力越界"),      # TP, 类型错
    }
    m = evaluate(findings, truth)
    assert len(m.type_scored) == 2
    assert m.type_accuracy == 0.5
    assert m.type_confusions == [("b", "CAPABILITY_OVERREACH", "SPEC_FABRICATION")]


def test_missing_prediction_raises():
    with pytest.raises(KeyError):
        evaluate({}, {"a": _gt("a", True, "参数编造")})


# --- 端到端 -----------------------------------------------------------------


@pytest.fixture(scope="module")
def run_and_metrics():
    replies = load_replies(DATA / "replies.json")
    truth = load_ground_truth(DATA / "ground_truth.json")
    run = detector.run(replies, mode="mock")
    return run, truth, evaluate(run.fused, truth)


def test_all_replies_are_scored(run_and_metrics):
    run, truth, m = run_and_metrics
    assert len(run.ids) == 20
    assert m.total == 20
    assert set(run.ids) == set(truth)


def test_fused_layer_has_no_misses_or_false_alarms(run_and_metrics):
    """当前数据集上的回归基线：融合层全对。

    这是同分布(in-sample)结果——规则词表是对着这 20 条写的。
    真正的泛化能力由 test_robustness_retention 反映。
    """
    _, _, m = run_and_metrics
    assert m.missed == []
    assert m.false_alarms == []
    assert m.recall == 1.0
    assert m.precision == 1.0
    assert m.type_accuracy == 1.0


def test_layers_are_complementary(run_and_metrics):
    """两层的召回不应完全重合，否则融合就没有意义。"""
    run, truth, _ = run_and_metrics
    rule_m = evaluate(run.rule, truth, label="rule")
    llm_m = evaluate(run.llm, truth, label="llm")
    assert llm_m.recall < 1.0, "mock 层不该独立做到满分，否则它在偷看"
    rule_ids = {c.id for c in rule_m.cases if c.predicted}
    llm_ids = {c.id for c in llm_m.cases if c.predicted}
    assert llm_ids - rule_ids or rule_ids - llm_ids


def test_robustness_retention_is_reported():
    """同义改写后应当出现可观测的退化——这是诚实的泛化信号。"""
    replies = load_replies(DATA / "replies.json")
    perts = robustness.load_perturbations(DATA / "perturbations.json")
    rows = robustness.probe(replies, perts, mode="mock")
    summary = robustness.summarize(rows)
    assert summary["perturbed_n"] == len(perts)
    assert 0.0 <= summary["retention_rate"] <= 1.0
    # 改写全部保持检出会说明改写太弱，起不到探针作用
    assert summary["regressed"] > 0, "改写清单没有触发任何退化，探针无效"
