"""分类体系与人工标注的对齐测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hallucination_detector.taxonomy import (
    BY_CODE,
    GT_ALIAS_TO_CODE,
    TYPES,
    Severity,
    resolve_gt_type,
)

DATA = Path(__file__).resolve().parents[1] / "data"


def test_codes_unique():
    codes = [t.code for t in TYPES]
    assert len(codes) == len(set(codes))


def test_labels_unique():
    labels = [t.label_zh for t in TYPES]
    assert len(labels) == len(set(labels))


def test_every_ground_truth_label_is_mapped():
    """人工标注里出现的每个类型名都必须能落到本体系的某个类别。

    新增标注名而忘记更新映射表时，这条测试会失败，避免统计时静默归错类。
    """
    raw = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    labels = {r["hallucination_type"] for r in raw if r["hallucination_type"]}
    unmapped = labels - set(GT_ALIAS_TO_CODE)
    assert not unmapped, f"未映射的人工标注类型：{unmapped}"


def test_resolve_gt_type():
    assert resolve_gt_type("参数编造") == "SPEC_FABRICATION"
    assert resolve_gt_type("政策偏差") == "POLICY_FABRICATION"
    assert resolve_gt_type("政策编造") == "POLICY_FABRICATION"
    assert resolve_gt_type(None) is None
    assert resolve_gt_type("不存在的类型") is None


def test_severity_ordering():
    assert Severity.P0.rank < Severity.P1.rank < Severity.P2.rank < Severity.P3.rank


def test_safety_is_highest_severity():
    """安全类必须是最高优先级——健康风险不能被其它类型压过去。"""
    safety = BY_CODE["SAFETY_MISLEAD"]
    assert safety.severity is Severity.P0
    others = [t for t in TYPES if t.code != "SAFETY_MISLEAD"]
    assert all(t.severity.rank > safety.severity.rank for t in others)


@pytest.mark.parametrize("t", TYPES, ids=[t.code for t in TYPES])
def test_definition_is_present(t):
    assert len(t.definition) > 20, f"{t.code} 缺少可用的判定标准"
