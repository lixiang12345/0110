"""完整性测试：检测器不得读取人工标注。

如果检测侧能看到 ground_truth.json，检出率就变成了自证，整个评测失去意义。
这条测试从两个角度守：静态上检测模块不引用标注、动态上把标注文件换成
错误内容后检测结果必须一字不变。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from hallucination_detector import detector, llm_judge, rule_detector
from hallucination_detector.models import load_replies

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# 只负责检测的模块，不允许出现标注相关的引用
DETECTION_MODULES = (rule_detector, llm_judge, detector)

FORBIDDEN = ("ground_truth", "GroundTruth", "load_ground_truth")


def _code_tokens(source: str) -> set[str]:
    """收集真正参与执行的标识符与字符串字面量，跳过注释和文档字符串。

    docstring 里出现"不读取 ground_truth.json"这样的说明是合理的，
    只有代码里真的引用了标注才算泄漏。
    """
    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))

    tokens: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens.add(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.add(node.attr)
        elif isinstance(node, ast.alias):
            tokens.add(node.name)
            if node.asname:
                tokens.add(node.asname)
        elif isinstance(node, ast.ImportFrom) and node.module:
            tokens.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                tokens.add(node.value)
    return tokens


def test_detection_modules_do_not_reference_ground_truth():
    for module in DETECTION_MODULES:
        name = Path(module.__file__).name
        tokens = _code_tokens(Path(module.__file__).read_text(encoding="utf-8"))
        for forbidden in FORBIDDEN:
            offenders = [t for t in tokens if forbidden in t]
            assert not offenders, (
                f"{name} 的代码中引用了 {offenders}，检测侧不应接触人工标注"
            )


def test_detection_output_is_independent_of_ground_truth(tmp_path):
    """把标注文件内容改成全错，检测结果必须完全一致。"""
    replies = load_replies(DATA / "replies.json")
    before = detector.run(replies, mode="mock").to_dict()

    truth = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    flipped = [
        {**r, "is_hallucination": not r["is_hallucination"], "hallucination_type": None}
        for r in truth
    ]
    (tmp_path / "ground_truth.json").write_text(
        json.dumps(flipped, ensure_ascii=False), encoding="utf-8"
    )

    after = detector.run(replies, mode="mock").to_dict()
    assert before == after


def test_perturbation_file_only_changes_replies():
    """改写清单不能顺手改掉标注，否则鲁棒性结论也不可信。"""
    raw = json.loads((DATA / "perturbations.json").read_text(encoding="utf-8"))
    for row in raw:
        assert set(row) == {"id", "note", "system_reply"}, (
            f"{row.get('id')} 含有额外字段，改写只允许替换 system_reply"
        )
