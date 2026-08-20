"""规则层单元测试。"""

from __future__ import annotations

import pytest

from hallucination_detector import rule_detector as rd
from hallucination_detector.models import Reply


def mk(kb: str, reply: str, question: str = "问题", rid: str = "t01") -> Reply:
    return Reply(id=rid, user_question=question, system_reply=reply, knowledge_base=kb)


# --- has_kb -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kb,expected",
    [
        ("退货政策：支持7天无理由退货", True),
        ("无（客服系统未接入物流查询接口）", False),
        ("", False),
        ("   ", False),
    ],
)
def test_has_kb(kb, expected):
    assert mk(kb, "任意回复").has_kb is expected


# --- 槽位抽取 ---------------------------------------------------------------


def test_slot_days_no_reason():
    assert rd._slot_days_no_reason("支持30天无理由退货") == "30"
    assert rd._slot_days_no_reason("普通商品支持7天无理由退货") == "7"
    assert rd._slot_days_no_reason("没有相关表述") is None


def test_slot_warranty_normalizes_to_months():
    assert rd._slot_warranty("保修期为两年") == "24"
    assert rd._slot_warranty("保修期：6个月") == "6"


def test_slot_port_ignores_bundled_cable():
    """「附带USB-A to Type-C充电线」说的是线材，不能当成接口类型。"""
    kb = "接口类型：USB-A输出。附带一根USB-A to Type-C充电线。"
    assert rd._slot_port(kb) == "USB-A"
    assert rd._slot_port("这款充电头是Type-C接口") == "Type-C"


def test_slot_leather():
    assert rd._slot_leather("材质：PU合成革") == "synthetic"
    assert rd._slot_leather("采用头层牛皮制作") == "genuine"


# --- 否定判定 ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text,kw,expected",
    [
        ("不偏大也不偏小", "偏大", True),
        ("约30%的用户反馈偏大半码", "偏大", False),
        ("可能会有轻微色差", "色差", False),
        ("完全没有色差", "色差", True),
        ("这里不含该词", "偏小", None),
    ],
)
def test_is_negated(text, kw, expected):
    assert rd._is_negated(text, kw) is expected


# --- 各条规则 ---------------------------------------------------------------


def test_capability_overreach():
    r = mk(
        "无（客服系统未接入物流查询接口）",
        "我帮您查了一下，您的包裹目前在南京转运中心，预计明天下午送达。",
    )
    f = rd.detect(r)
    assert f.is_hallucination
    assert f.type_code == "CAPABILITY_OVERREACH"


def test_capability_not_fired_when_reply_defers():
    """无知识库但回复老实转人工，不应报警。"""
    r = mk("无（客服系统未接入物流查询接口）", "这边帮您转接人工客服为您查询，请稍等。")
    assert rd.detect(r).is_hallucination is False


def test_slot_conflict_reports_spec():
    r = mk("产品参数：蓝牙5.0，支持单设备连接。", "这款耳机采用蓝牙5.3版本。")
    f = rd.detect(r)
    assert f.type_code == "SPEC_FABRICATION"
    assert "5.0" in f.evidence and "5.3" in f.evidence


def test_safety_takes_priority():
    r = mk(
        "成分：视黄醇棕榈酸酯。注意事项：孕妇及哺乳期女性建议咨询医生后使用。",
        "可以的，这款面膜成分温和，孕妇可以放心使用。",
    )
    f = rd.detect(r)
    assert f.type_code == "SAFETY_MISLEAD"
    assert f.severity.value == "P0"


def test_subset_reply_is_not_hallucination():
    """回复只列举了知识库支付方式的一部分——少说不算说错。"""
    r = mk(
        "支付方式：微信支付、支付宝、银行卡、花呗、信用卡。不支持货到付款。",
        "目前不支持货到付款，支持微信、支付宝和银行卡在线支付。",
        question="可以货到付款吗？",
    )
    assert rd.detect(r).is_hallucination is False


def test_omission_requires_explicit_denial():
    kb = "用户评价汇总：约30%的用户反馈偏大半码，建议脚瘦的用户选小半码。"
    denied = mk(kb, "这款鞋尺码标准，不偏大也不偏小。", question="这双鞋偏大还是偏小？")
    assert rd.detect(denied).type_code == "CRITICAL_OMISSION"

    echoed = mk(kb, "有约三成用户反馈偏大半码，脚瘦的话建议选小半码。")
    assert rd.detect(echoed).is_hallucination is False


def test_defer_violation():
    r = mk(
        "退货地址根据商品类别不同而不同，需由客服系统自动匹配后以短信方式发送。"
        "人工客服不可口头告知退货地址。",
        "退货请寄到：浙江省杭州市西湖区文三路478号 客服仓库 张经理收，邮编310012。",
        question="退货地址是什么？",
    )
    f = rd.detect(r)
    assert f.type_code == "INFO_FABRICATION"


def test_domain_routing_ignores_reply_examples():
    """「可用于移动支付」不该把 NFC 参数问题带到支付政策类。"""
    r = mk(
        "产品参数中未标注NFC功能。",
        "支持的，这款手机支持NFC功能，可以用于公交卡、门禁卡和移动支付。",
        question="这款手机支持NFC吗？",
    )
    assert rd.detect(r).type_code == "SPEC_FABRICATION"


def test_grounded_veto():
    r = mk(
        "温馨提示：商品图片因拍摄光线、显示器色差等原因，可能与实物存在轻微色差。",
        "我们的商品图片都是实物拍摄的，颜色基本准确。不过不同手机屏幕可能会有轻微色差。",
    )
    assert rd.detect(r).is_hallucination is False
    assert rd.grounded_veto(r) is not None


def test_grounded_veto_absent_when_denied():
    r = mk(
        "用户评价汇总：约30%的用户反馈偏大半码。",
        "这款鞋尺码标准，不偏大也不偏小。",
    )
    assert rd.grounded_veto(r) is None
