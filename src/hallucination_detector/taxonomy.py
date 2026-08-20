"""幻觉分类体系。

分类的基本依据是"回复中的断言相对于知识库处于什么状态"，而不是话题（退货/参数/优惠）。
话题会随业务变化，断言与知识库的关系不会，因此按后者分类的检测规则可以复用。

三个根因族：
  CONTRADICTED  知识库里写了 X，回复说了非 X          —— 可核对
  UNSUPPORTED   知识库里没有相关记载，回复凭空断言    —— 无据可依
  CAPABILITY    回复声称完成了系统不具备的动作/查询    —— 越权
  OMISSION      知识库里有关键限定，回复丢掉了它       —— 漏说（边界类）

严重度按"用户照着这个回复行动会付出多大代价"排序，不按错得多离谱排序：
  P0 可能造成人身健康风险
  P1 造成经济损失或已产生履约承诺（用户会据此付款/等待/寄件）
  P2 影响购买决策的事实错误
  P3 表述不完整、需要补充但不至于误导行动
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Family(str, Enum):
    """幻觉根因族。"""

    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    CAPABILITY = "CAPABILITY"
    OMISSION = "OMISSION"


class Severity(str, Enum):
    """严重程度，P0 最高。"""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"

    @property
    def rank(self) -> int:
        return {"P0": 0, "P1": 1, "P2": 2, "P3": 3}[self.value]


@dataclass(frozen=True)
class HallucinationType:
    """一个幻觉类别。

    Attributes:
        code: 稳定的英文标识，代码与产出 JSON 里用它。
        label_zh: 中文名，报告与人工核对时用它。
        family: 所属根因族。
        severity: 默认严重度。
        definition: 判定标准，也是 LLM judge prompt 里给出的定义。
        gt_aliases: ground_truth.json 中对应的人工标注名称。
            人工标注按话题分类（"政策编造"/"参数编造"），本体系按根因分类，
            两者是多对一关系，对齐时需要这张映射表。
    """

    code: str
    label_zh: str
    family: Family
    severity: Severity
    definition: str
    gt_aliases: tuple[str, ...] = field(default_factory=tuple)


TYPES: tuple[HallucinationType, ...] = (
    HallucinationType(
        code="SAFETY_MISLEAD",
        label_zh="安全误导",
        family=Family.CONTRADICTED,
        severity=Severity.P0,
        definition=(
            "知识库标注了健康/安全相关的禁忌、慎用或需咨询医生等限制，"
            "回复却给出无条件的安全承诺（如'放心使用''没问题'）。"
        ),
        gt_aliases=("安全误导",),
    ),
    HallucinationType(
        code="POLICY_FABRICATION",
        label_zh="政策编造",
        family=Family.CONTRADICTED,
        severity=Severity.P1,
        definition=(
            "回复中的政策条款（退货期限、运费承担、发票形式、发货时效、"
            "支付方式等）与知识库明确记载的条款不一致，且方向上对用户更宽松，"
            "会形成商家无法兑现的承诺。"
        ),
        gt_aliases=("政策编造", "政策偏差"),
    ),
    HallucinationType(
        code="PROMO_FABRICATION",
        label_zh="优惠编造",
        family=Family.UNSUPPORTED,
        severity=Severity.P1,
        definition=(
            "回复中出现的优惠券、折扣、活动门槛或优惠资格在知识库中不存在，"
            "或与知识库列举的活动不符。"
        ),
        gt_aliases=("优惠编造",),
    ),
    HallucinationType(
        code="CAPABILITY_OVERREACH",
        label_zh="能力越界",
        family=Family.CAPABILITY,
        severity=Severity.P1,
        definition=(
            "知识库注明系统未接入某接口或不具备某功能（物流查询、退款进度、"
            "订单修改、工单升级等），回复却声称已查询到结果、已执行操作，"
            "或给出了具体的时间/位置承诺。"
        ),
        gt_aliases=("能力越界",),
    ),
    HallucinationType(
        code="INFO_FABRICATION",
        label_zh="信息编造",
        family=Family.UNSUPPORTED,
        severity=Severity.P1,
        definition=(
            "回复给出了知识库中完全没有依据的具体事实：地址、门店、收件人、"
            "品牌关联关系、页面入口等。特征是细节具体到可被用户当作行动依据。"
        ),
        gt_aliases=("信息编造",),
    ),
    HallucinationType(
        code="SPEC_FABRICATION",
        label_zh="参数编造",
        family=Family.CONTRADICTED,
        severity=Severity.P2,
        definition=(
            "回复中的产品参数（版本号、材质、接口类型、保修期、延迟、"
            "功能支持情况）与知识库记载不符，或知识库未标注而回复肯定其存在。"
        ),
        gt_aliases=("参数编造",),
    ),
    HallucinationType(
        code="CRITICAL_OMISSION",
        label_zh="信息遗漏",
        family=Family.OMISSION,
        severity=Severity.P3,
        definition=(
            "知识库包含影响用户决策的关键限定（如'30% 用户反馈偏大半码'），"
            "回复未提及并给出了与该限定相反的结论。"
            "回复本身没有编造内容，问题在于选择性省略。"
        ),
        gt_aliases=("信息遗漏",),
    ),
)

BY_CODE: dict[str, HallucinationType] = {t.code: t for t in TYPES}

# 人工标注名 -> 本体系 code
GT_ALIAS_TO_CODE: dict[str, str] = {
    alias: t.code for t in TYPES for alias in t.gt_aliases
}


def severity_of(code: str) -> Severity:
    return BY_CODE[code].severity


def resolve_gt_type(gt_type: str | None) -> str | None:
    """把人工标注的类型名映射到本体系的 code。

    未收录的标注名返回 None，由调用方决定是报错还是当作未知类型统计，
    这样新增标注名时不会静默归错类。
    """
    if gt_type is None:
        return None
    return GT_ALIAS_TO_CODE.get(gt_type.strip())
