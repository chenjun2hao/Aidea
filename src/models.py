from typing import Literal, Optional
from pydantic import BaseModel, Field

TargetIndex = Literal["000300", "399006", "H30269"]
Direction = Literal["long", "avoid"]
Op = Literal[">", "<", ">=", "<=", "between"]
SourceStream = Literal["feedback", "independent", "foreign_institution", "contrarian", "seed", "track"]


class SignalSpec(BaseModel):
    feature: str = Field(description="特征库中的特征名（必须严格使用给定特征名）")
    op: Op = Field(description="比较运算符；between 表示闭区间 [low, high]")
    value: float | list[float] = Field(description="阈值数值；op=between 时必须为 [low, high] 两个数")


class HypothesisCardSpec(BaseModel):
    title: str = Field(description="简短标题（20字以内）")
    hypothesis: str = Field(description="明确、可证伪的规律陈述：在什么条件下、哪个指数未来N日如何表现")
    rationale: str = Field(description="经济逻辑、行为金融机制或机构研究依据（100字以内）")
    target_index: TargetIndex = Field(description="检验目标指数代码：000300=沪深300, 399006=创业板指, H30269=中证红利低波")
    benchmark_index: Optional[TargetIndex] = Field(default=None, description="可选相对收益基准指数（如检验红利低波相对创业板超额修复则填 399006）；不用则填 null，表示绝对收益")
    signal: SignalSpec
    filter_feature: Optional[str] = Field(default=None, description="可选第二重过滤特征名（不用则填 null）")
    filter_op: Optional[Op] = Field(default=None, description="过滤条件运算符（filter_feature 非空时必填）")
    filter_value: Optional[float | list[float]] = Field(default=None, description="过滤条件阈值（filter_feature 非空时必填）")
    direction: Direction = Field(description="long=预期信号触发后未来收益高于无条件均值；avoid=预期低于无条件均值（避险/反指）")
    horizon: int = Field(ge=1, le=120, description="前瞻持有/观察窗口（交易日），建议取 5/10/20/40/60 等整数")
    falsification_rule: str = Field(description="什么结果出现即证伪本猜想（需具体，例如样本外方向反转或超额收益<=0）")
    source_ref: str = Field(default="", description="若源自国外权威机构/文献，写明机构或理论名（如 AQR、MSCI Low Volatility、Bridgewater、NBER 等）")


class ProposerOutput(BaseModel):
    cards: list[HypothesisCardSpec]


class ResearcherOutput(BaseModel):
    economic_explanation: str = Field(description="对统计结果的经济学/行为学解释：为何成立或不成立")
    quality_assessment: str = Field(description="评估信号强度、稳定性、样本外表现是否支持原猜想")
    boundary_conditions: list[str] = Field(description="规律可能依赖的市场状态或边界条件（最多3条）")
    follow_up_hypotheses: list[str] = Field(description="基于本轮证据提出的可进一步检验的新方向（最多3条，文字描述即可）")


class AuditorOutput(BaseModel):
    verdict: Literal["robust_candidate", "conditional", "inconclusive", "falsified"] = Field(
        description="robust_candidate=目前难以证伪；conditional=仅在特定条件成立；inconclusive=证据不足；falsified=已被证据证伪"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="对本次审计结论的置信度")
    falsification_argument: str = Field(description="最强证伪理由：核心反证或统计缺陷")
    bias_flags: list[str] = Field(description="数据挖掘/过拟合/小样本/多重检验/体制依赖/风险溢价混淆等偏差标记")
    regime_findings: str = Field(description="结合分年度、牛熊或高低波动分段结果的评价")
    what_would_change_verdict: str = Field(description="未来出现什么证据会改变本次裁决")


class TrackSummary(BaseModel):
    parent_id: str = Field(description="母卡编号，如 HC-0048")
    direction_status: Literal["strengthened", "unchanged_weak", "weakened", "falsified"] = Field(
        description="strengthened=跟踪后证据增强；unchanged_weak=仍只是弱线索无实质增强；weakened=大部分变体弱化/反转；falsified=核心机制被进一步证伪"
    )
    conclusion: str = Field(description="该方向本轮跟踪结论（150字以内），必须引用关键IS/OOS边际、独立波段数和随机择时基准对比")
    best_variant: str = Field(description="相对最值得保留的变体及原因；没有就写'无'（150字以内）")
    next_action: str = Field(description="下一步是否继续跟踪以及具体怎么验证（如仅未来新数据前向观察/停止跟踪/换口径）")


class TrackSynthesis(BaseModel):
    tracks: list[TrackSummary]
    overall_summary: str = Field(description="本次定向跟踪总体结论（150字以内）")


class VariantAuditItem(BaseModel):
    card_id: str
    verdict: Literal["robust_candidate", "conditional", "inconclusive", "falsified"]
    confidence: float = Field(ge=0.0, le=1.0, description="对该变体裁决的置信度")
    comment: str = Field(description="针对该变体的裁决关键理由（100字以内），结合与邻域变体的对比")


class GroupAuditorOutput(BaseModel):
    direction_status: Literal["strengthened", "unchanged_weak", "weakened", "falsified"]
    neighborhood_sensitivity: str = Field(description="参数邻域敏感性评价：规律是否在相邻阈值/窗口稳健，还是只挑中单一幸运点")
    falsification_argument: str = Field(description="该方向整体最强证伪理由（150字以内）")
    bias_flags: list[str]
    regime_findings: str = Field(description="结合牛熊、波动分段与OOS前后半段的评价（100字以内）")
    items: list[VariantAuditItem] = Field(description="每张变体卡的单独裁决，card_id 必须与输入一一对应")
    next_action: str = Field(description="该方向下一步建议：前向观察/换口径/停止跟踪，及具体条件")


class VariantResearchItem(BaseModel):
    card_id: str
    comment: str = Field(description="该变体机制与表现的一句话点评（60字以内）")


class GroupResearcherOutput(BaseModel):
    mechanism_assessment: str = Field(description="对该方向整体经济/行为机制的解释与修正评估（150字以内）")
    best_variant_id: str = Field(description="相对最值得保留的变体 card_id；都不值得则填 NONE")
    items: list[VariantResearchItem] = Field(description="每张变体卡的点评，card_id 与输入一一对应")


class RoundSynthesis(BaseModel):
    summary: str = Field(description="本轮研究核心结论综述（200字以内）")
    robust_rules: list[str] = Field(description="本轮最值得保留/跟踪的规律（没有就留空）")
    falsified_rules: list[str] = Field(description="本轮被证伪、不宜再用的直觉或规律")
    next_round_directions: list[str] = Field(description="建议下一轮反馈驱动研究员重点探索的方向（最多4条）")
