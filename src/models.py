from typing import Literal, Optional
from pydantic import BaseModel, Field

TargetIndex = Literal["000300", "399006", "H30269"]
Direction = Literal["long", "avoid"]
Op = Literal[">", "<", ">=", "<=", "between"]
SourceStream = Literal["feedback", "independent", "foreign_institution", "contrarian", "seed"]


class SignalSpec(BaseModel):
    feature: str = Field(description="特征库中的特征名（必须严格使用给定特征名）")
    op: Op = Field(description="比较运算符；between 表示闭区间 [low, high]")
    value: float | list[float] = Field(description="阈值数值；op=between 时必须为 [low, high] 两个数")


class HypothesisCardSpec(BaseModel):
    title: str = Field(description="简短标题（20字以内）")
    hypothesis: str = Field(description="明确、可证伪的规律陈述：在什么条件下、哪个指数未来N日如何表现")
    rationale: str = Field(description="经济逻辑、行为金融机制或机构研究依据（100字以内）")
    target_index: TargetIndex = Field(description="检验目标指数代码：000300=沪深300, 399006=创业板指, H30269=中证红利低波")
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


class RoundSynthesis(BaseModel):
    summary: str = Field(description="本轮研究核心结论综述（200字以内）")
    robust_rules: list[str] = Field(description="本轮最值得保留/跟踪的规律（没有就留空）")
    falsified_rules: list[str] = Field(description="本轮被证伪、不宜再用的直觉或规律")
    next_round_directions: list[str] = Field(description="建议下一轮反馈驱动研究员重点探索的方向（最多4条）")
