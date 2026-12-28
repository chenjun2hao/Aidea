"""跨流程共享的猜想卡规格去重、预注册校验、样本与裁决硬约束。

主流程（pipeline.run_rounds）、定向跟踪（track.run_tracking）与离线重算共用同一套规则，
避免不同入口的裁决尺度或去重标准分叉。
"""
from __future__ import annotations

import json
from pathlib import Path

from .features import FEATURE_META
from .models import HypothesisCardSpec


def spec_key(c: dict | HypothesisCardSpec) -> tuple:
    d = c.model_dump() if isinstance(c, HypothesisCardSpec) else c
    s = d["signal"]
    return (
        d["target_index"],
        d.get("benchmark_index"),
        s["feature"], s["op"], json.dumps(s["value"], sort_keys=True),
        d.get("filter_feature"), d.get("filter_op"), json.dumps(d.get("filter_value"), sort_keys=True),
        d["direction"], int(d["horizon"]),
    )


def load_all_card_records(cfg: dict) -> list[dict]:
    """读取 output/rounds 下全部历史卡片 JSON，按 card_id 排序并去重。"""
    rounds_dir = Path(cfg["paths"]["output_dir"]) / "rounds"
    by_id: dict[str, dict] = {}
    if not rounds_dir.exists():
        return []
    for p in sorted(rounds_dir.glob("round_*/HC-*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            by_id[rec["card_id"]] = rec
        except (ValueError, KeyError, OSError):
            continue
    return [by_id[k] for k in sorted(by_id)]


def existing_spec_keys(cfg: dict) -> set[tuple]:
    keys = set()
    for rec in load_all_card_records(cfg):
        try:
            keys.add(spec_key(rec["card"]))
        except KeyError:
            continue
    return keys


def validate_cards(
    cards: list[HypothesisCardSpec],
    feat_cache: dict,
    oos_start,
    existing_keys: set[tuple] | None = None,
    frames: dict | None = None,
) -> tuple[list[HypothesisCardSpec], list[str]]:
    """预注册合规校验 + 批内去重 + 跨轮完全同规格去重。"""
    valid: list[HypothesisCardSpec] = []
    dropped: list[str] = []
    seen: set[tuple] = set()
    for c in cards:
        reasons: list[str] = []
        if c.target_index not in feat_cache:
            dropped.append(f"《{c.title}》丢弃原因：未知目标指数 {c.target_index}")
            continue
        feats = feat_cache[c.target_index]
        for feat_name in ([c.signal.feature] + ([c.filter_feature] if c.filter_feature else [])):
            if feat_name not in FEATURE_META or feat_name not in feats.columns:
                reasons.append(f"未知特征 {feat_name}")
            else:
                s = feats.loc[feats.index < oos_start, feat_name].dropna()
                if len(s) < 100:
                    reasons.append(f"特征 {feat_name} 样本内数据不足")

        specs = [c.signal.model_dump()]
        if c.filter_feature:
            if not c.filter_op or c.filter_value is None:
                reasons.append("设置了 filter_feature 但 filter_op/filter_value 为空")
            else:
                specs.append({"feature": c.filter_feature, "op": c.filter_op, "value": c.filter_value})
                if (
                    c.filter_feature == c.signal.feature
                    and c.filter_op == c.signal.op
                    and c.filter_value == c.signal.value
                ):
                    reasons.append("过滤条件与主信号完全重复")
        for spec in specs:
            if spec["op"] == "between":
                v = spec["value"]
                if not isinstance(v, list) or len(v) != 2 or v[0] >= v[1]:
                    reasons.append(f"between 阈值非法: {v}")
            elif isinstance(spec["value"], list):
                reasons.append(f"非 between 阈值不能为数组: {spec['value']}")

        if c.benchmark_index:
            if c.benchmark_index == c.target_index:
                reasons.append("benchmark_index 不能与 target_index 相同")
            elif frames is not None and c.benchmark_index in frames:
                if (frames[c.benchmark_index].index < oos_start).sum() < 100:
                    reasons.append(f"基准指数 {c.benchmark_index} 样本内行情不足")

        key = spec_key(c)
        if key in seen:
            reasons.append("与本批其他卡重复")
        if existing_keys and key in existing_keys:
            reasons.append("与历史已测卡片完全同规格（跨轮去重跳过）")

        if reasons:
            dropped.append(f"《{c.title}》丢弃原因：{'；'.join(reasons)}")
        else:
            seen.add(key)
            valid.append(c)
    return valid, dropped


def enforce_verdict_guardrails(
    st: dict,
    verdict: str,
    min_oos_episodes_verdict: int = 15,
) -> tuple[str, list[str]]:
    """对 LLM 裁决施加确定性硬约束，返回 (最终裁决, 降级原因列表)。

    1. 引擎判定样本不足时，既不允许判 positive（robust_candidate/conditional），也不允许判 falsified（双向保护）。
    2. robust_candidate / conditional 必须满足 OOS 非重叠独立波段、方向边际、单边 p 值门槛；robust_candidate 另需 IS 同向与 OOS FDR。
    """
    if verdict not in ("robust_candidate", "conditional", "falsified"):
        return verdict, []

    reasons: list[str] = []
    if st.get("engine_assessment") == "insufficient_sample":
        if verdict == "falsified":
            reasons.append("全样本或样本外信号日/非重叠独立波段低于最小门槛，样本不足以支持证伪")
        else:
            reasons.append("全样本或样本外信号日/非重叠独立波段低于最小门槛，不允许评为成立")
        return "inconclusive", reasons

    if verdict == "falsified":
        return verdict, []

    oos = st["oos"]
    if oos["n_episodes"] < min_oos_episodes_verdict:
        reasons.append(f"OOS非重叠独立波段仅{oos['n_episodes']}<{min_oos_episodes_verdict}")
    if (oos["signed_edge_pct"] or 0) <= 0:
        reasons.append("OOS方向边际<=0")
    if oos["boot_p_one_sided"] is None or oos["boot_p_one_sided"] >= 0.10:
        reasons.append(f"OOS单边p={oos['boot_p_one_sided']}未达到<0.10")
    if verdict == "robust_candidate":
        q_oos = st.get("bh_fdr_q_oos")
        if q_oos is None or q_oos > 0.2 or (st["is"]["signed_edge_pct"] or 0) <= 0:
            reasons.append("稳健候选还需IS方向边际>0且样本外FDR q<=0.2")
    return ("inconclusive" if reasons else verdict), reasons


def apply_guardrails_to_auditor(aud: dict, st: dict, min_oos_episodes_verdict: int = 15) -> dict:
    """就地更新审计员字典的裁决与中文标签，降级时追加一次性标记说明（幂等）。"""
    old_verdict = aud.get("verdict")
    new_verdict, reasons = enforce_verdict_guardrails(st, old_verdict, min_oos_episodes_verdict)
    if reasons and new_verdict != old_verdict:
        marker = "[系统硬约束复核："
        if marker not in (aud.get("falsification_argument") or ""):
            aud["falsification_argument"] = (
                f"{marker}{'；'.join(reasons)}，由 {old_verdict} 降为 {new_verdict}] "
                + (aud.get("falsification_argument") or "")
            )
        aud["guardrail_downgraded_from"] = old_verdict
        aud["verdict"] = new_verdict
    aud["verdict_cn"] = _verdict_cn(aud.get("verdict"))
    return aud


def _verdict_cn(verdict: str | None) -> str:
    return {
        "robust_candidate": "暂时难以证伪",
        "conditional": "有条件成立",
        "inconclusive": "证据不足",
        "falsified": "已证伪",
    }.get(verdict or "", "审计失败")
