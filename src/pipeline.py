"""单轮及多轮编排：提出 → 预注册校验 → 确定性检验 → 研究员/审计员并行 → 落盘与反哺。"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

from .config import ROOT
from .data import load_market_data
from .features import FEATURE_META, build_feature_panel, catalog_prompt_text
from .ledger import (
    STREAM_CN, VERDICT_CN, append_ledger_and_journal, load_history_cards,
    load_latest_feedback, next_card_seq, next_round_number, save_round_state,
    write_card_artifacts,
)
from .llm import call_llm_structured
from .models import (
    AuditorOutput, HypothesisCardSpec, ProposerOutput, ResearcherOutput, RoundSynthesis,
)
from .stats import attach_multiple_testing, evaluate_card


PROPOSER_COMMON = """你是一位严谨的A股量化策略研究员，任务是提出【可证伪】的指数规律猜想卡。
研究对象仅限三个指数：000300=沪深300，399006=创业板指，H30269=中证红利低波。
所有卡片必须满足：
1. signal.feature（以及可选的 filter_feature）必须严格来自给定特征库英文名，不得自造字段。
2. 阈值 value 必须是参考分位数附近的数值（参考样本内 P10/P25/P50/P75/P90，别拍脑袋用离谱常数；between 时传 [low, high] 两个数）。
3. direction 只能是 long 或 avoid：long=预期信号触发后未来收益【高于】无条件均值；avoid=预期【低于】无条件均值（例如避险或反指效应，用 avoid 表达“跌/跑输”预期，不要用方向相反的模糊措辞）。
4. horizon 取 1~120 的整数（建议 5/10/20/40/60）。filter_feature 若不使用，filter_op 和 filter_value 也必须为 null；若使用则三者都要填全。
5. 避免与其他卡片仅差一点点阈值的重复表达；每张卡应有独立机制。
6. falsification_rule 必须具体可检验（如“样本外方向边际 <= 0”或“样本外区间条件均值低于无条件均值”）。
"""


def _format_history_digest(history: list[dict], limit: int = 30) -> str:
    if not history:
        return "（历史台账为空，这是第一轮）"
    recent = history[-limit:]
    lines = []
    for h in recent:
        lines.append(
            f"- {h['card_id']} [{h['verdict_cn']}] {h['target_name']} `{h['condition']}` ({h['direction']}, {h['horizon']}日): "
            f"IS边际={h['is_edge_pct']}%, OOS边际={h['oos_edge_pct']}%"
        )
    return "\n".join(lines)


def _propose_stream(stream: str, n_cards: int, frames, feat_cache, oos_start, history, feedback, timeout_sec: int) -> tuple[list[HypothesisCardSpec], dict]:
    target = "000300"
    # 用沪深300特征分位数做通用参考，同时提示各指数分别计算其目标分位数
    cat_lines = []
    for code, name in [("000300", "沪深300"), ("399006", "创业板指"), ("H30269", "中证红利低波")]:
        cat_lines.append(f"### 目标指数 {code}（{name}）样本内特征分位数")
        cat_lines.append(catalog_prompt_text(feat_cache[code], oos_start))
    cat_text = "\n\n".join(cat_lines)

    prompt = f"{PROPOSER_COMMON}\n请生成 {n_cards} 张猜想卡。\n"
    if stream == "feedback":
        if feedback is None:
            prompt += (
                "\n【本轮任务：首轮基准探索（尚无上一轮结论可反哺）】\n"
                "作为首轮反馈基线，优先探索A股最值得检验的经典规律：短期反转/中期动量、波动率状态切换、均线趋势过滤、月末/星期效应、估值分位。\n"
            )
        else:
            prompt += (
                "\n【本轮任务：上轮结论反哺驱动】\n"
                "基于上一轮研究结论、未解问题和被证伪方向进行深化、修正、换窗口或加状态过滤再检验（不要原样重复已证伪条件）。\n"
                f"上轮结论与下一轮方向：\n{json.dumps(feedback, ensure_ascii=False, indent=2)}\n\n"
                f"历史台账摘要：\n{_format_history_digest(history)}\n"
            )
    elif stream == "independent":
        prompt += (
            "\n【本轮任务：完全独立的新猜想】\n"
            "刻意不参考、不延续上一轮结论，从市场微观结构、日历效应、量价背离、跨风格相对强弱、波动率结构或均值回归/动量全新视角独立提出猜想。\n"
            f"以下历史已测条件仅供【避重】（不要重复条件本身），不要受其思路启发：\n{_format_history_digest(history, 15)}\n"
        )
    elif stream == "foreign_institution":
        prompt += (
            "\n【本轮任务：国外权威机构/经典文献启发（正向映射）】\n"
            "参考国际权威机构的资产定价或量化研究（例如 AQR 的 time-series momentum / quality / value，MSCI Low Volatility / Minimum Volatility，Bridgewater 风险平价与通胀增长象限，Research Affiliates，NBER 的隔夜vs日内收益、波动率管理、月末效应等研究，AQR 趋势跟踪等），"
            "把其中理论映射到三个A股指数上（可以提出正向有效或该效应在A股呈现不同形态的可证伪卡）。source_ref 必须写明机构/文献名称。\n"
        )
    elif stream == "contrarian":
        prompt += (
            "\n【本轮任务：国外权威观点的“反指”猜想】\n"
            "选择国外权威机构/经典研究中被广泛信奉的结论（例如 AQR 趋势跟踪、标普低波异象、高盛/摩根士丹利动量或超卖反弹观点、经典 RSI 超卖买入等），"
            "大胆假设它在A股这三个指数上【适得其反、方向相反或成为反向指标】（通过 direction='avoid' 或反向阈值表达）。source_ref 写明被反转的原机构/理论及理由。\n"
        )

    prompt += f"\n【特征库及样本内分位数（阈值必须参考目标指数的分位数！）】\n{cat_text}\n"
    out, usage = call_llm_structured(prompt, ProposerOutput, timeout_sec=timeout_sec)
    return out.cards, usage


def _validate_and_dedup(cards: list[HypothesisCardSpec], frames, feat_cache, oos_start) -> tuple[list[HypothesisCardSpec], list[str]]:
    valid = []
    dropped = []
    seen = set()
    for c in cards:
        reasons = []
        feats = feat_cache[c.target_index]
        for feat_name in ([c.signal.feature] + ([c.filter_feature] if c.filter_feature else [])):
            if feat_name not in FEATURE_META:
                reasons.append(f"未知特征 {feat_name}")
            else:
                s = feats.loc[feats.index < oos_start, feat_name].dropna()
                if len(s) < 100:
                    reasons.append(f"特征 {feat_name} 样本内数据不足")
        for spec in ([c.signal] + ([type('F', (), {'feature': c.filter_feature, 'op': c.filter_op, 'value': c.filter_value})()] if c.filter_feature else [])):
            if spec.feature not in FEATURE_META:
                continue
            if spec.op == "between":
                if not isinstance(spec.value, list) or len(spec.value) != 2 or spec.value[0] >= spec.value[1]:
                    reasons.append(f"between 阈值非法: {spec.value}")
            elif isinstance(spec.value, list):
                reasons.append(f"非 between 阈值不能为数组: {spec.value}")
        if c.filter_feature:
            if not c.filter_op or c.filter_value is None:
                reasons.append("设置了 filter_feature 但 filter_op/filter_value 为空")
            elif c.filter_feature == c.signal.feature and c.filter_op == c.signal.op and c.filter_value == c.signal.value:
                reasons.append("过滤条件与主信号完全重复")

        key = (c.target_index, c.signal.feature, c.signal.op, json.dumps(c.signal.value), c.filter_feature, c.filter_op, json.dumps(c.filter_value), c.direction, c.horizon)
        if key in seen:
            reasons.append("与本批其他卡重复")
        if reasons:
            dropped.append(f"《{c.title}》丢弃原因：{'；'.join(reasons)}")
        else:
            seen.add(key)
            valid.append(c)
    return valid, dropped


def _synthesize_round(round_no: int, records: list[dict], timeout_sec: int) -> tuple[dict | None, dict]:
    brief = []
    for r in records:
        c, st, aud = r["card"], r["stats"], r.get("auditor") or {}
        res = r.get("researcher") or {}
        brief.append({
            "card_id": r["card_id"], "stream": r["stream"], "title": c["title"],
            "target": r["target_name"], "cond": st["condition_text"], "direction": c["direction"], "horizon": c["horizon"],
            "is_edge_pct": st["is"]["signed_edge_pct"], "oos_edge_pct": st["oos"]["signed_edge_pct"],
            "oos_n_episodes": st["oos"]["n_episodes"], "q_fdr": st.get("bh_fdr_q_round"),
            "verdict": aud.get("verdict"), "falsification_argument": aud.get("falsification_argument"),
            "follow_up": res.get("follow_up_hypotheses", []),
        })
    prompt = (
        f"你是本轮（第 {round_no} 轮）A股指数规律研究的总主编。下面是各张猜想卡的检验与审计汇总。"
        "请总结本轮结论：哪些规律暂时值得保留跟踪、哪些直觉被证伪、以及下一轮【反馈驱动研究员】应重点探索的 3~4 个具体方向"
        "（方向要具体到特征、机制或市场状态，便于下轮直接转化为猜想卡）。\n\n"
        + json.dumps(brief, ensure_ascii=False, indent=2)
    )
    try:
        syn, usage = call_llm_structured(prompt, RoundSynthesis, timeout_sec=timeout_sec)
        return syn.model_dump(), usage
    except Exception as e:
        return {"summary": f"综述生成失败: {e}", "robust_rules": [], "falsified_rules": [], "next_round_directions": []}, {}


def run_rounds(cfg: dict, n_rounds: int = 1, refresh: bool = False, cards_per_stream: int | None = None, streams: list[str] | None = None) -> list[dict]:
    frames, manifest = load_market_data(cfg, refresh=refresh)
    index_names = {code: meta["name"] for code, meta in cfg["indices"].items()}
    oos_start = pd.Timestamp(cfg["round"]["oos_start_date"])
    feat_cache = {code: build_feature_panel(frames, code) for code in cfg["indices"]}
    timeout_sec = int(cfg["round"].get("llm_timeout_sec", 300))
    n_per = int(cards_per_stream or cfg["round"].get("cards_per_stream", 2))
    max_workers = int(cfg["round"].get("max_workers", 6))
    all_streams = streams or ["feedback", "independent", "foreign_institution", "contrarian"]

    # 第一轮时 feedback 流无上一轮结论则改为通用探索提示（首轮结论后第2轮起自然使用上轮结论）
    results_all = []
    for _ in range(n_rounds):
        round_no = next_round_number(cfg)
        print(f"\n================ 开始第 {round_no} 轮 ================", flush=True)
        t_round = time.time()
        history = load_history_cards(cfg)
        feedback = load_latest_feedback(cfg)
        cur_streams = list(all_streams)

        proposed: list[tuple[str, HypothesisCardSpec]] = []
        usage_total = {"elapsed_sec": 0.0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(cur_streams))) as ex:
            futs = {
                ex.submit(_propose_stream, s, n_per, frames, feat_cache, oos_start, history, feedback, timeout_sec): s
                for s in cur_streams
            }
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    cards, u = fut.result()
                    for c in cards:
                        proposed.append((s, c))
                    for k in usage_total:
                        usage_total[k] += u.get(k, 0)
                    print(f"  [提出完成] {STREAM_CN.get(s, s)}: {len(cards)} 张", flush=True)
                except Exception as e:
                    print(f"  [提出失败] {s}: {e}", flush=True)

        # 保留提出时的来源流（首轮 feedback 退化已在上面处理）
        raw_cards = [c for _, c in proposed]
        valid_cards, dropped = _validate_and_dedup(raw_cards, frames, feat_cache, oos_start)
        stream_by_id = {id(c): s for s, c in proposed}
        for d in dropped:
            print(f"  [校验过滤] {d}", flush=True)
        print(f"  通过预注册校验：{len(valid_cards)}/{len(raw_cards)} 张，进入确定性统计检验与并行双角色审计...", flush=True)

        records = []
        seq = next_card_seq(cfg)
        for i, c in enumerate(valid_cards):
            cid = f"HC-{seq + i:04d}"
            st = evaluate_card(c, frames[c.target_index]["close"], feat_cache[c.target_index], oos_start, cfg, seed_offset=seq + i)
            rec = {
                "card_id": cid,
                "round_no": round_no,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "stream": stream_by_id.get(id(c), "independent"),
                "target_name": index_names[c.target_index],
                "card": c.model_dump(),
                "stats": st,
            }
            records.append(rec)

        attach_multiple_testing(records)
        for r in records:
            write_card_artifacts(cfg, r)  # 先落统计版档案，审计后覆盖最终版

        # 外层按卡并发、内层研究员/审计员两角色并发；外层并发数折半以控制同时运行的 claude 子进程总数
        outer_workers = max(1, max_workers // 2)
        with ThreadPoolExecutor(max_workers=outer_workers) as ex:
            futs = [ex.submit(_review_card_parallel_inner, r, timeout_sec, max_workers) for r in records]
            for fut in as_completed(futs):
                r = fut.result()
                for k in usage_total:
                    usage_total[k] += r.pop("_usage", {}).get(k, 0)
                write_card_artifacts(cfg, r)
                aud = r.get("auditor") or {}
                print(f"  [检验完成] {r['card_id']} {r['card']['title']} -> {aud.get('verdict_cn', '审计失败')} | OOS边际 {r['stats']['oos']['signed_edge_pct']}%", flush=True)

        # 台账排序回编号顺序
        records.sort(key=lambda r: r["card_id"])
        synthesis, u_syn = _synthesize_round(round_no, records, timeout_sec)
        for k in usage_total:
            usage_total[k] += u_syn.get(k, 0)

        meta = {
            "oos_start": str(oos_start.date()),
            "data_manifest": manifest.get("files", {}),
            "n_proposed": len(raw_cards),
            "dropped": dropped,
            "llm_elapsed_sec": round(usage_total["elapsed_sec"], 1),
            "llm_cost_usd": round(usage_total["cost_usd"], 4),
        }
        _, jfile = append_ledger_and_journal(cfg, round_no, records, synthesis, meta)
        save_round_state(cfg, round_no, {
            "round_no": round_no,
            "synthesis": synthesis,
            "cards_summary": [
                {
                    "card_id": r["card_id"], "condition": r["stats"]["condition_text"],
                    "verdict": (r.get("auditor") or {}).get("verdict"),
                    "oos_edge_pct": r["stats"]["oos"]["signed_edge_pct"],
                }
                for r in records
            ],
        })
        print(f"第 {round_no} 轮完成，用时 {round(time.time() - t_round, 1)}s。日志：{jfile}", flush=True)
        results_all.append({"round_no": round_no, "synthesis": synthesis, "records": records})

    return results_all


def _review_card_parallel_inner(rec: dict, timeout_sec: int, max_workers: int) -> dict:
    """对单张卡，真正并行启动独立的研究员子代理与证伪审计员子代理（二者互不可见）。"""
    c, st = rec["card"], rec["stats"]
    payload = json.dumps({
        "卡片": {
            "标题": c["title"], "假设": c["hypothesis"], "逻辑": c["rationale"],
            "目标指数": c["target_index"], "触发条件": st["condition_text"],
            "方向": c["direction"], "窗口交易日": c["horizon"], "预注册证伪规则": c["falsification_rule"],
            "来源": c.get("source_ref", ""),
        },
        "统计检验结果": st,
        "符号说明": "signed_edge_pct 正数=符合猜想方向；nw_tstat 是条件组与无条件组差值的 Newey-West t 值（正号表示条件均值高于无条件均值，负号表示低于）；boot_p_one_sided 是方向调整后的单边块自助 p 值；n_episodes 是独立触发波段数（比信号日数更能反映独立样本量）。",
    }, ensure_ascii=False, indent=2)

    researcher_prompt = (
        "你是【新猜想研究员】子代理（独立工作，不知道审计员结论）。"
        "请根据给定的确定性统计结果，解释该规律成立或不成立的经济学/行为金融机制，评估其信号强度、样本外稳定性和可用边界，并提出后续可检验方向。只基于给定数据，不要编造数字。\n\n" + payload
    )
    auditor_prompt = (
        "你是【证伪审计员】子代理（独立工作，不知道研究员结论）。任务是不留情面地挑错与证伪。"
        "重点检查：样本内与样本外方向是否反转、独立波段数(n_episodes)是否过少（如<15个独立波段却宣称规律）、多重检验 FDR、牛熊/高低波动分段是否翻转、"
        "是否只是长期 beta 或单一市场体制代理、参数阈值是否过拟合。严格对照预注册证伪规则给出裁决 verdict（robust_candidate 门槛要很高）。只基于给定数据。\n\n" + payload
    )

    with ThreadPoolExecutor(max_workers=2) as inner_ex:
        f_res = inner_ex.submit(call_llm_structured, researcher_prompt, ResearcherOutput, timeout_sec)
        f_aud = inner_ex.submit(call_llm_structured, auditor_prompt, AuditorOutput, timeout_sec)
        usage = {"elapsed_sec": 0.0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        try:
            res_obj, u1 = f_res.result()
            rec["researcher"] = res_obj.model_dump()
            for k in usage:
                usage[k] += u1.get(k, 0)
        except Exception as e:
            rec["researcher"] = None
            rec["researcher_error"] = str(e)
        try:
            aud_obj, u2 = f_aud.result()
            d = aud_obj.model_dump()
            # 引擎样本硬约束：独立波段不足或样本外样本不足的卡，不允许评为“暂时难以证伪”
            oos_ep = st["oos"]["n_episodes"]
            full_ep = st["full"]["n_episodes"]
            if st["engine_assessment"] == "insufficient_sample" and d["verdict"] in ("robust_candidate", "conditional"):
                d["verdict"] = "inconclusive"
                d["falsification_argument"] = (
                    f"[系统降级：全样本独立波段 {full_ep} 或样本外独立波段 {oos_ep} 不足，原裁决不允许评为成立] "
                    + d["falsification_argument"]
                )
            d["verdict_cn"] = VERDICT_CN.get(d["verdict"], d["verdict"])
            rec["auditor"] = d
            for k in usage:
                usage[k] += u2.get(k, 0)
        except Exception as e:
            rec["auditor"] = None
            rec["auditor_error"] = str(e)
    rec["_usage"] = usage
    return rec
