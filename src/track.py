"""定向跟踪：围绕指定母卡生成预注册变体（参数邻域/状态过滤/窗口/相对收益口径），横向对比验证。"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

from .data import load_market_data
from .features import FEATURE_META, build_feature_panel
from .ledger import (
    VERDICT_CN, append_ledger_and_journal, load_latest_feedback, next_card_seq,
    next_round_number, output_root, save_round_state, write_card_artifacts,
)
from .llm import call_llm_structured
from .models import (
    GroupAuditorOutput, GroupResearcherOutput, HypothesisCardSpec,
)
from .stats import attach_multiple_testing, evaluate_card
from .validation import (
    apply_guardrails_to_auditor, existing_spec_keys as _existing_spec_keys,
    load_all_card_records, spec_key as _spec_key, validate_cards,
)

DEFAULT_TRACK_PARENTS = ["HC-0048", "HC-0046", "HC-0018"]


def _load_parent_records(cfg: dict, parent_ids: list[str]) -> dict[str, dict]:
    out = Path(cfg["paths"]["output_dir"])
    found: dict[str, dict] = {}
    for pdir in sorted((out / "rounds").glob("round_*")):
        for cid in parent_ids:
            p = pdir / f"{cid}.json"
            if p.exists():
                found[cid] = json.loads(p.read_text(encoding="utf-8"))
    missing = [c for c in parent_ids if c not in found]
    if missing:
        raise ValueError(f"未找到母卡档案: {', '.join(missing)}")
    return found


# _spec_key / _existing_spec_keys 由 src.validation 统一提供（保留别名兼容旧调用）


def build_track_variants(parents: dict[str, dict]) -> list[tuple[str, str, HypothesisCardSpec]]:
    """返回 (parent_id, tag, card_spec) 列表。每个变体对应明确的待验证缺陷或邻域问题。"""
    specs: list[tuple[str, str, HypothesisCardSpec]] = []

    def add(parent_id: str, tag: str, target: str, title: str, signal: dict,
            direction: str, horizon: int, rationale: str, falsify: str,
            filter_: tuple | None = None, bench: str | None = None, hyp: str = ""):
        spec = HypothesisCardSpec(
            title=title,
            hypothesis=hyp or f"当信号条件满足时，目标指数未来{horizon}个交易日{'相对基准超额' if bench else '绝对'}收益{'高于' if direction == 'long' else '低于'}无条件均值。",
            rationale=rationale,
            target_index=target,
            benchmark_index=bench,
            signal=signal,
            filter_feature=filter_[0] if filter_ else None,
            filter_op=filter_[1] if filter_ else None,
            filter_value=filter_[2] if filter_ else None,
            direction=direction,
            horizon=horizon,
            falsification_rule=falsify,
            source_ref=f"定向跟踪母卡 {parent_id}（{tag}）",
        )
        specs.append((parent_id, tag, spec))

    for pid in parents:
        base = parents[pid]["card"]
        target = base["target_index"]
        if pid == "HC-0048" or (base["signal"]["feature"] == "div_minus_cyb_20" and target == "H30269"):
            add(pid, "相对创业板口径原条件", target, "红利跑输创业板中波相对修复",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.10},
                "long", 40,
                "母卡检验的是绝对收益，但风格跑输逻辑应对应相对收益。改用相对创业板指收益口径，并将波动过滤放宽至15%~32%以增加独立样本。",
                "样本外相对收益方向边际<=0，或非重叠单笔收益跑输等暴露随机择时基准。",
                filter_=("vol_20", "between", [0.15, 0.32]), bench="399006",
                hyp="红利低波相对创业板20日跑输超10%且处于15%~32%中波动区间时，未来40日红利低波相对创业板指有正超额。")
            add(pid, "阈值放宽-8%", target, "红利跑输8%风格修复",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.08},
                "long", 40,
                "检验母卡-10.27%阈值是否过窄、靠少数事件支撑；放宽至-8%检验邻域稳健性。",
                "样本外方向边际<=0，或效应完全依赖原-10.27%阈值邻域外消失。",
                filter_=("vol_20", "between", [0.15, 0.32]), bench="399006")
            add(pid, "阈值收紧-12%", target, "红利深度跑输风格修复",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.12},
                "long", 40,
                "检验更极端跑输（-12%）是否对应更强的均值回归，还是跌入价值陷阱。",
                "样本外方向边际<=0。",
                filter_=("vol_20", "between", [0.15, 0.35]), bench="399006")
            add(pid, "短窗口20日", target, "红利跑输20日快速修复",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.09},
                "long", 20,
                "缩短持有窗口至20日，检验风格修复是否集中在事件后前一个月，降低时间敞口。",
                "样本外20日方向边际<=0。",
                filter_=("vol_20", "between", [0.15, 0.32]), bench="399006")
            add(pid, "去掉波动过滤", target, "红利跑输无波动过滤检验",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.09},
                "long", 40,
                "剥离vol_20过滤条件，检验母卡效果究竟来自风格跑输本身，还是中波动状态选择。",
                "样本外方向边际<=0，或样本外表现明显差于带中波动过滤的变体。",
                filter_=None, bench="399006")
            add(pid, "趋势保护过滤", target, "红利跑输非破位修复",
                {"feature": "div_minus_cyb_20", "op": "<=", "value": -0.09},
                "long", 40,
                "排除红利低波自身跌破MA200超5%的下行通道，检验趋势保护能否提升修复胜率与稳定性。",
                "样本外方向边际<=0。",
                filter_=("close_ma200", ">", -0.05), bench="399006")

        elif pid == "HC-0046" or (base["signal"]["feature"] == "pe_change_60" and target == "000300"):
            add(pid, "原邻域略放宽", target, "PE压缩低分位40日修复",
                {"feature": "pe_change_60", "op": "<=", "value": -0.10},
                "long", 40,
                "将母卡PE60日降幅阈值从-12.87%放宽到-10%、PE分位放宽到15%，检验结论对阈值微扰是否敏感。",
                "样本外方向边际<=0，或样本内外符号再次相反。",
                filter_=("pe_pctile_250", "<=", 0.15), bench=None)
            add(pid, "更严估值压缩", target, "深度PE压缩修复",
                {"feature": "pe_change_60", "op": "<=", "value": -0.15},
                "long", 40,
                "收紧PE压缩至-15%、PE分位10%以内，检验更极端估值出清是否带来更强且IS/OOS一致的修复。",
                "样本外方向边际<=0或OOS独立波段不足10。",
                filter_=("pe_pctile_250", "<=", 0.10), bench=None)
            add(pid, "纯低PE分位剥离压缩", target, "纯低PE分位基准对照",
                {"feature": "pe_pctile_250", "op": "<=", "value": 0.10},
                "long", 40,
                "去掉pe_change_60条件，只保留低估值分位，作为对照检验母卡超额是来自估值低还是短期压缩冲击。",
                "样本外方向边际<=0，或与压缩变体无差异说明压缩速度无增量。",
                filter_=None, bench=None)
            add(pid, "恐慌波动交互", target, "高波PE急缩修复",
                {"feature": "pe_change_60", "op": "<=", "value": -0.10},
                "long", 40,
                "母卡上轮审计提示恐慌出清可能依赖高波动子状态，检验vol_20>=28%时PE压缩的反弹效应。",
                "样本外方向边际<=0。",
                filter_=("vol_20", ">=", 0.28), bench=None)
            add(pid, "短窗口20日", target, "PE压缩20日修复",
                {"feature": "pe_change_60", "op": "<=", "value": -0.10},
                "long", 20,
                "检验估值压缩修复是否集中在20日短窗口，避免40日窗口混入中期趋势噪音。",
                "样本外方向边际<=0。",
                filter_=("pe_pctile_250", "<=", 0.15), bench=None)
            add(pid, "趋势过滤保护", target, "非熊市破位PE压缩修复",
                {"feature": "pe_change_60", "op": "<=", "value": -0.10},
                "long", 40,
                "增加close_ma200>-0.05过滤，避免在长期大熊市主跌段接飞刀，检验样本内为负是否源于此。",
                "样本外方向边际<=0，或样本内超额仍显著为负。",
                filter_=("close_ma200", ">", -0.05), bench=None)

        elif pid == "HC-0018" or ("month_end" in base["signal"]["feature"] and target == "000300"):
            add(pid, "精确末3交易日", target, "月末3交易日窗口",
                {"feature": "tdays_to_month_end", "op": "<=", "value": 2},
                "long", 5,
                "原卡按自然日距离月末<=2天，周末会导致窗口漂移；改用倒数第3个交易日起触发，持有5日覆盖跨月。",
                "样本外方向边际<=0或波段起点均值为负。",
                filter_=None, bench=None)
            add(pid, "精确末2交易日", target, "月末2交易日窗口",
                {"feature": "tdays_to_month_end", "op": "<=", "value": 1},
                "long", 5,
                "收窄到最后2个交易日触发，聚焦机构月末调仓与资金结算窗口。",
                "样本外方向边际<=0。",
                filter_=None, bench=None)
            add(pid, "末日买博月初", target, "月末最后一日收盘买入",
                {"feature": "tdays_to_month_end", "op": "<=", "value": 0},
                "long", 5,
                "仅在每月最后一个交易日收盘触发，纯检验下月前5个交易日的月初效应（剔除月末当天波动）。",
                "样本外方向边际<=0。",
                filter_=None, bench=None)
            add(pid, "月初前2日触发", target, "月初窗口动量延续",
                {"feature": "tdays_from_month_start", "op": "<=", "value": 1},
                "long", 5,
                "检验效应是发生在月初前段还是仅由月末最后两天贡献：在月初第1~2个交易日收盘触发持有5日。",
                "样本外方向边际<=0。",
                filter_=None, bench=None)
            add(pid, "拉长10日窗口", target, "月末跨月10日窗口",
                {"feature": "tdays_to_month_end", "op": "<=", "value": 2},
                "long", 10,
                "将持有期拉长至10个交易日，检验月末流入效应是否具有持续性还是仅1~3日短促现象。",
                "样本外方向边际<=0。",
                filter_=None, bench=None)
            add(pid, "牛市趋势内月末效应", target, "MA200上方月末效应",
                {"feature": "tdays_to_month_end", "op": "<=", "value": 2},
                "long", 5,
                "检验月末效应是否仅在上升趋势中成立、在熊市中被风险抛售抵消。",
                "样本外方向边际<=0，或牛熊分段无差异。",
                filter_=("close_ma200", ">", 0), bench=None)

    return specs


def _validate_variants(cards: list[HypothesisCardSpec], feat_cache, oos_start, existing_keys: set[tuple]):
    return validate_cards(cards, feat_cache, oos_start, existing_keys=existing_keys)


def _review_track_group(parent_id: str, parent_rec: dict, group_records: list[dict], timeout_sec: int) -> tuple[str, dict, dict, dict]:
    """同一母卡的变体放在一起对比评审：研究员与审计员并行且互不可见。"""
    parent_brief = {
        "母卡编号": parent_id,
        "母卡标题": parent_rec["card"]["title"],
        "母卡条件": parent_rec["stats"]["condition_text"],
        "母卡方向窗口": f"{parent_rec['card']['direction']}/{parent_rec['card']['horizon']}日",
        "母卡IS边际%": parent_rec["stats"]["is"]["signed_edge_pct"],
        "母卡OOS边际%": parent_rec["stats"]["oos"]["signed_edge_pct"],
        "母卡OOS独立波段": parent_rec["stats"]["oos"]["n_episodes"],
        "母卡审计理由": (parent_rec.get("auditor") or {}).get("falsification_argument", ""),
    }
    variants_payload = []
    for r in group_records:
        variants_payload.append({
            "card_id": r["card_id"],
            "变体标签": r.get("track_tag", ""),
            "标题": r["card"]["title"],
            "条件": r["stats"]["condition_text"],
            "收益口径": r["stats"].get("return_basis"),
            "方向与窗口": f"{r['card']['direction']}/{r['card']['horizon']}日",
            "预注册证伪规则": r["card"]["falsification_rule"],
            "IS": r["stats"]["is"],
            "OOS": r["stats"]["oos"],
            "全样本": r["stats"]["full"],
            "OOS前后半段": r["stats"].get("oos_halves"),
            "分段": r["stats"]["regimes"],
            "回测含随机择时基准": r["stats"]["backtest"],
            "正边际年份占比": r["stats"]["positive_years_ratio"],
            "全样本FDR_q": r["stats"].get("bh_fdr_q_round"),
            "样本外FDR_q": r["stats"].get("bh_fdr_q_oos"),
        })
    base_info = json.dumps({
        "母卡信息": parent_brief,
        "变体对比数据": variants_payload,
        "口径说明": "signed_edge_pct>0表示符合该卡方向；n_episodes为独立触发波段数；样本外FDR_q为本批样本外单边bootstrap经BH校正后的q值（全样本FDR可能主要靠样本内拉低）；backtest中random_timing_avg_trade_ret_pct为等笔数等持有期非重叠随机择时基准平均单笔收益，avg_trade_excess_vs_random_pct为其超额，beat_random_pct为跑赢随机的百分比；nw_tstat符号未按方向调整（正号代表条件收益高于无条件）。",
    }, ensure_ascii=False)

    researcher_prompt = (
        "你是【定向跟踪·新猜想研究员】子代理，独立工作，不知道审计员结论。"
        "下面是一条母猜想方向的多个预注册变体（参数邻域、窗口、状态过滤、相对收益口径）的统一统计结果。"
        "请横向比较：哪个变体机制最自洽、是否只是单一幸运阈值、参数放宽/收紧与状态过滤后效应是增强还是消散。只基于给定数据，不要编造数字。\n\n" + base_info
    )
    auditor_prompt = (
        "你是【定向跟踪·证伪审计员】子代理，独立工作，不知道研究员结论。任务是对这一整组变体做横向证伪审计。"
        "重点对比：1) 邻域敏感性（变体阈值稍动超额是否大幅衰减/反转，说明挑中幸运点）；2) IS与OOS、OOS前半段与后半段是否一致；"
        "3) 非重叠独立波段数（n_episodes，收益窗口间隔不足horizon已合并）与非重叠交易笔数（OOS非重叠独立波段<15不得给conditional或robust_candidate；样本不足引擎判定insufficient_sample时既不能给robust_candidate/conditional也不能给falsified，只能给inconclusive）；"
        "4) 单笔收益是否真跑赢random_timing_avg_trade_ret_pct（而不是靠低仓位/长牛市beta）；5) 样本外FDR_q与OOS单边p（conditional至少要求OOS边际>0且OOS单边p<0.10，全样本FDR低但OOS不显著不能给conditional）。"
        "items 必须包含输入的每一个 card_id 且不能多。verdict 四选一：robust_candidate/conditional/inconclusive/falsified。\n\n" + base_info
    )

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_res = ex.submit(call_llm_structured, researcher_prompt, GroupResearcherOutput, timeout_sec)
        f_aud = ex.submit(call_llm_structured, auditor_prompt, GroupAuditorOutput, timeout_sec)
        res_out, u1 = f_res.result()
        aud_out, u2 = f_aud.result()

    usage = {}
    for k in ("elapsed_sec", "cost_usd", "input_tokens", "output_tokens"):
        usage[k] = u1.get(k, 0) + u2.get(k, 0)
    group_info = {
        "researcher_mechanism": res_out.mechanism_assessment,
        "researcher_best_variant_id": res_out.best_variant_id,
        "auditor_direction_status": aud_out.direction_status,
        "neighborhood_sensitivity": aud_out.neighborhood_sensitivity,
        "group_falsification_argument": aud_out.falsification_argument,
        "group_bias_flags": aud_out.bias_flags,
        "group_regime_findings": aud_out.regime_findings,
        "next_action": aud_out.next_action,
    }
    return parent_id, res_out.model_dump(), aud_out.model_dump(), {"usage": usage, "group_info": group_info}


def run_tracking(cfg: dict, parent_ids: list[str] | None = None, refresh: bool = False) -> dict:
    parent_ids = parent_ids or list(DEFAULT_TRACK_PARENTS)
    frames, manifest = load_market_data(cfg, refresh=refresh)
    index_names = {code: meta["name"] for code, meta in cfg["indices"].items()}
    oos_start = pd.Timestamp(cfg["round"]["oos_start_date"])
    feat_cache = {code: build_feature_panel(frames, code) for code in cfg["indices"]}
    timeout_sec = int(cfg["round"].get("llm_timeout_sec", 300))
    max_workers = int(cfg["round"].get("max_workers", 4))

    parents = _load_parent_records(cfg, parent_ids)
    round_no = next_round_number(cfg)
    print(f"\n================ 定向跟踪（第 {round_no} 轮台账批次）母卡: {', '.join(parent_ids)} ================", flush=True)
    t0 = time.time()

    raw = build_track_variants(parents)
    existing_keys = _existing_spec_keys(cfg)
    cards_only = [c for _, _, c in raw]
    valid_cards, dropped = _validate_variants(cards_only, feat_cache, oos_start, existing_keys)
    # 映射回 parent_id 和 tag（按对象 id）
    meta_by_obj = {id(c): (pid, tag) for pid, tag, c in raw}
    for d in dropped:
        print(f"  [过滤] {d}", flush=True)

    seq = next_card_seq(cfg)
    records = []
    for i, c in enumerate(valid_cards):
        cid = f"HC-{seq + i:04d}"
        pid, tag = meta_by_obj[id(c)]
        bench_close = frames[c.benchmark_index]["close"] if c.benchmark_index else None
        st = evaluate_card(
            c, frames[c.target_index]["close"], feat_cache[c.target_index],
            oos_start, cfg, seed_offset=seq + i, bench_close=bench_close,
        )
        rec = {
            "card_id": cid,
            "round_no": round_no,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stream": "track",
            "parent_id": pid,
            "track_tag": tag,
            "target_name": index_names[c.target_index] + (f"（相对{index_names[c.benchmark_index]}）" if c.benchmark_index else ""),
            "card": c.model_dump(),
            "stats": st,
        }
        records.append(rec)

    attach_multiple_testing(records, all_records=load_all_card_records(cfg) + records)
    for r in records:
        write_card_artifacts(cfg, r)
    min_oos_ep_verdict = int(cfg["round"].get("min_oos_episodes_verdict", 15))
    print(f"  定向变体通过校验 {len(records)}/{len(raw)} 张，开始统计后按母卡分组并行双角色评审...", flush=True)

    usage_total = {"elapsed_sec": 0.0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
    group_results: dict[str, dict] = {}
    by_parent: dict[str, list[dict]] = {}
    for r in records:
        by_parent.setdefault(r["parent_id"], []).append(r)

    with ThreadPoolExecutor(max_workers=max(1, min(len(by_parent), max_workers // 2 or 1))) as ex:
        futs = {
            ex.submit(_review_track_group, pid, parents[pid], grp, timeout_sec): pid
            for pid, grp in by_parent.items()
        }
        for fut in as_completed(futs):
            fut_pid = futs[fut]
            try:
                pid, res_d, aud_d, extra = fut.result()
                for k in usage_total:
                    usage_total[k] += extra["usage"].get(k, 0)
                group_results[pid] = {"researcher": res_d, "auditor": aud_d, **extra["group_info"]}
                print(f"  [跟踪评审完成] {pid}: 方向状态={aud_d['direction_status']}, 最佳变体={res_d['best_variant_id']}", flush=True)
            except Exception as e:
                print(f"  [跟踪评审失败] {fut_pid}: {e}", flush=True)
                grp = by_parent[fut_pid]
                group_results[fut_pid] = {
                    "researcher": {"mechanism_assessment": f"评审调用失败：{e}", "best_variant_id": "NONE", "items": []},
                    "auditor": {"direction_status": "unchanged_weak", "items": []},
                    "researcher_mechanism": f"评审调用失败：{e}",
                    "researcher_best_variant_id": "NONE",
                    "auditor_direction_status": "unchanged_weak",
                    "neighborhood_sensitivity": "评审未完成",
                    "group_falsification_argument": f"评审子代理失败，保守判为证据不足：{e}",
                    "group_bias_flags": ["评审未完成"],
                    "group_regime_findings": "评审未完成",
                    "next_action": "检查子代理调用后重跑跟踪",
                }

    # 将组评审结果写回每张卡（兼容既有台账与逐卡档案结构），并应用样本硬约束
    res_item_map = {}
    aud_item_map = {}
    for pid, gr in group_results.items():
        for it in gr["researcher"].get("items", []):
            res_item_map[it["card_id"]] = it["comment"]
        for it in gr["auditor"].get("items", []):
            aud_item_map[it["card_id"]] = it

    for r in records:
        cid = r["card_id"]
        pid = r["parent_id"]
        gr = group_results[pid]
        aud_item = aud_item_map.get(cid)
        verdict = aud_item["verdict"] if aud_item else "inconclusive"
        confidence = aud_item["confidence"] if aud_item else 0.5
        comment = aud_item["comment"] if aud_item else "未返回单独裁决，保守记为证据不足"
        r["auditor"] = apply_guardrails_to_auditor(
            {
                "verdict": verdict,
                "confidence": confidence,
                "falsification_argument": f"{comment} ｜ 组级核心证伪理由：{gr['group_falsification_argument']}",
                "bias_flags": gr["group_bias_flags"],
                "regime_findings": gr["group_regime_findings"],
                "what_would_change_verdict": gr["next_action"],
            },
            r["stats"], min_oos_ep_verdict,
        )
        r["researcher"] = {
            "economic_explanation": res_item_map.get(cid, "") + " ｜ 方向机制评估：" + gr["researcher_mechanism"],
            "quality_assessment": f"参数邻域敏感性：{gr['neighborhood_sensitivity']}",
            "boundary_conditions": [],
            "follow_up_hypotheses": [gr["next_action"]],
        }
        write_card_artifacts(cfg, r)

    status_cn = {
        "strengthened": "证据增强",
        "unchanged_weak": "仍是弱线索",
        "weakened": "变体普遍弱化",
        "falsified": "进一步证伪",
    }
    robust_lines, falsified_lines, next_dirs = [], [], []
    for pid, gr in group_results.items():
        st_cn = status_cn.get(gr["auditor_direction_status"], gr["auditor_direction_status"])
        line = (
            f"**{pid}（{status_cn and st_cn}）**：最佳变体 {gr['researcher_best_variant_id']}。"
            f"机制评估：{gr['researcher_mechanism']} ｜ 邻域敏感性：{gr['neighborhood_sensitivity']}"
        )
        if gr["auditor_direction_status"] in ("strengthened", "unchanged_weak"):
            robust_lines.append(line)
        else:
            falsified_lines.append(line)
        next_dirs.append(f"{pid}：{gr['next_action']}")

    synthesis = {
        "summary": "定向跟踪批次完成。" + "；".join(
            f"{pid}={status_cn.get(gr['auditor_direction_status'], gr['auditor_direction_status'])}"
            for pid, gr in group_results.items()
        ) + "。详细横向评审见本轮跟踪报告。",
        "robust_rules": robust_lines,
        "falsified_rules": falsified_lines,
        "next_round_directions": next_dirs,
    }

    records.sort(key=lambda r: r["card_id"])
    meta = {
        "oos_start": str(oos_start.date()),
        "data_manifest": manifest.get("files", {}),
        "n_proposed": len(raw),
        "dropped": dropped,
        "llm_elapsed_sec": round(usage_total["elapsed_sec"], 1),
        "llm_cost_usd": round(usage_total["cost_usd"], 4),
    }
    _, jfile = append_ledger_and_journal(cfg, round_no, records, synthesis, meta)
    save_round_state(cfg, round_no, {
        "round_no": round_no,
        "mode": "track",
        "synthesis": synthesis,
        "tracks": group_results,
        "cards_summary": [
            {
                "card_id": r["card_id"], "parent_id": r["parent_id"], "tag": r["track_tag"],
                "condition": r["stats"]["condition_text"],
                "verdict": r["auditor"]["verdict"],
                "oos_edge_pct": r["stats"]["oos"]["signed_edge_pct"],
            }
            for r in records
        ],
    })

    # 额外输出一份专门的定向跟踪对比报告（含变体对比总表）
    rdir = Path(cfg["paths"]["output_dir"]) / "rounds" / f"round_{round_no:03d}"
    tlines = [f"# 定向跟踪报告 · 批次 {round_no}（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", ""]
    for pid in parent_ids:
        if pid not in group_results:
            continue
        gr = group_results[pid]
        tlines += [
            f"## {pid} 方向跟踪",
            f"- **方向状态判定**：{status_cn.get(gr['auditor_direction_status'], gr['auditor_direction_status'])}",
            f"- **研究员机制评估**：{gr['researcher_mechanism']}",
            f"- **研究员最佳变体**：{gr['researcher_best_variant_id']}",
            f"- **审计员邻域敏感性**：{gr['neighborhood_sensitivity']}",
            f"- **审计员组级证伪理由**：{gr['group_falsification_argument']}",
            f"- **下一步建议**：{gr['next_action']}",
            "",
            "| 卡号 | 变体 | 条件 | 收益口径 | 方向/窗口 | IS边际% | OOS边际% | OOS波段 | OOS随机基准超额 | FDR q | 裁决 |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in by_parent[pid]:
            st = r["stats"]
            bto = st["backtest"]["oos"]
            tlines.append(
                f"| [{r['card_id']}](../../cards/{r['card_id']}.md) | {r['track_tag']} | `{st['condition_text']}` | "
                f"{'相对创业板' if r['card'].get('benchmark_index') else '绝对收益'} | {r['card']['direction']}/{r['card']['horizon']}日 | "
                f"{st['is']['signed_edge_pct']} | {st['oos']['signed_edge_pct']} | {st['oos']['n_episodes']} | "
                f"{bto.get('avg_trade_excess_vs_random_pct', '-')} | {st.get('bh_fdr_q_oos')} | {r['auditor']['verdict_cn']} |"
            )
        tlines.append("")
    report_path = rdir / "track_report.md"
    report_path.write_text("\n".join(tlines), encoding="utf-8")

    print(f"定向跟踪完成，用时 {round(time.time() - t0, 1)}s。报告：{report_path}", flush=True)
    return {"round_no": round_no, "synthesis": synthesis, "report": str(report_path), "records": records, "tracks": group_results}


def re_review_round(cfg: dict, round_no: int) -> dict:
    """在既有跟踪批次上按最新统计/硬约束重算并复核，沿用原卡号并覆盖该轮台账记录。"""
    rdir = Path(cfg["paths"]["output_dir"]) / "rounds" / f"round_{round_no:03d}"
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(rdir.glob("HC-*.json"))]
    if not records:
        raise ValueError(f"第 {round_no} 轮没有找到卡片 JSON")
    frames, manifest = load_market_data(cfg, refresh=False)
    oos_start = pd.Timestamp(cfg["round"]["oos_start_date"])
    feat_cache = {code: build_feature_panel(frames, code) for code in cfg["indices"]}
    timeout_sec = int(cfg["round"].get("llm_timeout_sec", 300))
    max_workers = int(cfg["round"].get("max_workers", 4))

    parents = _load_parent_records(cfg, sorted({r["parent_id"] for r in records if r.get("parent_id")}))
    for r in records:
        c = r["card"]
        bench_close = frames[c["benchmark_index"]]["close"] if c.get("benchmark_index") else None
        from .models import HypothesisCardSpec as _H
        r["stats"] = evaluate_card(
            _H(**c), frames[c["target_index"]]["close"], feat_cache[c["target_index"]],
            oos_start, cfg, seed_offset=int(r["card_id"].split("-")[-1]), bench_close=bench_close,
        )
    prior_other = [r for r in load_all_card_records(cfg) if int(r["round_no"]) != int(round_no)]
    attach_multiple_testing(records, all_records=prior_other + records)
    min_oos_ep_verdict = int(cfg["round"].get("min_oos_episodes_verdict", 15))

    by_parent: dict[str, list[dict]] = {}
    for r in records:
        by_parent.setdefault(r["parent_id"], []).append(r)

    group_results: dict[str, dict] = {}
    usage_total = {"elapsed_sec": 0.0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
    with ThreadPoolExecutor(max_workers=max(1, min(len(by_parent), max_workers // 2 or 1))) as ex:
        futs = {ex.submit(_review_track_group, pid, parents[pid], grp, timeout_sec): pid for pid, grp in by_parent.items()}
        for fut in as_completed(futs):
            pid, res_d, aud_d, extra = fut.result()
            for k in usage_total:
                usage_total[k] += extra["usage"].get(k, 0)
            group_results[pid] = {"researcher": res_d, "auditor": aud_d, **extra["group_info"]}
            print(f"  [复核完成] {pid}: {aud_d['direction_status']}", flush=True)

    res_item_map, aud_item_map = {}, {}
    for pid, gr in group_results.items():
        for it in gr["researcher"].get("items", []):
            res_item_map[it["card_id"]] = it["comment"]
        for it in gr["auditor"].get("items", []):
            aud_item_map[it["card_id"]] = it

    for r in records:
        cid, gr = r["card_id"], group_results[r["parent_id"]]
        aud_item = aud_item_map.get(cid)
        verdict = aud_item["verdict"] if aud_item else "inconclusive"
        comment = aud_item["comment"] if aud_item else "未返回单独裁决"
        r["auditor"] = apply_guardrails_to_auditor(
            {
                "verdict": verdict,
                "confidence": aud_item["confidence"] if aud_item else 0.5,
                "falsification_argument": f"{comment} ｜ 组级核心证伪理由：{gr['group_falsification_argument']}",
                "bias_flags": gr["group_bias_flags"],
                "regime_findings": gr["group_regime_findings"],
                "what_would_change_verdict": gr["next_action"],
            },
            r["stats"], min_oos_ep_verdict,
        )
        r["researcher"] = {
            "economic_explanation": res_item_map.get(cid, "") + " ｜ 方向机制评估：" + gr["researcher_mechanism"],
            "quality_assessment": f"参数邻域敏感性：{gr['neighborhood_sensitivity']}",
            "boundary_conditions": [],
            "follow_up_hypotheses": [gr["next_action"]],
        }
        write_card_artifacts(cfg, r)

    status_cn = {"strengthened": "证据增强", "unchanged_weak": "仍是弱线索", "weakened": "变体普遍弱化", "falsified": "进一步证伪"}
    robust_lines, falsified_lines, next_dirs = [], [], []
    for pid, gr in group_results.items():
        line = (
            f"**{pid}（{status_cn.get(gr['auditor_direction_status'], gr['auditor_direction_status'])}）**："
            f"最佳变体 {gr['researcher_best_variant_id']}。机制评估：{gr['researcher_mechanism']} ｜ 邻域敏感性：{gr['neighborhood_sensitivity']}"
        )
        (robust_lines if gr["auditor_direction_status"] in ("strengthened", "unchanged_weak") else falsified_lines).append(line)
        next_dirs.append(f"{pid}：{gr['next_action']}")
    synthesis = {
        "summary": "定向跟踪复核完成。" + "；".join(
            f"{pid}={status_cn.get(gr['auditor_direction_status'], gr['auditor_direction_status'])}" for pid, gr in group_results.items()
        ),
        "robust_rules": robust_lines, "falsified_rules": falsified_lines, "next_round_directions": next_dirs,
    }
    meta = {
        "oos_start": str(oos_start.date()),
        "data_manifest": manifest.get("files", {}),
        "n_proposed": len(records),
        "dropped": [],
        "llm_elapsed_sec": round(usage_total["elapsed_sec"], 1),
        "llm_cost_usd": round(usage_total["cost_usd"], 4),
    }
    append_ledger_and_journal(cfg, round_no, records, synthesis, meta)
    prev_fb = json.loads((Path(cfg["paths"]["output_dir"]) / "state" / f"round_{round_no:03d}_feedback.json").read_text(encoding="utf-8"))
    prev_fb.update({"synthesis": synthesis, "tracks": group_results})
    prev_fb["cards_summary"] = [
        {"card_id": r["card_id"], "parent_id": r["parent_id"], "tag": r.get("track_tag", ""), "condition": r["stats"]["condition_text"], "verdict": r["auditor"]["verdict"], "oos_edge_pct": r["stats"]["oos"]["signed_edge_pct"]}
        for r in sorted(records, key=lambda x: x["card_id"])
    ]
    save_round_state(cfg, round_no, prev_fb)

    parent_order = list(dict.fromkeys(r["parent_id"] for r in records))
    tlines = [f"# 定向跟踪报告 · 批次 {round_no}（复核版 {datetime.now().strftime('%Y-%m-%d %H:%M')}）", ""]
    for pid in parent_order:
        gr = group_results[pid]
        tlines += [
            f"## {pid} 方向跟踪",
            f"- **方向状态判定**：{status_cn.get(gr['auditor_direction_status'], gr['auditor_direction_status'])}",
            f"- **研究员机制评估**：{gr['researcher_mechanism']}",
            f"- **研究员最佳变体**：{gr['researcher_best_variant_id']}",
            f"- **审计员邻域敏感性**：{gr['neighborhood_sensitivity']}",
            f"- **审计员组级证伪理由**：{gr['group_falsification_argument']}",
            f"- **下一步建议**：{gr['next_action']}",
            "",
            "| 卡号 | 变体 | 条件 | 收益口径 | 方向/窗口 | IS边际% | OOS边际% | OOS波段 | OOS随机基准超额 | OOS FDR q | 裁决 |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in by_parent[pid]:
            st = r["stats"]
            bto = st["backtest"]["oos"]
            tlines.append(
                f"| [{r['card_id']}](../../cards/{r['card_id']}.md) | {r.get('track_tag', '')} | `{st['condition_text']}` | "
                f"{'相对创业板' if r['card'].get('benchmark_index') else '绝对收益'} | {r['card']['direction']}/{r['card']['horizon']}日 | "
                f"{st['is']['signed_edge_pct']} | {st['oos']['signed_edge_pct']} | {st['oos']['n_episodes']} | "
                f"{bto.get('avg_trade_excess_vs_random_pct', '-')} | {st.get('bh_fdr_q_oos')} | {r['auditor']['verdict_cn']} |"
            )
        tlines.append("")
    report_path = rdir / "track_report.md"
    report_path.write_text("\n".join(tlines), encoding="utf-8")
    return {"round_no": round_no, "report": str(report_path), "records": records}
