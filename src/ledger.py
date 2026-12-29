"""台账（ledger）、通过与证据不足汇总（success.md）、逐卡档案（cards/）、研究日志（journal/）与跨轮记忆读写。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import ROOT
from .validation import load_all_card_records

VERDICT_CN = {
    "robust_candidate": "暂时难以证伪",
    "conditional": "有条件成立",
    "inconclusive": "证据不足",
    "falsified": "已证伪",
}

STREAM_CN = {
    "feedback": "上轮反馈驱动",
    "independent": "独立新猜想（不看上轮）",
    "foreign_institution": "国外权威机构/文献启发",
    "contrarian": "国外权威观点的反指猜想",
    "seed": "种子卡",
    "track": "定向跟踪变体",
}


def output_root(cfg: dict) -> Path:
    p = Path(cfg["paths"]["output_dir"])
    for sub in ("cards", "journal", "rounds", "state"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def ledger_paths(cfg: dict) -> tuple[Path, Path]:
    root = output_root(cfg)
    return root / "ledger.csv", root / "ledger.md"


def load_history_cards(cfg: dict) -> list[dict]:
    csv_path, _ = ledger_paths(cfg)
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    return df.to_dict("records")


def next_card_seq(cfg: dict) -> int:
    csv_path, _ = ledger_paths(cfg)
    if not csv_path.exists():
        return 1
    df = pd.read_csv(csv_path, dtype={"card_id": str})
    nums = []
    for cid in df["card_id"].dropna():
        try:
            nums.append(int(str(cid).split("-")[-1]))
        except ValueError:
            continue
    return max(nums, default=0) + 1


def next_round_number(cfg: dict) -> int:
    state_file = output_root(cfg) / "state" / "round_counter.json"
    if state_file.exists():
        return int(json.loads(state_file.read_text(encoding="utf-8"))["last_round"]) + 1
    return 1


def save_round_state(cfg: dict, round_no: int, summary_payload: dict) -> None:
    out = output_root(cfg)
    (out / "state" / "round_counter.json").write_text(
        json.dumps({"last_round": round_no}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "state" / f"round_{round_no:03d}_feedback.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "state" / "latest_feedback.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_latest_feedback(cfg: dict) -> dict | None:
    p = output_root(cfg) / "state" / "latest_feedback.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_card_artifacts(cfg: dict, rec: dict) -> Path:
    out = output_root(cfg)
    card_id = rec["card_id"]
    jdir = out / "rounds" / f"round_{rec['round_no']:03d}"
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / f"{card_id}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    card = rec["card"]
    st = rec["stats"]
    aud = rec.get("auditor") or {}
    res = rec.get("researcher") or {}

    def seg_row(label: str, s: dict) -> str:
        return (
            f"| {label} | {s['n_signal_days']} | {s['n_episodes']} | {s['coverage_pct']}% | "
            f"{_fmt(s['mean_ret_cond_pct'])} | {_fmt(s['mean_ret_uncond_pct'])} | {_fmt(s['excess_vs_uncond_pct'])} | "
            f"{_fmt(s['signed_edge_pct'])} | {_fmt(s['direction_win_rate_pct'])}% | {_fmt(s['nw_tstat'])} | "
            f"{_fmt(s['boot_p_one_sided'], 4)} |"
        )

    regime_lines = [
        f"| {k} | {v['n_signal_days']} | {v['n_episodes']} | {_fmt(v['mean_ret_cond_pct'])} | {_fmt(v['signed_edge_pct'])} |"
        for k, v in st["regimes"].items()
    ]
    yr_lines = [
        f"| {r['year']} | {r['n_days']} | {r['cond_ret_pct']:.2f}% | {r['uncond_ret_pct']:.2f}% | {r['signed_edge_pct']:+.2f}% |"
        for r in st["yearly"]
    ]
    bt_f = st["backtest"]["full"]
    bt_o = st["backtest"]["oos"]

    oos_halves_lines = [
        f"| {v['range']} | {v['n_signal_days']} | {v['n_episodes']} | {_fmt(v['signed_edge_pct'])} | {_fmt(v['boot_p_one_sided'], 4)} |"
        for k, v in (st.get("oos_halves") or {}).items()
    ]
    track_line = f"- **跟踪母卡**：{rec['parent_id']}\n" if rec.get("parent_id") else ""

    md = f"""# {card_id} · {card['title']}

- **轮次**：第 {rec['round_no']} 轮
- **来源流**：{STREAM_CN.get(rec['stream'], rec['stream'])}
{track_line}- **收益口径**：{st.get('return_basis', '绝对收益')}；目标指数 {rec['target_name']}（{card['target_index']}）
- **方向定义**：{'long（预期信号后跑赢无条件均值）' if card['direction'] == 'long' else 'avoid（预期信号后跑输无条件均值 / 避险或反指）'}
- **观察窗口**：未来 {card['horizon']} 个交易日（t 日收盘确认信号）
- **触发条件**：`{st['condition_text']}`
- **来源依据 / 参考机构**：{card.get('source_ref') or '—'}
- **证伪规则（提出时预注册）**：{card['falsification_rule']}

## 猜想陈述与逻辑
- **可证伪陈述**：{card['hypothesis']}
- **机制解释**：{card['rationale']}

## 核心统计结果（超额 = 信号触发均值 - 无条件均值；方向边际 signed_edge 正数=支持猜想）

| 区间 | 信号日数 | 非重叠独立波段 | 覆盖率 | 条件组均值 | 无条件均值 | 超额 | 方向边际 | 方向胜率 | NW t | Bootstrap p(单边) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{seg_row('样本内 IS（<样本外起点）', st['is'])}
{seg_row('样本外 OOS', st['oos'])}
{seg_row('全样本', st['full'])}

- **引擎初判**：`{st['engine_assessment']}`
- **多重检验校正后 BH-FDR q 值**：批内全样本 {st.get('bh_fdr_q_round')} ｜ 批内样本外 {st.get('bh_fdr_q_oos', '—')} ｜ 跨轮累计样本外 {st.get('bh_fdr_q_all_oos', '—')}
- **年度方向边际为正年份占比**：{st['positive_years_ratio']}

### 样本外（OOS）前后半段稳定性

| OOS 子区间 | 信号日数 | 独立波段数 | 方向边际% | Bootstrap p |
|---|---:|---:|---:|---:|
{chr(10).join(oos_halves_lines) if oos_halves_lines else '| - | - | - | - | - |'}

## 分段稳健性（方向边际 %）

| 市场分段 | 信号日数 | 独立波段数 | 条件均值收益 | 方向边际 |
|---|---:|---:|---:|---:|
{chr(10).join(regime_lines)}

## 分年度表现

| 年份 | 信号日数 | 条件组收益 | 无条件收益 | 方向边际 |
|---|---:|---:|---:|---:|
{chr(10).join(yr_lines) if yr_lines else '| - | - | - | - | - |'}

## 非重叠事件回测（信号收盘入场持有到期，扣除双边成本）

| 区间 | 交易笔数 | 持仓时间占比 | 策略年化 | 买入持有年化 | 年化超额 | 最大回撤 | 买入持有最大回撤 | 单笔均收益 | 随机择时单笔均收益 | 单笔超额vs随机 | 跑赢随机比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全样本 | {bt_f.get('n_trades', 0)} | {bt_f.get('exposure_pct', '-')} | {bt_f.get('ann_return_pct', '-')}% | {bt_f.get('buy_hold_ann_return_pct', '-')}% | {bt_f.get('excess_ann_vs_bh_pct', '-')} | {bt_f.get('max_drawdown_pct', '-')}% | {bt_f.get('buy_hold_max_drawdown_pct', '-')}% | {bt_f.get('avg_trade_ret_pct', '-')}% | {bt_f.get('random_timing_avg_trade_ret_pct', '-')} | {bt_f.get('avg_trade_excess_vs_random_pct', '-')} | {bt_f.get('beat_random_pct', '-')}% |
| 样本外 | {bt_o.get('n_trades', 0)} | {bt_o.get('exposure_pct', '-')} | {bt_o.get('ann_return_pct', '-')} | {bt_o.get('buy_hold_ann_return_pct', '-')}% | {bt_o.get('excess_ann_vs_bh_pct', '-')} | {bt_o.get('max_drawdown_pct', '-')}% | {bt_o.get('buy_hold_max_drawdown_pct', '-')}% | {bt_o.get('avg_trade_ret_pct', '-')}% | {bt_o.get('random_timing_avg_trade_ret_pct', '-')} | {bt_o.get('avg_trade_excess_vs_random_pct', '-')} | {bt_o.get('beat_random_pct', '-')}% |

## 子代理 A：新猜想研究员（独立解读）
- **经济学解释**：{res.get('economic_explanation', rec.get('researcher_error', '未完成'))}
- **质量评估**：{res.get('quality_assessment', '')}
- **边界条件**：{'；'.join(res.get('boundary_conditions', []))}
- **后续可检验方向**：{'；'.join(res.get('follow_up_hypotheses', []))}

## 子代理 B：证伪审计员（独立挑刺）
- **最终裁决**：**{aud.get('verdict_cn', VERDICT_CN.get(aud.get('verdict'), rec.get('auditor_error', '未完成')))}**（置信度 {aud.get('confidence', '-')}）
- **最强证伪理由**：{aud.get('falsification_argument', '')}
- **偏差标记**：{', '.join(aud.get('bias_flags', []))}
- **分段/体制发现**：{aud.get('regime_findings', '')}
- **改变裁决所需证据**：{aud.get('what_would_change_verdict', '')}
"""
    card_md = out / "cards" / f"{card_id}.md"
    card_md.write_text(md, encoding="utf-8")
    return card_md


def _fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:.{digits}f}"


_LEDGER_COLS = [
    "card_id", "round_no", "created_at", "stream", "target_index", "target_name", "title",
    "condition", "direction", "horizon", "is_edge_pct", "oos_edge_pct", "oos_n_days", "oos_episodes",
    "oos_p_one_sided", "full_q_fdr", "oos_q_fdr", "oos_q_fdr_all", "engine_assessment", "verdict",
    "verdict_cn", "confidence", "source_ref", "archive",
]


def _record_to_row(r: dict) -> dict:
    c, st, aud = r["card"], r["stats"], r.get("auditor") or {}
    return {
        "card_id": r["card_id"],
        "round_no": r["round_no"],
        "created_at": r["created_at"],
        "stream": r["stream"],
        "target_index": c["target_index"],
        "target_name": r["target_name"],
        "title": c["title"],
        "condition": st["condition_text"],
        "direction": c["direction"],
        "horizon": c["horizon"],
        "is_edge_pct": st["is"]["signed_edge_pct"],
        "oos_edge_pct": st["oos"]["signed_edge_pct"],
        "oos_n_days": st["oos"]["n_signal_days"],
        "oos_episodes": st["oos"]["n_episodes"],
        "oos_p_one_sided": st["oos"]["boot_p_one_sided"],
        "full_q_fdr": st.get("bh_fdr_q_round"),
        "oos_q_fdr": st.get("bh_fdr_q_oos"),
        "oos_q_fdr_all": st.get("bh_fdr_q_all_oos"),
        "engine_assessment": st["engine_assessment"],
        "verdict": aud.get("verdict", "error"),
        "verdict_cn": aud.get("verdict_cn", "审计失败"),
        "confidence": aud.get("confidence"),
        "source_ref": c.get("source_ref", ""),
        "archive": f"cards/{r['card_id']}.md",
    }


def _ledger_md(df: pd.DataFrame) -> str:
    lines = [
        "# 猜想卡总台账",
        "",
        "说明：`方向边际` 为按猜想方向调整后的超额收益（正数 = 支持猜想）；OOS 为样本外区间。",
        "",
        "| 卡号 | 轮次 | 来源 | 指数 | 条件 | 方向/窗口 | 样本内边际% | 样本外边际% | OOS非重叠波段 | 批内OOS q | 累计OOS q | 审计裁决 |",
        "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.iterrows():
        cond = str(r["condition"]).replace("|", "\\|")
        lines.append(
            f"| {r['card_id']} | {r['round_no']} | {STREAM_CN.get(r['stream'], r['stream'])} | "
            f"{r['target_name']} | `{cond}` | {r['direction']}/{r['horizon']}日 | "
            f"{r['is_edge_pct']} | {_fmt(r['oos_edge_pct'])} | {r['oos_episodes']} | "
            f"{_fmt(r.get('oos_q_fdr'), 3)} | {_fmt(r.get('oos_q_fdr_all'), 3)} | "
            f"[{r['verdict_cn']}]({r['archive']}) |"
        )
    return "\n".join(lines) + "\n"


_ENGINE_CN = {
    "direction_confirmed_is_oos": "IS/OOS方向一致",
    "insufficient_sample": "样本不足",
    "weak_or_negative": "边际弱或为负",
    "oos_reversed": "样本外反转",
}


def _success_table(records: list[dict]) -> list[str]:
    lines = [
        "| 卡号 | 轮次 | 来源 | 指数 | 条件 | 方向/窗口 | IS边际% | OOS边际% | OOS独立波段 | OOS单边p | 批内OOS q | 累计OOS q | 引擎初判 | 裁决 | 档案 |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in records:
        c, st = r["card"], r["stats"]
        aud = r.get("auditor") or {}
        cond = str(st["condition_text"]).replace("|", "\\|")
        verdict = aud.get("verdict")
        lines.append(
            f"| {r['card_id']} | {r['round_no']} | {STREAM_CN.get(r['stream'], r['stream'])} | {r['target_name']} | "
            f"`{cond}` | {c['direction']}/{c['horizon']}日 | {_fmt(st['is'].get('signed_edge_pct'))} | "
            f"{_fmt(st['oos'].get('signed_edge_pct'))} | {st['oos'].get('n_episodes', '—')} | "
            f"{_fmt(st['oos'].get('boot_p_one_sided'), 4)} | {_fmt(st.get('bh_fdr_q_oos'))} | "
            f"{_fmt(st.get('bh_fdr_q_all_oos'), 4)} | {_ENGINE_CN.get(st.get('engine_assessment'), st.get('engine_assessment') or '—')} | "
            f"{aud.get('verdict_cn') or VERDICT_CN.get(verdict, '—')} | [档案](cards/{r['card_id']}.md) |"
        )
    return lines


def write_success_md(cfg: dict, records: list[dict]) -> Path:
    """汇总通过（robust_candidate/conditional）与证据不足（inconclusive）的卡片到 output/success.md（全量重建，幂等）。"""
    out = output_root(cfg)
    passed = sorted(
        (r for r in records if (r.get("auditor") or {}).get("verdict") in ("robust_candidate", "conditional")),
        key=lambda r: r["card_id"],
    )
    inconclusive = [r for r in records if (r.get("auditor") or {}).get("verdict") == "inconclusive"]
    inc_promising = sorted(
        (r for r in inconclusive if r["stats"].get("engine_assessment") == "direction_confirmed_is_oos"),
        key=lambda r: r["card_id"],
    )
    inc_others = sorted(
        (r for r in inconclusive if r["stats"].get("engine_assessment") != "direction_confirmed_is_oos"),
        key=lambda r: r["card_id"],
    )

    lines = [
        "# 通过与证据不足猜想汇总",
        "",
        f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 本文档在每次 `run` / `auto` / `track` / `recompute` 落盘时自动全量重建，无需手工维护。",
        "- 收录范围：**通过** = `robust_candidate`（暂时难以证伪）或 `conditional`（有条件成立）；**证据不足** = `inconclusive`。已证伪（`falsified`）与审计失败的卡片不收录。",
        f"- 当前数量：通过 **{len(passed)}** 张 ｜ 证据不足 **{len(inconclusive)}** 张（其中引擎初判 IS/OOS 方向一致但未过硬门槛 **{len(inc_promising)}** 张）",
        "",
        "---",
        "",
        "## 一、通过（暂时难以证伪 / 有条件成立）",
        "",
    ]
    if not passed:
        lines += ["（暂无）", ""]
    else:
        lines += _success_table(passed) + [""]
        for r in passed:
            c, st = r["card"], r["stats"]
            aud = r.get("auditor") or {}
            bt_o = (st.get("backtest") or {}).get("oos") or {}
            verdict = aud.get("verdict")
            falsify_arg = str(aud.get("falsification_argument") or "").replace("\n", " ")
            change_ev = str(aud.get("what_would_change_verdict") or "").replace("\n", " ")
            lines += [
                f"### {r['card_id']} · {c['title']}",
                "",
                f"- **规则**：{r['target_name']} `{st['condition_text']}`，{c['direction']}，持有 {c['horizon']} 个交易日（{st.get('return_basis', '绝对收益')}）",
                f"- **核心数据**：IS边际 {_fmt(st['is'].get('signed_edge_pct'))}%，OOS边际 {_fmt(st['oos'].get('signed_edge_pct'))}%（独立波段 {st['oos'].get('n_episodes')}，单边 p={_fmt(st['oos'].get('boot_p_one_sided'), 4)}），批内OOS q={_fmt(st.get('bh_fdr_q_oos'))}，累计OOS q={_fmt(st.get('bh_fdr_q_all_oos'), 4)}",
                f"- **OOS非重叠回测**：交易 {bt_o.get('n_trades', '—')} 笔，策略年化 {_fmt(bt_o.get('ann_return_pct'))}%（买入持有 {_fmt(bt_o.get('buy_hold_ann_return_pct'))}%），最大回撤 {_fmt(bt_o.get('max_drawdown_pct'))}%",
                f"- **裁决与置信度**：{aud.get('verdict_cn') or VERDICT_CN.get(verdict, '—')}（置信度 {aud.get('confidence', '-')}）｜ [完整档案](cards/{r['card_id']}.md)",
                f"- **审计员核心意见**：{falsify_arg}",
                f"- **偏差/风险标记**：{'、'.join(aud.get('bias_flags') or []) or '—'}",
                f"- **改变裁决所需证据**：{change_ev}",
                "",
            ]

    lines += [
        "---",
        "",
        "## 二、证据不足（inconclusive）",
        "",
        "### 2.1 IS/OOS 方向一致为正但未通过硬门槛（重点跟踪线索）",
        "",
    ]
    lines += (_success_table(inc_promising) if inc_promising else ["（暂无）"]) + [""]

    lines += [
        "### 2.2 其他证据不足（样本不足、方向边际偏弱或为负、OOS 反转等）",
        "",
    ]
    lines += (_success_table(inc_others) if inc_others else ["（暂无）"]) + [""]

    path = out / "success.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def rewrite_ledger(cfg: dict, records: list[dict]) -> tuple[Path, Path]:
    """用给定完整卡片集合整体重建台账（离线重算后保持跨轮 FDR 与台账一致）。"""
    csv_path, md_path = ledger_paths(cfg)
    df = pd.DataFrame([_record_to_row(r) for r in records], columns=_LEDGER_COLS)
    df = df.sort_values("card_id").reset_index(drop=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(_ledger_md(df), encoding="utf-8")
    write_success_md(cfg, records)
    return csv_path, md_path


def append_ledger_and_journal(cfg: dict, round_no: int, records: list[dict], synthesis: dict | None, meta: dict) -> tuple[Path, Path]:
    csv_path, md_path = ledger_paths(cfg)
    new_df = pd.DataFrame([_record_to_row(r) for r in records], columns=_LEDGER_COLS)
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        # 同一轮次重算时替换该轮旧记录，避免重复行
        old_df = old_df[old_df["round_no"] != round_no]
        for col in _LEDGER_COLS:
            if col not in old_df.columns:
                old_df[col] = None
        df = pd.concat([old_df[_LEDGER_COLS], new_df], ignore_index=True).sort_values("card_id").reset_index(drop=True)
    else:
        df = new_df
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    out = output_root(cfg)
    rdir = out / "rounds" / f"round_{round_no:03d}"
    rdir.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_ledger_md(df), encoding="utf-8")

    # 研究日志：单轮详细日志 + 累计研究日志
    verdict_counts = pd.Series([
        VERDICT_CN.get((r.get("auditor") or {}).get("verdict"), "审计失败") for r in records
    ]).value_counts().to_dict()
    jlines = [
        f"# 第 {round_no} 轮研究日志",
        "",
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 样本外起点：{meta['oos_start']}",
        f"- 行情数据快照：{json.dumps(meta.get('data_manifest', {}), ensure_ascii=False)}",
        f"- 候选卡数：{meta.get('n_proposed', len(records))} → 去重/合规校验后检验 {len(records)} 张",
        f"- 裁决分布：{json.dumps(verdict_counts, ensure_ascii=False)}",
        f"- 子代理总耗时（含并行前累计）：{meta.get('llm_elapsed_sec', '-')} 秒；估算 token 费用：${meta.get('llm_cost_usd', 0):.4f}",
        "",
        "## 轮次综述",
        (synthesis or {}).get("summary", "（综述生成失败或未运行）"),
        "",
        "### 本轮值得继续跟踪的规律候选",
        *[f"- {x}" for x in (synthesis or {}).get("robust_rules", [])],
        "",
        "### 本轮被证伪/不宜再用的直觉",
        *[f"- {x}" for x in (synthesis or {}).get("falsified_rules", [])],
        "",
        "### 下一轮反馈驱动方向",
        *[f"- {x}" for x in (synthesis or {}).get("next_round_directions", [])],
        "",
        "## 逐卡速览",
    ]
    for r in records:
        c, st, aud = r["card"], r["stats"], r.get("auditor") or {}
        jlines.append(
            f"- **{r['card_id']} {c['title']}**（{r['target_name']}，{st['condition_text']}，{c['direction']} {c['horizon']}日）："
            f"IS边际 {st['is']['signed_edge_pct']}%，OOS边际 {st['oos']['signed_edge_pct']}%（OOS独立波段 {st['oos']['n_episodes']}），"
            f"裁决 **{aud.get('verdict_cn', '审计失败')}**。档案：[cards/{r['card_id']}.md](../cards/{r['card_id']}.md)"
        )
    journal_file = out / "journal" / f"round_{round_no:03d}.md"
    journal_file.write_text("\n".join(jlines) + "\n", encoding="utf-8")

    # 累计研究总日志：由各轮日志综述部分重建，天然幂等、不重复
    all_blocks = []
    for jf in sorted((out / "journal").glob("round_*.md")):
        jtxt = jf.read_text(encoding="utf-8").splitlines()
        cut = jtxt.index("## 逐卡速览") if "## 逐卡速览" in jtxt else len(jtxt)
        all_blocks.append("\n".join(jtxt[:cut]))
    all_journal = out / "journal" / "RESEARCH_LOG.md"
    all_journal.write_text(
        "# 研究总日志\n\n（各轮核心结论摘要按时间顺序排列；完整记录见同目录 round_XXX.md）\n\n---\n\n"
        + "\n\n---\n\n".join(all_blocks) + "\n",
        encoding="utf-8",
    )

    (rdir / "synthesis.json").write_text(
        json.dumps({"synthesis": synthesis, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_success_md(cfg, load_all_card_records(cfg))
    return csv_path, journal_file
