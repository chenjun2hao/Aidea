"""台账（ledger）、逐卡档案（cards/）、研究日志（journal/）与跨轮记忆读写。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import ROOT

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

    md = f"""# {card_id} · {card['title']}

- **轮次**：第 {rec['round_no']} 轮
- **来源流**：{STREAM_CN.get(rec['stream'], rec['stream'])}
- **目标指数**：{rec['target_name']}（{card['target_index']}）
- **方向定义**：{'long（预期信号后跑赢无条件均值）' if card['direction'] == 'long' else 'avoid（预期信号后跑输无条件均值 / 避险或反指）'}
- **观察窗口**：未来 {card['horizon']} 个交易日（t 日收盘确认信号）
- **触发条件**：`{st['condition_text']}`
- **来源依据 / 参考机构**：{card.get('source_ref') or '—'}
- **证伪规则（提出时预注册）**：{card['falsification_rule']}

## 猜想陈述与逻辑
- **可证伪陈述**：{card['hypothesis']}
- **机制解释**：{card['rationale']}

## 核心统计结果（超额 = 信号触发均值 - 无条件均值；方向边际 signed_edge 正数=支持猜想）

| 区间 | 信号日数 | 独立波段数 | 覆盖率 | 条件组均值 | 无条件均值 | 超额 | 方向边际 | 方向胜率 | NW t | Bootstrap p(单边) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{seg_row('样本内 IS（<样本外起点）', st['is'])}
{seg_row('样本外 OOS', st['oos'])}
{seg_row('全样本', st['full'])}

- **引擎初判**：`{st['engine_assessment']}`
- **本轮多重检验校正后 BH-FDR q 值（全样本）**：{st.get('bh_fdr_q_round')}
- **年度方向边际为正年份占比**：{st['positive_years_ratio']}

## 分段稳健性（方向边际 %）

| 市场分段 | 信号日数 | 独立波段数 | 条件均值收益 | 方向边际 |
|---|---:|---:|---:|---:|
{chr(10).join(regime_lines)}

## 分年度表现

| 年份 | 信号日数 | 条件组收益 | 无条件收益 | 方向边际 |
|---|---:|---:|---:|---:|
{chr(10).join(yr_lines) if yr_lines else '| - | - | - | - | - |'}

## 非重叠事件回测（信号收盘入场持有到期，扣除双边成本）

| 区间 | 交易笔数 | 持仓时间占比 | 策略年化 | 买入持有年化 | 年化超额 | 最大回撤 | 买入持有最大回撤 | 单笔均收益 | 交易胜率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全样本 | {bt_f.get('n_trades', 0)} | {bt_f.get('exposure_pct', '-')} | {bt_f.get('ann_return_pct', '-')}% | {bt_f.get('buy_hold_ann_return_pct', '-')}% | {bt_f.get('excess_ann_vs_bh_pct', '-')} | {bt_f.get('max_drawdown_pct', '-')}% | {bt_f.get('buy_hold_max_drawdown_pct', '-')}% | {bt_f.get('avg_trade_ret_pct', '-')}% | {bt_f.get('trade_win_rate_pct', '-')}% |
| 样本外 | {bt_o.get('n_trades', 0)} | {bt_o.get('exposure_pct', '-')} | {bt_o.get('ann_return_pct', '-')} | {bt_o.get('buy_hold_ann_return_pct', '-')}% | {bt_o.get('excess_ann_vs_bh_pct', '-')} | {bt_o.get('max_drawdown_pct', '-')}% | {bt_o.get('buy_hold_max_drawdown_pct', '-')}% | {bt_o.get('avg_trade_ret_pct', '-')}% | {bt_o.get('trade_win_rate_pct', '-')}% |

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


def append_ledger_and_journal(cfg: dict, round_no: int, records: list[dict], synthesis: dict | None, meta: dict) -> tuple[Path, Path]:
    csv_path, md_path = ledger_paths(cfg)
    rows = []
    for r in records:
        c, st, aud = r["card"], r["stats"], r.get("auditor") or {}
        rows.append({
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
            "engine_assessment": st["engine_assessment"],
            "verdict": aud.get("verdict", "error"),
            "verdict_cn": aud.get("verdict_cn", "审计失败"),
            "confidence": aud.get("confidence"),
            "source_ref": c.get("source_ref", ""),
            "archive": f"cards/{r['card_id']}.md",
        })
    new_df = pd.DataFrame(rows)
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    out = output_root(cfg)
    rdir = out / "rounds" / f"round_{round_no:03d}"
    rdir.mkdir(parents=True, exist_ok=True)

    def build_md(rows_df: pd.DataFrame) -> str:
        lines = [
            "# 猜想卡总台账",
            "",
            "说明：`方向边际` 为按猜想方向调整后的超额收益（正数 = 支持猜想）；OOS 为样本外区间。",
            "",
            "| 卡号 | 轮次 | 来源 | 指数 | 条件 | 方向/窗口 | 样本内边际% | 样本外边际% | 样本外独立波段 | FDR q | 审计裁决 |",
            "|---|---:|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for _, r in rows_df.iterrows():
            cond = str(r["condition"]).replace("|", "\\|")
            lines.append(
                f"| {r['card_id']} | {r['round_no']} | {STREAM_CN.get(r['stream'], r['stream'])} | "
                f"{r['target_name']} | `{cond}` | {r['direction']}/{r['horizon']}日 | "
                f"{r['is_edge_pct']} | {_fmt(r['oos_edge_pct'])} | {r['oos_episodes']} | {r['full_q_fdr']} | "
                f"[{r['verdict_cn']}]({r['archive']}) |"
            )
        return "\n".join(lines) + "\n"

    md_path.write_text(build_md(df), encoding="utf-8")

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

    all_journal = out / "journal" / "RESEARCH_LOG.md"
    prev = all_journal.read_text(encoding="utf-8") if all_journal.exists() else "# 研究总日志\n\n（各轮核心结论摘要按时间顺序追加；完整记录见同目录 round_XXX.md）\n"
    # 写入综述部分（到“逐卡速览”之前）
    cutoff = jlines.index("## 逐卡速览") if "## 逐卡速览" in jlines else len(jlines)
    block = "\n\n---\n\n" + "\n".join(jlines[:cutoff])
    all_journal.write_text(prev + block, encoding="utf-8")

    (rdir / "synthesis.json").write_text(
        json.dumps({"synthesis": synthesis, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return csv_path, journal_file
