"""A股指数规律可证伪研究台 CLI 入口。"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import load_config
from src.data import load_market_data
from src.ledger import ledger_paths, load_history_cards
from src.pipeline import recompute_all_cards, run_rounds, run_until_found
from src.track import DEFAULT_TRACK_PARENTS, run_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="A股指数规律可证伪研究台（沪深300 / 创业板指 / 中证红利低波）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_data = sub.add_parser("data", help="拉取并缓存最新行情数据")
    p_data.add_argument("--refresh", action="store_true", help="强制联网刷新")

    p_run = sub.add_parser("run", help="运行一轮或多轮：提出 → 并行检验与审计 → 台账/档案/日志 → 反哺")
    p_run.add_argument("--rounds", type=int, default=1, help="连续运行轮数")
    p_run.add_argument("--refresh", action="store_true", help="运行前强制刷新行情")
    p_run.add_argument("--cards-per-stream", type=int, default=None, help="每个猜想来源流派生成几张卡（覆盖 config.yaml）")
    p_run.add_argument("--streams", type=str, default=None, help="逗号分隔：feedback,independent,foreign_institution,contrarian")

    p_track = sub.add_parser("track", help="定向跟踪指定母卡：生成参数邻域/状态/口径变体并横向评审")
    p_track.add_argument("--parents", type=str, default=",".join(DEFAULT_TRACK_PARENTS), help="逗号分隔的母卡编号，默认 HC-0048,HC-0046,HC-0018")
    p_track.add_argument("--refresh", action="store_true", help="运行前强制刷新行情")

    p_auto = sub.add_parser("auto", help="自动连续运行，直到出现 robust_candidate 或完成轮数 > 40")
    p_auto.add_argument("--max-round", type=int, default=41, help="最后执行的轮号（默认 41，即第 41 轮完成后停止，满足完成轮数 > 40）")
    p_auto.add_argument("--cards-per-stream", type=int, default=None, help="每个猜想来源流派生成几张卡（覆盖 config.yaml）")
    p_auto.add_argument("--streams", type=str, default=None, help="逗号分隔来源流")

    p_recompute = sub.add_parser("recompute", help="离线重算全部历史卡统计与硬约束（不调用 LLM）")

    p_list = sub.add_parser("ledger", help="查看当前总台账")

    args = parser.parse_args()
    cfg = load_config()

    if args.cmd == "data":
        _, manifest = load_market_data(cfg, refresh=args.refresh)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.cmd == "run":
        streams = [s.strip() for s in args.streams.split(",") if s.strip()] if args.streams else None
        run_rounds(
            cfg,
            n_rounds=args.rounds,
            refresh=args.refresh,
            cards_per_stream=args.cards_per_stream,
            streams=streams,
        )
    elif args.cmd == "track":
        parent_ids = [s.strip() for s in args.parents.split(",") if s.strip()]
        run_tracking(cfg, parent_ids=parent_ids, refresh=args.refresh)
    elif args.cmd == "auto":
        streams = [s.strip() for s in args.streams.split(",") if s.strip()] if args.streams else None
        run_until_found(cfg, max_round=args.max_round, cards_per_stream=args.cards_per_stream, streams=streams)
    elif args.cmd == "recompute":
        print(json.dumps(recompute_all_cards(cfg), ensure_ascii=False, indent=2))
    elif args.cmd == "ledger":
        csv_path, md_path = ledger_paths(cfg)
        history = load_history_cards(cfg)
        print(f"累计已检验卡片：{len(history)} 张")
        print(f"CSV 台账：{csv_path}\nMarkdown 台账：{md_path}")
        if history:
            df = pd.DataFrame(history)
            cols = ["card_id", "target_name", "condition", "direction", "horizon", "oos_edge_pct", "verdict_cn"]
            print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
