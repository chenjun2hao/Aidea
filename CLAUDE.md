# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

可证伪的 A 股指数规律研究系统（标的：`000300` 沪深300、`399006` 创业板指、`H30269` 中证红利低波）。LLM 只负责提出结构化“猜想卡”和文字评审，所有统计检验、回测、样本门槛和多重检验校正都由 Python 确定性引擎完成。详见 `readme.md`（小写文件名）。

## Commands

Requires Python 3.10+, dependencies in `requirements.txt`, and a working headless `claude` CLI on PATH (the pipeline shells out to it).

```bash
# Unit tests (no network or LLM calls)
python3 -m unittest discover -s tests -v
python3 -m unittest tests.test_core.CoreTest.test_nonoverlap_backtest_alignment

# Fetch/cache market data (--refresh forces network fetch; otherwise reuses data/processed)
python3 main.py data --refresh

# Run research rounds (mutates git-tracked output/ files and state)
python3 main.py run --rounds 1
python3 main.py run --rounds 1 --streams foreign_institution,contrarian --cards-per-stream 2

# Offline recompute of existing cards (no LLM calls)
python3 main.py recompute

# Auto-run until a robust_candidate is found or max round is completed
python3 main.py auto --max-round 41

# Targeted neighborhood/variant tracking of parent cards
python3 main.py track --parents HC-0048,HC-0046

# Print ledger summary
python3 main.py ledger
```

## Architecture

- **Round loop** (`src/pipeline.py:run_rounds`, driven by `main.py`):
  1. Four parallel proposer streams: `feedback` (reads `output/state/latest_feedback.json` from prior round), `independent` (explicitly ignores prior ideas, only dedups), `foreign_institution` (foreign literature mapped positively), `contrarian` (foreign literature reversed). Prompts include IS-only feature quantiles (`catalog_prompt_text` in `src/features.py`).
  2. Shared validation in `src/validation.py` (`validate_cards`, `spec_key`) is used by both `pipeline` and `track`: it drops unknown features, invalid `between` thresholds, insufficient IS feature history (<100 rows), invalid `benchmark_index`, duplicate in-batch specs, and exact cross-round spec duplicates (`existing_spec_keys`). Cards only use features in `FEATURE_META` (`src/features.py`) plus optional single filter condition — LLMs never write backtest code.
  3. `src/stats.py:evaluate_card` computes forward returns `(t, t+horizon]` from close at signal day `t` (or relative wealth ratio `target/benchmark` when `benchmark_index` is set and `bench_close` is passed), IS/OOS/full metrics (`oos_start_date` in `config.yaml`, default `2021-01-01`), Newey-West t-stats, null-centered moving-block bootstrap p-values, `n_episodes` (non-overlapping independent episodes: consecutive runs merge and runs closer than `horizon` days to the last kept episode also merge; raw runs kept in `n_consecutive_runs`), OOS halves, yearly/regime breakdowns, and non-overlapping backtests vs random timing. `attach_multiple_testing(records, all_records=...)` computes batch BH-FDR (`bh_fdr_q_round`, `bh_fdr_q_oos`) and cumulative cross-round OOS BH-FDR (`bh_fdr_q_all_oos`).
  4. Per card, two independent parallel subagents (`Researcher` and `Auditor`) review the stats JSON and return Pydantic-validated outputs (`src/models.py`). Verdicts: `robust_candidate` / `conditional` / `inconclusive` / `falsified`. **Hard guardrails** (`src/validation.py:enforce_verdict_guardrails`, applied to both `pipeline` and `track`): when `engine_assessment == "insufficient_sample"` (checks both signal days and non-overlapping episodes vs `min_samples_*`/`min_episodes_*` in `config.yaml`), neither `robust_candidate`/`conditional` NOR `falsified` is allowed (downgraded to `inconclusive`). Positive verdicts additionally require OOS `n_episodes >= min_oos_episodes_verdict` (15), OOS edge > 0, OOS p < 0.10, and for `robust_candidate` IS edge > 0 and batch OOS FDR q <= 0.2.
  5. `_synthesize_round` builds round synthesis; `src/ledger.py` writes/appends ledger, card markdown, journals, raw JSON, and `output/state/latest_feedback.json` (consumed by next round's `feedback` stream).

- **LLM subprocess sandbox** (`src/llm.py`): calls `claude -p --output-format json --tools "" --no-session-persistence --bare` with tool access disabled and Pydantic schema in prompt, retrying on parse/validation failure. Strips `CLAUDECODE` / session env vars so nested calls work inside Claude Code. Concurrency is nested: outer card pool uses `max_workers // 2`, inner researcher/auditor pool uses 2 each.

- **Data & features** (`src/data.py`, `src/features.py`): Sina daily bars via akshare; CSI official data for `H30269` and PE (`pe_ttm`), filtered to the CSI 300 trading calendar to drop non-trading-day placeholder rows. Cross-index features in `build_feature_panel` reindex other indices onto target dates. Indices are price-only (no dividend reinvestment — important for `H30269` interpretation). Signals and PE percentiles use only data up to day `t` (enforced by `test_features_no_lookahead`).

- **State & tracked artifacts**: `data/processed/`, `data/raw/`, and `output/` are committed to git. `output/ledger.csv` determines next `HC-XXXX` ID; `output/state/round_counter.json` determines next round number. Running `main.py run` creates real commits' worth of dirty working-tree changes and costs LLM tokens/time — do not run rounds casually when only testing code changes (use unit tests instead).
