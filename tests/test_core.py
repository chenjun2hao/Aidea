import unittest

import numpy as np
import pandas as pd

from src.features import build_index_features, eval_condition
from src.llm import extract_json_object
from src.models import HypothesisCardSpec
from src.stats import _bh_qvalues, _nw_tstat_diff, evaluate_card


class CoreTest(unittest.TestCase):
    def setUp(self):
        idx = pd.bdate_range("2015-01-01", periods=1500)
        rng = np.random.default_rng(0)
        close = 3000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
        df = pd.DataFrame({
            "open": close * (1 + rng.normal(0, 0.002, len(idx))),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1e9, 5e9, len(idx)).astype(float),
            "pe_000300": 12.0,
            "pe_H30269": 8.0,
        }, index=idx)
        self.df = df
        self.feat = build_index_features(df)
        self.oos_start = idx[1000]

    def test_features_no_lookahead(self):
        # 改动最后一天价格，不应改变历史特征
        f1 = build_index_features(self.df)
        df2 = self.df.copy()
        df2.loc[df2.index[-1], "close"] *= 1.5
        f2 = build_index_features(df2)
        pd.testing.assert_series_equal(f1["ret_20"].iloc[:-1], f2["ret_20"].iloc[:-1])
        pd.testing.assert_series_equal(f1["rsi_14"].iloc[:-1], f2["rsi_14"].iloc[:-1])

    def test_eval_condition(self):
        s = pd.Series([1.0, 2.0, 3.0])
        self.assertEqual(list(eval_condition(s, ">", 1.5)), [False, True, True])
        self.assertEqual(list(eval_condition(s, "between", [1.5, 3.0])), [False, True, True])

    def test_nw_tstat_detects_shift(self):
        rng = np.random.default_rng(1)
        y = rng.normal(0, 0.01, 800)
        m = np.zeros(800, dtype=bool)
        m[:200] = True
        y[m] += 0.02
        t, p = _nw_tstat_diff(y, m, 20)
        self.assertGreater(t, 2.5)
        self.assertLess(p, 0.05)

    def test_bh_qvalues(self):
        qs = _bh_qvalues([0.01, 0.04, 0.03, None])
        self.assertAlmostEqual(qs[0], 0.03)
        self.assertAlmostEqual(qs[1], 0.04)
        self.assertAlmostEqual(qs[2], 0.04)
        self.assertIsNone(qs[3])

    def test_bootstrap_calibration(self):
        from src.stats import _block_bootstrap_pvalue
        rng = np.random.default_rng(7)
        # 零效应下：正边际的 p 值应较小概率出现，负边际的 p 值应较大
        y = rng.normal(0, 0.01, 2000)
        m = rng.random(2000) < 0.2
        y_pos = y + np.where(m, 0.01, 0.0)
        y_neg = y - np.where(m, 0.01, 0.0)
        self.assertLess(_block_bootstrap_pvalue(y_pos, m, 10, 300, np.random.default_rng(1)), 0.05)
        self.assertGreater(_block_bootstrap_pvalue(y_neg, m, 10, 300, np.random.default_rng(1)), 0.9)

    def test_extract_json(self):
        self.assertEqual(extract_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json_object('前置说明 {"a": "{}"} 后缀'), {"a": "{}"})

    def test_evaluate_card_structure(self):
        card = HypothesisCardSpec(
            title="测试动量卡", hypothesis="20日收益大于2%后未来10日偏多", rationale="测试",
            target_index="000300",
            signal={"feature": "ret_20", "op": ">", "value": 0.02},
            direction="long", horizon=10, falsification_rule="样本外超额<=0",
        )
        cfg = {"round": {"min_samples_full": 5, "min_samples_oos": 3, "bootstrap_reps": 50, "cost_bps": 10, "seed": 42}}
        st = evaluate_card(card, self.df["close"], self.feat, self.oos_start, cfg)
        for key in ("is", "oos", "full", "regimes", "backtest", "engine_assessment"):
            self.assertIn(key, st)
        self.assertIsInstance(st["full"]["signed_edge_pct"], float)

    def test_nonoverlap_backtest_alignment(self):
        from src.stats import _nonoverlap_backtest
        # 构造前 500 天平稳，仅第 10~20 天有一波已知上涨
        idx = pd.bdate_range("2018-01-01", periods=100)
        close = pd.Series(100.0, index=idx)
        close.iloc[11:15] = [110, 121, 133.1, 146.41]
        mask = pd.Series(False, index=idx)
        mask.iloc[10] = True
        bt = _nonoverlap_backtest(close, mask, horizon=4, cost_bps=0, oos_start=idx[90])
        # 信号在第10日收盘确认，应赚第11~14日涨幅（1.4641倍），不赚第10日当天
        self.assertAlmostEqual(bt["full"]["avg_trade_ret_pct"], 46.41, places=1)
        self.assertAlmostEqual(bt["full"]["exposure_pct"], 4.0, places=1)
        self.assertIn("avg_trade_excess_vs_random_pct", bt["full"])

    def test_trading_calendar_month_features(self):
        f = self.feat
        s = pd.Series(f["tdays_to_month_end"].values, index=self.df.index)
        # 每月最后一个交易日 tdays_to_month_end 应为 0
        month_ends = s.groupby(s.index.to_period("M")).last()
        self.assertTrue((month_ends == 0).all())
        first_days = f["tdays_from_month_start"].groupby(f.index.to_period("M")).first()
        self.assertTrue((first_days == 0).all())

    def test_relative_benchmark_basis(self):
        card = HypothesisCardSpec(
            title="相对修复测试", hypothesis="相对基准未来收益更高", rationale="测试",
            target_index="H30269", benchmark_index="399006",
            signal={"feature": "ret_20", "op": ">", "value": 0.0},
            direction="long", horizon=20, falsification_rule="OOS超额<=0",
        )
        cfg = {"round": {"min_samples_full": 5, "min_samples_oos": 3, "bootstrap_reps": 30, "cost_bps": 10, "seed": 42}}
        st = evaluate_card(card, self.df["close"], self.feat, self.oos_start, cfg, bench_close=self.df["close"] * 1.05)
        self.assertIn("399006", st["return_basis"])
        self.assertIn("oos_halves", st)


    def test_pe_percentile_nan_handling(self):
        pe = pd.Series([10.0] * 100 + [20.0] + [np.nan] + [5.0], index=self.df.index[:103])
        df = self.df.iloc[:103].copy()
        df["pe_ttm"] = pe
        f = build_index_features(df)
        # 当日 PE 为 NaN 时，分位必须为 NaN（不能是 0.0）
        self.assertTrue(np.isnan(f["pe_pctile_250"].iloc[101]))
        # 分母只含非 NaN 值：iloc[102] 为 5.0，窗口内共 102 个有效值(101个历史值+当日)，分位应为 1/102
        self.assertAlmostEqual(f["pe_pctile_250"].iloc[102], 1.0 / 102.0, places=6)
        self.assertTrue(np.isfinite(f["pe_pctile_250"].iloc[102]))

    def test_nonoverlap_episodes_merging(self):
        from src.stats import _segment_metrics
        idx = pd.bdate_range("2020-01-01", periods=100)
        fwd = pd.Series(0.01, index=idx)
        mask = pd.Series(False, index=idx)
        # 波段起点：0, 3(与0相距3<horizon=10，应合并), 12(与0相距12>=10，保留), 15(与12相距3<10，合并), 25(相距13，保留)
        for pos in (0, 3, 12, 15, 25):
            mask.iloc[pos] = True
        m = _segment_metrics(fwd, mask, "long", horizon=10, reps=10, rng=np.random.default_rng(0))
        self.assertEqual(m["n_consecutive_runs"], 5)
        self.assertEqual(m["n_episodes"], 3)

    def test_guardrails_both_directions(self):
        from src.validation import enforce_verdict_guardrails
        base_st = {
            "engine_assessment": "insufficient_sample",
            "is": {"signed_edge_pct": 1.0},
            "oos": {"n_episodes": 20, "signed_edge_pct": 2.0, "boot_p_one_sided": 0.01},
            "bh_fdr_q_oos": 0.05,
        }
        v, _ = enforce_verdict_guardrails(base_st, "falsified")
        self.assertEqual(v, "inconclusive")
        v, _ = enforce_verdict_guardrails(base_st, "conditional")
        self.assertEqual(v, "inconclusive")

        ok_st = {
            "engine_assessment": "direction_confirmed_is_oos",
            "is": {"signed_edge_pct": 1.0},
            "oos": {"n_episodes": 18, "signed_edge_pct": 2.0, "boot_p_one_sided": 0.01},
            "bh_fdr_q_oos": 0.05,
        }
        self.assertEqual(enforce_verdict_guardrails(ok_st, "robust_candidate")[0], "robust_candidate")
        few_ep = {**ok_st, "oos": {**ok_st["oos"], "n_episodes": 14}}
        self.assertEqual(enforce_verdict_guardrails(few_ep, "robust_candidate")[0], "inconclusive")
        high_p = {**ok_st, "oos": {**ok_st["oos"], "boot_p_one_sided": 0.12}}
        self.assertEqual(enforce_verdict_guardrails(high_p, "conditional")[0], "inconclusive")

    def test_cross_round_dedup(self):
        from src.validation import existing_spec_keys, spec_key, validate_cards
        card = HypothesisCardSpec(
            title="去重测试", hypothesis="测试", rationale="测试", target_index="000300",
            signal={"feature": "ret_20", "op": ">", "value": 0.02},
            direction="long", horizon=10, falsification_rule="OOS<=0",
        )
        valid, dropped = validate_cards(
            [card], {"000300": self.feat}, self.oos_start,
            existing_keys={spec_key(card)},
        )
        self.assertEqual(valid, [])
        self.assertTrue(any("跨轮去重" in d for d in dropped))

    def test_write_success_md(self):
        import tempfile
        from pathlib import Path
        from src.ledger import write_success_md

        def make_rec(cid, verdict, verdict_cn):
            return {
                "card_id": cid, "round_no": 1, "stream": "independent", "target_name": "沪深300",
                "card": {"title": f"测试{cid}", "target_index": "000300", "direction": "long", "horizon": 10},
                "stats": {
                    "condition_text": "ret_20 > 0.02",
                    "is": {"signed_edge_pct": 1.2},
                    "oos": {"signed_edge_pct": 0.8, "n_episodes": 20, "boot_p_one_sided": 0.03},
                    "bh_fdr_q_oos": 0.05, "bh_fdr_q_all_oos": 0.1,
                },
                "auditor": {"verdict": verdict, "verdict_cn": verdict_cn},
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {"output_dir": tmp}}
            path = write_success_md(cfg, [
                make_rec("HC-0001", "robust_candidate", "暂时难以证伪"),
                make_rec("HC-0002", "conditional", "有条件成立"),
                make_rec("HC-0003", "inconclusive", "证据不足"),
                make_rec("HC-0004", "falsified", "已证伪"),
            ])
            text = Path(path).read_text(encoding="utf-8")
            self.assertIn("HC-0001", text)
            self.assertIn("HC-0002", text)
            self.assertIn("HC-0003", text)
            self.assertNotIn("HC-0004", text)


if __name__ == "__main__":
    unittest.main()
