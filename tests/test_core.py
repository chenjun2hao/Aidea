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


if __name__ == "__main__":
    unittest.main()
