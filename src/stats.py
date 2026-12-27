"""确定性统计检验引擎：所有假设检验规则在此统一实现，避免各子代理各自写代码导致口径漂移。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .features import eval_condition, format_condition


def _nw_tstat_diff(x: np.ndarray, mask: np.ndarray, maxlags: int) -> tuple[float, float]:
    """检验条件组均值与非条件组均值之差（OLS: y ~ 1 + mask，Newey-West HAC 标准误）。"""
    ok = np.isfinite(x)
    y = x[ok]
    d = mask[ok].astype(float)
    n = len(y)
    if n < 10 or d.sum() < 3 or (1 - d).sum() < 3:
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(n), d])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta
    xu = X * u[:, None]
    S = xu.T @ xu
    L = min(maxlags, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        G = xu[lag:].T @ xu[:-lag]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = float(np.sqrt(max(cov[1, 1], 0.0)))
    if se <= 1e-12:
        return float("nan"), float("nan")
    t = beta[1] / se
    p = 2.0 * sps.t.sf(abs(t), df=max(n - 2, 1))
    return float(t), float(p)


def _block_bootstrap_pvalue(y_raw: np.ndarray, m_raw: np.ndarray, horizon: int, reps: int, rng: np.random.Generator) -> float:
    """移动块自助法单边 p 值。

    先将信号组收益平移至无条件均值以构造零假设分布（H0: 条件均值 - 无条件均值 = 0），
    再对 (y_null, mask) 成对做时间块重采样，统计 P(T* >= T_obs)，同时保留波动聚集与信号聚集。
    传入的 y_raw 需已完成方向符号调整（正数 = 符合猜想方向）。
    """
    ok = np.isfinite(y_raw)
    y = y_raw[ok]
    m = m_raw[ok]
    n = len(y)
    if m.sum() < 5 or (1 - m).sum() < 5:
        return float("nan")
    obs = float(y[m].mean() - y.mean())
    y_null = y - m.astype(float) * obs
    block = max(int(horizon), 5)
    n_blocks = int(np.ceil(n / block))
    count = 0
    valid = 0
    for _ in range(reps):
        starts = rng.integers(0, max(n - block + 1, 1), size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        ys, ms = y_null[idx], m[idx]
        if ms.sum() >= 3:
            valid += 1
            if (ys[ms].mean() - ys.mean()) >= obs - 1e-12:
                count += 1
    return float((count + 1) / (valid + 1)) if valid > 0 else float("nan")


def _segment_metrics(fwd: pd.Series, mask: pd.Series, direction: str, horizon: int, reps: int, rng: np.random.Generator) -> dict:
    sgn = 1.0 if direction == "long" else -1.0
    y = fwd.values
    m = mask.values
    valid = np.isfinite(y)
    yv, mv = y[valid], m[valid]
    n_days = int(mv.sum())

    # 连续触发的独立波段数（防止把一次持续半年的行情算作上百个独立样本）
    m_idx = pd.Series(m, index=fwd.index).fillna(False)
    starts = m_idx & (~m_idx.shift(1, fill_value=False))
    n_episodes = int(starts.sum())
    ep_entry_dates = fwd.index[starts.values]
    ep_rets = fwd.reindex(ep_entry_dates).dropna().values

    mean_cond = float(np.mean(yv[mv])) if n_days else float("nan")
    mean_uncond = float(np.mean(yv)) if len(yv) else float("nan")
    mean_non = float(np.mean(yv[~mv])) if (~mv).sum() else float("nan")
    med_cond = float(np.median(yv[mv])) if n_days else float("nan")
    win_rate = float(np.mean((yv[mv] > 0) if direction == "long" else (yv[mv] < 0))) if n_days else float("nan")

    t_stat, p_two = _nw_tstat_diff(y, m, maxlags=max(horizon, 5))
    # 单边 bootstrap：方向调整后的超额 > 0 的 p 值
    boot_p = _block_bootstrap_pvalue(sgn * y, m, horizon, reps, rng)

    ep_mean_signed = float(np.mean(sgn * ep_rets)) if len(ep_rets) else float("nan")
    ep_t_signed = float(sps.ttest_1samp(sgn * ep_rets, 0.0).statistic) if len(ep_rets) >= 5 else float("nan")

    return {
        "n_signal_days": n_days,
        "n_episodes": n_episodes,
        "n_total_days": int(valid.sum()),
        "coverage_pct": round(100.0 * n_days / max(len(yv), 1), 2),
        "mean_ret_cond_pct": round(100 * mean_cond, 3) if np.isfinite(mean_cond) else None,
        "mean_ret_uncond_pct": round(100 * mean_uncond, 3) if np.isfinite(mean_uncond) else None,
        "mean_ret_noncond_pct": round(100 * mean_non, 3) if np.isfinite(mean_non) else None,
        "excess_vs_uncond_pct": round(100 * (mean_cond - mean_uncond), 3) if np.isfinite(mean_cond) else None,
        "signed_edge_pct": round(100 * sgn * (mean_cond - mean_uncond), 3) if np.isfinite(mean_cond) else None,
        "median_ret_cond_pct": round(100 * med_cond, 3) if np.isfinite(med_cond) else None,
        "direction_win_rate_pct": round(100 * win_rate, 2) if np.isfinite(win_rate) else None,
        "nw_tstat": round(t_stat, 3) if np.isfinite(t_stat) else None,
        "nw_tstat_signed": round(sgn * t_stat, 3) if np.isfinite(t_stat) else None,
        "nw_p_two_sided": round(p_two, 4) if np.isfinite(p_two) else None,
        "boot_p_one_sided": round(boot_p, 4) if np.isfinite(boot_p) else None,
        "episode_start_mean_ret_signed_pct": round(100 * ep_mean_signed, 3) if np.isfinite(ep_mean_signed) else None,
        "episode_start_t_signed": round(ep_t_signed, 3) if np.isfinite(ep_t_signed) else None,
    }


def _nonoverlap_backtest(close: pd.Series, mask: pd.Series, horizon: int, cost_bps: float, oos_start: pd.Timestamp) -> dict:
    """非重叠事件策略回测：空仓且信号触发时以当日收盘入场，持有 horizon 日后收盘出场，扣除双边成本。
    对照基准为同区间买入持有，以及等暴露时间占比的随机/被动基准说明。
    """
    rets = close.pct_change().fillna(0.0)
    # hold[i] = 1 表示第 i-1 日收盘持仓进入第 i 日（赚取第 i 日 close-to-close 收益）
    hold = pd.Series(0.0, index=close.index)
    i = 0
    n = len(close)
    m = mask.fillna(False).values
    trades = []
    cost = cost_bps / 10000.0
    while i < n - horizon:
        if m[i] and (i == 0 or hold.iloc[i] == 0):
            end = min(i + horizon, n - 1)
            hold.iloc[i + 1 : end + 1] = 1.0
            r = close.iloc[end] / close.iloc[i] - 1.0 - cost
            trades.append((close.index[i], close.index[end], float(r)))
            i = end
        else:
            i += 1

    def summarize(sub_pos, sub_rets, sub_trades, label):
        if sub_trades.empty:
            return {"label": label, "n_trades": 0}
        exposure = float(sub_pos.mean())
        strat_eq = (1 + sub_pos * sub_rets - sub_pos.diff().abs().fillna(sub_pos) * (cost / 2.0)).cumprod()
        bh_eq = (1 + sub_rets).cumprod()
        days = max((sub_pos.index[-1] - sub_pos.index[0]).days, 1)
        years = days / 365.25
        ann_strat = float(strat_eq.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
        ann_bh = float(bh_eq.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
        daily_s = sub_pos * sub_rets
        sharpe = float(daily_s.mean() / daily_s.std() * np.sqrt(252)) if daily_s.std() > 0 else float("nan")
        max_dd = float((strat_eq / strat_eq.cummax() - 1).min())
        bh_dd = float((bh_eq / bh_eq.cummax() - 1).min())
        return {
            "label": label,
            "n_trades": int(len(sub_trades)),
            "exposure_pct": round(100 * exposure, 2),
            "ann_return_pct": round(100 * ann_strat, 2),
            "buy_hold_ann_return_pct": round(100 * ann_bh, 2),
            "excess_ann_vs_bh_pct": round(100 * (ann_strat - ann_bh), 2),
            "sharpe_exposure_adjusted": round(sharpe / np.sqrt(max(exposure, 0.01)), 3),
            "max_drawdown_pct": round(100 * max_dd, 2),
            "buy_hold_max_drawdown_pct": round(100 * bh_dd, 2),
            "avg_trade_ret_pct": round(100 * float(sub_trades["ret"].mean()), 3),
            "trade_win_rate_pct": round(100 * float((sub_trades["ret"] > 0).mean()), 2),
        }

    tr_df = pd.DataFrame(trades, columns=["entry", "exit", "ret"])
    full = summarize(hold, rets, tr_df, "full")
    oos_mask = hold.index >= oos_start
    oos_tr = tr_df[tr_df["entry"] >= oos_start] if not tr_df.empty else tr_df
    oos = summarize(hold.loc[oos_mask], rets.loc[oos_mask], oos_tr, "oos")
    return {"full": full, "oos": oos}


def _bh_qvalues(pvals: list[float | None]) -> list[float | None]:
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    if not valid:
        return out
    valid.sort(key=lambda t: t[1])
    m = len(valid)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx, p = valid[rank - 1]
        q = min(prev, p * m / rank)
        prev = q
        out[idx] = round(float(q), 4)
    return out


def evaluate_card(card, close: pd.Series, feat: pd.DataFrame, oos_start: pd.Timestamp, cfg: dict, seed_offset: int = 0) -> dict:
    rcfg = cfg["round"]
    horizon = int(card.horizon)
    # t 日收盘确认信号，收益区间 (t, t+horizon]
    fwd = close.shift(-horizon) / close - 1.0
    cond = eval_condition(feat[card.signal.feature], card.signal.op, card.signal.value)
    cond_str = format_condition(card.signal.feature, card.signal.op, card.signal.value)
    if card.filter_feature:
        fcond = eval_condition(feat[card.filter_feature], card.filter_op, card.filter_value)
        cond = cond & fcond
        cond_str += f" 且 {format_condition(card.filter_feature, card.filter_op, card.filter_value)}"

    rng = np.random.default_rng(int(rcfg.get("seed", 42)) + seed_offset)
    reps = int(rcfg.get("bootstrap_reps", 400))

    full_m = _segment_metrics(fwd, cond, card.direction, horizon, reps, rng)
    is_m = _segment_metrics(fwd.loc[fwd.index < oos_start], cond.loc[cond.index < oos_start], card.direction, horizon, reps, rng)
    oos_m = _segment_metrics(fwd.loc[fwd.index >= oos_start], cond.loc[cond.index >= oos_start], card.direction, horizon, reps, rng)

    # 年度分解（方向调整后的超额收益，正数=支持猜想方向）
    sgn = 1.0 if card.direction == "long" else -1.0
    yearly = []
    df_y = pd.DataFrame({"fwd": fwd, "cond": cond}).dropna(subset=["fwd"])
    for yr, g in df_y.groupby(df_y.index.year):
        if g["cond"].sum() >= 3:
            edge = float(g.loc[g["cond"], "fwd"].mean() - g["fwd"].mean())
            yearly.append({
                "year": int(yr),
                "n_days": int(g["cond"].sum()),
                "cond_ret_pct": round(100 * float(g.loc[g["cond"], "fwd"].mean()), 2),
                "uncond_ret_pct": round(100 * float(g["fwd"].mean()), 2),
                "signed_edge_pct": round(100 * sgn * edge, 2),
            })
    pos_years = sum(1 for r in yearly if r["signed_edge_pct"] > 0)

    # 波动状态分段（固定阈值，避免分位数前视）
    vol = feat["vol_20"]
    regimes = {}
    for label, rmask in [
        ("低波动(vol_20<18%)", vol < 0.18),
        ("中波动(18%~30%)", (vol >= 0.18) & (vol < 0.30)),
        ("高波动(vol_20>=30%)", vol >= 0.30),
        ("牛市趋势(close>MA200)", feat["close_ma200"] > 0),
        ("熊市/弱势(close<=MA200)", feat["close_ma200"] <= 0),
    ]:
        sub = cond & rmask.fillna(False)
        m = _segment_metrics(fwd, sub, card.direction, horizon, max(100, reps // 2), rng)
        regimes[label] = {
            "n_signal_days": m["n_signal_days"],
            "n_episodes": m["n_episodes"],
            "mean_ret_cond_pct": m["mean_ret_cond_pct"],
            "excess_vs_uncond_pct": m["excess_vs_uncond_pct"],
            "signed_edge_pct": m["signed_edge_pct"],
        }

    bt = _nonoverlap_backtest(close, cond, horizon, float(rcfg.get("cost_bps", 10)), oos_start)

    min_full = int(rcfg.get("min_samples_full", 25))
    min_oos = int(rcfg.get("min_samples_oos", 12))
    if full_m["n_signal_days"] < min_full or oos_m["n_signal_days"] < min_oos:
        engine_assessment = "insufficient_sample"
    elif (is_m["signed_edge_pct"] or 0) > 0 and (oos_m["signed_edge_pct"] or 0) > 0:
        engine_assessment = "direction_confirmed_is_oos"
    elif (oos_m["signed_edge_pct"] or 0) < 0 and (is_m["signed_edge_pct"] or 0) > 0:
        engine_assessment = "oos_reversed"
    else:
        engine_assessment = "weak_or_negative"

    return {
        "condition_text": cond_str,
        "is": is_m,
        "oos": oos_m,
        "full": full_m,
        "positive_years_ratio": f"{pos_years}/{len(yearly)}",
        "yearly": yearly,
        "regimes": regimes,
        "backtest": bt,
        "engine_assessment": engine_assessment,
    }


def attach_multiple_testing(records: list[dict]) -> None:
    pvals = [r["stats"]["full"].get("boot_p_one_sided") for r in records]
    qs = _bh_qvalues(pvals)
    for r, q in zip(records, qs):
        r["stats"]["bh_fdr_q_round"] = q
