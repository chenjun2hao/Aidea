"""预注册特征库：所有特征仅使用 t 日收盘及以前的数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_META: dict[str, tuple[str, str]] = {
    "ret_1": ("1日收益率（小数，0.01=1%）", "ratio"),
    "ret_3": ("3日收益率", "ratio"),
    "ret_5": ("5日收益率", "ratio"),
    "ret_20": ("20日动量/收益率", "ratio"),
    "ret_60": ("60日动量/收益率", "ratio"),
    "ret_120": ("120日动量/收益率", "ratio"),
    "overnight_5": ("近5日隔夜收益率之和（今开/昨收-1）", "ratio"),
    "intraday_5": ("近5日日内收益率之和（收/开-1）", "ratio"),
    "close_ma5": ("收盘价/5日均线-1", "ratio"),
    "close_ma20": ("收盘价/20日均线-1", "ratio"),
    "close_ma60": ("收盘价/60日均线-1", "ratio"),
    "close_ma200": ("收盘价/200日均线-1", "ratio"),
    "ma_5_20": ("5日均线/20日均线-1", "ratio"),
    "ma_20_60": ("20日均线/60日均线-1", "ratio"),
    "pos_20": ("收盘价在近20日最高最低区间位置(0~1)", "level"),
    "pos_60": ("收盘价在近60日最高最低区间位置(0~1)", "level"),
    "pos_250": ("收盘价在近250日最高最低区间位置(0~1)", "level"),
    "rsi_14": ("14日RSI(0~100)", "level"),
    "drawdown_60": ("距近60日最高收盘回撤(<=0)", "ratio"),
    "drawdown_250": ("距近250日最高收盘回撤(<=0)", "ratio"),
    "vol_20": ("20日年化波动率（0.20=20%）", "ratio"),
    "vol_60": ("60日年化波动率", "ratio"),
    "vol_ratio_20_60": ("20日波动率/60日波动率", "level"),
    "downside_vol_20": ("20日下行年化波动率", "ratio"),
    "atr_14": ("14日ATR/收盘价", "ratio"),
    "volume_ratio_20": ("成交量/20日均量-1", "ratio"),
    "up_down_vol_20": ("20日上涨日均量/下跌日均量", "level"),
    "clv_5": ("近5日平均收盘位置(收-低)/(高-低)，0~1", "level"),
    "crash_count_20": ("近20日单日跌幅<=-3%的天数", "count"),
    "day_of_week": ("星期几：0=周一, 4=周五", "calendar"),
    "days_to_month_end": ("距离本月最后一个自然日天数（0=月末当日，注意含周末）", "calendar"),
    "tdays_to_month_end": ("距离当月最后一个交易日的交易日数（0=月末最后交易日, 1=倒数第2个交易日, 2=倒数第3个）", "calendar"),
    "tdays_from_month_start": ("距离当月第一个交易日的交易日数（0=月初第1个交易日, 1=第2个交易日）", "calendar"),
    "day_of_month": ("自然日日期号1~31", "calendar"),
    "pe_ttm": ("本指数滚动市盈率（仅000300与H30269部分年份可得）", "level"),
    "pe_pctile_250": ("本指数PE在近250个交易日中的历史分位(0~1，无前视)", "level"),
    "ret_5_vol_adj": ("5日收益率除以同期波动率预期幅度（标准化短期冲击）", "ratio"),
    "ma200_slope_20": ("200日均线近20日斜率(MA200/20日前MA200-1)", "ratio"),
    "pe_change_60": ("本指数PE近60日变化率", "ratio"),
    "pe_ratio_300_div": ("沪深300 PE / 红利低波 PE 比值", "level"),
    "hs300_ret_20": ("同日沪深300的20日收益率（跨指数环境变量）", "ratio"),
    "cyb_ret_20": ("同日创业板指的20日收益率（跨指数环境变量）", "ratio"),
    "div_ret_20": ("同日中证红利低波的20日收益率（跨指数环境变量）", "ratio"),
    "cyb_minus_hs300_20": ("创业板指20日收益 - 沪深300 20日收益（成长相对强弱）", "ratio"),
    "div_minus_hs300_20": ("红利低波20日收益 - 沪深300 20日收益（红利相对强弱）", "ratio"),
    "div_minus_cyb_20": ("红利低波20日收益 - 创业板指20日收益（防御/成长风格差）", "ratio"),
    "hs300_close_ma200": ("沪深300收盘价/200日均线-1（大盘趋势环境）", "ratio"),
    "hs300_vol_20": ("沪深300的20日年化波动率（市场风险环境）", "ratio"),
}


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(loss > 0, 100.0).where(gain.notna())


def _range_pos(s: pd.Series, n: int) -> pd.Series:
    lo, hi = s.rolling(n).min(), s.rolling(n).max()
    return (s - lo) / (hi - lo).replace(0, np.nan)


def _rolling_percentile_rank(w: np.ndarray) -> float:
    if not np.isfinite(w[-1]):
        return np.nan
    valid = w[np.isfinite(w)]
    if len(valid) < 60:
        return np.nan
    return float((valid <= w[-1]).mean())


def build_index_features(df: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
    log_ret = np.log(c / c.shift(1))
    ret_1 = c.pct_change()
    ma5, ma20, ma60, ma200 = (c.rolling(n).mean() for n in (5, 20, 60, 200))
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    down_sq = log_ret.where(ret_1 < 0, 0.0) ** 2

    up_mask = ret_1 > 0
    dn_mask = ret_1 < 0
    up_vol = v.where(up_mask).rolling(20, min_periods=5).mean()
    dn_vol = v.where(dn_mask).rolling(20, min_periods=5).mean()
    clv = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    pe = df.get("pe_ttm", pd.Series(np.nan, index=df.index))

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret_1
    out["ret_3"] = c.pct_change(3)
    out["ret_5"] = c.pct_change(5)
    out["ret_20"] = c.pct_change(20)
    out["ret_60"] = c.pct_change(60)
    out["ret_120"] = c.pct_change(120)
    out["overnight_5"] = (o / c.shift(1) - 1).rolling(5).sum()
    out["intraday_5"] = (c / o - 1).rolling(5).sum()
    out["close_ma5"] = c / ma5 - 1
    out["close_ma20"] = c / ma20 - 1
    out["close_ma60"] = c / ma60 - 1
    out["close_ma200"] = c / ma200 - 1
    out["ma_5_20"] = ma5 / ma20 - 1
    out["ma_20_60"] = ma20 / ma60 - 1
    out["pos_20"] = _range_pos(c, 20)
    out["pos_60"] = _range_pos(c, 60)
    out["pos_250"] = _range_pos(c, 250)
    out["rsi_14"] = _rsi(c, 14)
    out["drawdown_60"] = c / c.rolling(60).max() - 1
    out["drawdown_250"] = c / c.rolling(250).max() - 1
    out["vol_20"] = log_ret.rolling(20).std() * np.sqrt(252)
    out["vol_60"] = log_ret.rolling(60).std() * np.sqrt(252)
    out["vol_ratio_20_60"] = out["vol_20"] / out["vol_60"]
    out["downside_vol_20"] = np.sqrt(down_sq.rolling(20).mean() * 252)
    out["atr_14"] = tr.rolling(14).mean() / c
    out["volume_ratio_20"] = v / v.rolling(20).mean() - 1
    out["up_down_vol_20"] = up_vol / dn_vol.replace(0, np.nan)
    out["clv_5"] = clv.rolling(5).mean()
    out["crash_count_20"] = (ret_1 <= -0.03).astype(float).rolling(20).sum()
    out["day_of_week"] = df.index.dayofweek.astype(float)
    month_end = (df.index.to_period("M").end_time.normalize())
    out["days_to_month_end"] = pd.Series((month_end - df.index).days, index=df.index, dtype=float)
    mgrp = df.index.to_period("M")
    out["tdays_from_month_start"] = pd.Series(np.arange(len(df)), index=df.index).groupby(mgrp).cumcount().astype(float)
    out["tdays_to_month_end"] = (
        pd.Series(np.ones(len(df)), index=df.index).groupby(mgrp).transform("size") - 1 - out["tdays_from_month_start"]
    ).astype(float)
    out["day_of_month"] = df.index.day.astype(float)
    out["pe_ttm"] = pe
    # 仅用过去250个交易日滚动窗口计算PE分位，无前视偏差；当日PE缺失时返回NaN，窗口内NaN不计入分母
    out["pe_pctile_250"] = pe.rolling(250, min_periods=60).apply(_rolling_percentile_rank, raw=True)
    out["ret_5_vol_adj"] = out["ret_5"] / (out["vol_20"] * np.sqrt(5 / 252) + 1e-9)
    out["ma200_slope_20"] = ma200 / ma200.shift(20) - 1
    out["pe_change_60"] = pe.pct_change(60, fill_method=None)
    out["pe_ratio_300_div"] = df["pe_000300"] / df["pe_H30269"]
    return out


def build_feature_panel(frames: dict[str, pd.DataFrame], target_code: str) -> pd.DataFrame:
    base = build_index_features(frames[target_code])
    hs = build_index_features(frames["000300"])
    cyb = build_index_features(frames["399006"])
    div = build_index_features(frames["H30269"])
    idx = base.index
    base["hs300_ret_20"] = hs["ret_20"].reindex(idx)
    base["cyb_ret_20"] = cyb["ret_20"].reindex(idx)
    base["div_ret_20"] = div["ret_20"].reindex(idx)
    base["cyb_minus_hs300_20"] = (cyb["ret_20"] - hs["ret_20"]).reindex(idx)
    base["div_minus_hs300_20"] = (div["ret_20"] - hs["ret_20"]).reindex(idx)
    base["div_minus_cyb_20"] = (div["ret_20"] - cyb["ret_20"]).reindex(idx)
    base["hs300_close_ma200"] = hs["close_ma200"].reindex(idx)
    base["hs300_vol_20"] = hs["vol_20"].reindex(idx)
    return base


def catalog_prompt_text(feat_panel: pd.DataFrame, oos_start: pd.Timestamp) -> str:
    is_df = feat_panel.loc[feat_panel.index < oos_start]
    lines = []
    for name, (desc, _) in FEATURE_META.items():
        s = is_df[name].dropna()
        if len(s) == 0:
            lines.append(f"- {name}: {desc} [样本内无数据，禁用]")
            continue
        q = s.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        lines.append(
            f"- {name}: {desc} | 样本内P10/P25/P50/P75/P90="
            f"{q.iloc[0]:.4g}/{q.iloc[1]:.4g}/{q.iloc[2]:.4g}/{q.iloc[3]:.4g}/{q.iloc[4]:.4g}"
        )
    return "\n".join(lines)


def eval_condition(values: pd.Series, op: str, threshold) -> pd.Series:
    if op == ">":
        return values > float(threshold)
    if op == "<":
        return values < float(threshold)
    if op == ">=":
        return values >= float(threshold)
    if op == "<=":
        return values <= float(threshold)
    if op == "between":
        lo, hi = float(threshold[0]), float(threshold[1])
        return (values >= lo) & (values <= hi)
    raise ValueError(f"不支持的运算符: {op}")


def format_condition(feature: str, op: str, value) -> str:
    if op == "between":
        return f"{feature} ∈ [{value[0]:g}, {value[1]:g}]"
    return f"{feature} {op} {float(value):g}"
