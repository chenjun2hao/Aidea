"""行情获取、交易日历对齐与本地缓存。"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
import requests

from .config import ROOT


def _fetch_sina_daily(symbol: str) -> pd.DataFrame:
    df = ak.stock_zh_index_daily(symbol=symbol).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date", "open", "close"])
    df = df[df["date"].dt.dayofweek < 5]
    df = df.drop_duplicates("date").sort_values("date")
    cols = ["date", "open", "high", "low", "close", "volume"]
    df = df[cols].reset_index(drop=True)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["close"]).set_index("date")


def _fetch_csindex_daily(symbol: str, start_date: str, end_date: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    raw = ak.stock_zh_index_hist_csindex(symbol=symbol, start_date=start_date, end_date=end_date).copy()
    raw["date"] = pd.to_datetime(raw["日期"])
    raw = raw.drop_duplicates("date").sort_values("date")
    # 中证官网历史序列偶尔包含非交易日占位行（如 2005-01-01），统一按真实交易日历过滤
    raw = raw[raw["date"].isin(calendar) & (raw["date"].dt.dayofweek < 5)]
    rename = {
        "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
        "成交量": "volume", "成交金额": "amount", "滚动市盈率": "pe_ttm",
    }
    df = raw.rename(columns=rename)[list(rename.values())].copy()
    df["date"] = raw["date"].values
    for c in list(rename.values()):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["close"] > 0].drop_duplicates("date").sort_values("date")
    return df.set_index("date")


def refresh_data(cfg: dict) -> dict:
    raw_dir = Path(cfg["paths"]["raw_dir"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    end_date = datetime.now().strftime("%Y%m%d")

    benchmark = _fetch_sina_daily("sh000300")
    benchmark = benchmark[benchmark.index >= pd.Timestamp("2005-01-01")]
    trading_calendar = benchmark.index
    benchmark.to_csv(raw_dir / "sina_sh000300_raw.csv")

    csindex_pe: dict[str, pd.Series] = {}
    for code, meta in cfg["indices"].items():
        cs_sym = meta.get("csindex_symbol")
        if cs_sym:
            cs_df = _fetch_csindex_daily(cs_sym, meta["start_date"], end_date, trading_calendar)
            cs_df.to_csv(raw_dir / f"csindex_{cs_sym}_raw.csv")
            csindex_pe[code] = cs_df["pe_ttm"]

    manifest = {"updated_at": datetime.now().isoformat(timespec="seconds"), "sources": {}, "files": {}}
    for code, meta in cfg["indices"].items():
        if meta.get("sina_symbol"):
            df = _fetch_sina_daily(meta["sina_symbol"])
            df = df[df.index >= pd.Timestamp(meta["start_date"])]
            source = f"sina:{meta['sina_symbol']}"
            df.to_csv(raw_dir / f"sina_{meta['sina_symbol']}_raw.csv")
        else:
            cs_sym = meta["csindex_symbol"]
            df = _fetch_csindex_daily(cs_sym, meta["start_date"], end_date, trading_calendar)
            source = f"csindex:{cs_sym}"

        # 附加本指数及沪深300/红利低波的官方滚动市盈率（按日期精确对齐，不做跨未来填充）
        df["pe_ttm"] = csindex_pe.get(code, pd.Series(dtype=float)).reindex(df.index)
        df["pe_000300"] = csindex_pe.get("000300", pd.Series(dtype=float)).reindex(df.index)
        df["pe_H30269"] = csindex_pe.get("H30269", pd.Series(dtype=float)).reindex(df.index)
        out = df.copy()
        out.index.name = "date"
        out.to_csv(proc_dir / f"{code}.csv")
        sha = hashlib.sha256(out.to_csv().encode("utf-8")).hexdigest()[:16]
        manifest["sources"][code] = source
        manifest["files"][code] = {
            "rows": int(len(out)),
            "start": out.index.min().strftime("%Y-%m-%d"),
            "end": out.index.max().strftime("%Y-%m-%d"),
            "sha256_16": sha,
            "pe_coverage": round(float(out["pe_ttm"].notna().mean()), 4) if "pe_ttm" in out else 0.0,
        }

    with open(proc_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def load_market_data(cfg: dict, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    proc_dir = Path(cfg["paths"]["processed_dir"])
    manifest_path = proc_dir / "manifest.json"
    needed = [proc_dir / f"{code}.csv" for code in cfg["indices"]]
    if refresh or not manifest_path.exists() or not all(p.exists() for p in needed):
        manifest = refresh_data(cfg)
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    frames = {}
    for code in cfg["indices"]:
        df = pd.read_csv(proc_dir / f"{code}.csv", index_col="date", parse_dates=["date"])
        df = df.sort_index()
        df.index = pd.DatetimeIndex(df.index)
        frames[code] = df
    return frames, manifest
