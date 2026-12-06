"""Catálogo oficial Pepperstone MT5 y descargador multi-fuente estrictamente para D1 y H4."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd

from config import GLOBAL_DATA_CACHE, EXISTING_STOCK_CACHE

PEP_US_PATH = Path(r"C:\cTraderLogs\pepperstone_all_770_us_stocks.csv")
PEP_ALL_PATH = Path(r"C:\cTraderLogs\pepperstone_todos_simbolos_full.csv")
PEP_CACHE_D1 = GLOBAL_DATA_CACHE / "pepperstone_d1"
PEP_CACHE_H4 = GLOBAL_DATA_CACHE / "pepperstone_h4"


@dataclass(frozen=True)
class PepAsset:
    mt5_symbol: str
    yf_symbol: str
    asset_class: str          # EQUITY_US, EQUITY_INTL, INDEX, ETF_US, COMMODITY, FOREX, CRYPTO, BOND
    cost_bps: float           # Coste ida+vuelta realista Pepperstone + slippage
    binance_symbol: str = ""  # Par USDT en Binance para H4 multi-año (2017-2026) con volumen real
    inverse_signal: bool = False


# Mapeo exacto Pepperstone NO_DOT CFD/FX/Metal/Commodity/Index/Bond -> fuente histórica con volumen/OHLC limpio
NO_DOT_PEP_MAP: Dict[str, Tuple[str, str, float, str, bool]] = {
    # Indices
    "US500": ("ES=F", "INDEX", 2.5, "", False),
    "NAS100": ("NQ=F", "INDEX", 2.5, "", False),
    "US30": ("YM=F", "INDEX", 2.5, "", False),
    "US2000": ("RTY=F", "INDEX", 4.0, "", False),
    "GER40": ("^GDAXI", "INDEX", 2.8, "", False),
    "UK100": ("^FTSE", "INDEX", 3.0, "", False),
    "JPN225": ("^N225", "INDEX", 4.0, "", False),
    "EUSTX50": ("^STOXX50E", "INDEX", 3.5, "", False),
    "AUS200": ("^AXJO", "INDEX", 4.0, "", False),
    "FRA40": ("^FCHI", "INDEX", 3.5, "", False),
    "HK50": ("^HSI", "INDEX", 5.0, "", False),
    "SPA35": ("^IBEX", "INDEX", 5.0, "", False),
    "SWI20": ("^SSMI", "INDEX", 4.0, "", False),
    "CA60": ("^GSPTSE", "INDEX", 4.5, "", False),
    "NETH25": ("^AEX", "INDEX", 4.0, "", False),
    # Metals & Commodities & Bonds
    "XAUUSD": ("GC=F", "COMMODITY", 3.5, "", False),
    "XAGUSD": ("SI=F", "COMMODITY", 6.0, "", False),
    "XPTUSD": ("PL=F", "COMMODITY", 9.0, "", False),
    "XPDUSD": ("PA=F", "COMMODITY", 11.0, "", False),
    "Copper": ("HG=F", "COMMODITY", 7.0, "", False),
    "SpotCrude": ("CL=F", "COMMODITY", 6.0, "", False),
    "SpotBrent": ("BZ=F", "COMMODITY", 6.0, "", False),
    "NatGas": ("NG=F", "COMMODITY", 10.0, "", False),
    "Gasoline": ("RB=F", "COMMODITY", 8.0, "", False),
    "Coffee": ("KC=F", "COMMODITY", 9.0, "", False),
    "Corn": ("ZC=F", "COMMODITY", 7.0, "", False),
    "Wheat": ("ZW=F", "COMMODITY", 7.0, "", False),
    "Soybeans": ("ZS=F", "COMMODITY", 7.0, "", False),
    "Sugar": ("SB=F", "COMMODITY", 8.0, "", False),
    "Cocoa": ("CC=F", "COMMODITY", 9.0, "", False),
    "Cotton": ("CT=F", "COMMODITY", 9.0, "", False),
    "Cattle": ("LE=F", "COMMODITY", 9.0, "", False),
    "USTN10YR-F": ("ZN=F", "BOND", 2.5, "", False),
    "US_Tbond-F": ("ZB=F", "BOND", 3.0, "", False),
    "USDX": ("DX-Y.NYB", "FOREX", 3.5, "", False),
    # Forex Majors & Crosses Pepperstone (Majors con spread Raw/Razón ~1.5-3 bps)
    "EURUSD": ("EURUSD=X", "FOREX", 2.0, "", False),
    "GBPUSD": ("GBPUSD=X", "FOREX", 2.2, "", False),
    "USDJPY": ("USDJPY=X", "FOREX", 2.2, "", False),
    "AUDUSD": ("AUDUSD=X", "FOREX", 2.4, "", False),
    "USDCAD": ("USDCAD=X", "FOREX", 2.5, "", False),
    "USDCHF": ("USDCHF=X", "FOREX", 2.5, "", False),
    "NZDUSD": ("NZDUSD=X", "FOREX", 3.0, "", False),
    "EURJPY": ("EURJPY=X", "FOREX", 2.8, "", False),
    "GBPJPY": ("GBPJPY=X", "FOREX", 3.5, "", False),
    "EURGBP": ("EURGBP=X", "FOREX", 2.5, "", False),
    "AUDJPY": ("AUDJPY=X", "FOREX", 3.2, "", False),
    "EURAUD": ("EURAUD=X", "FOREX", 3.5, "", False),
    "EURCAD": ("EURCAD=X", "FOREX", 3.5, "", False),
    "GBPAUD": ("GBPAUD=X", "FOREX", 4.2, "", False),
    "CADJPY": ("CADJPY=X", "FOREX", 3.5, "", False),
    "CHFJPY": ("CHFJPY=X", "FOREX", 3.8, "", False),
    "NZDJPY": ("NZDJPY=X", "FOREX", 3.8, "", False),
    "EURCHF": ("EURCHF=X", "FOREX", 2.8, "", False),
    "GBPCHF": ("GBPCHF=X", "FOREX", 3.8, "", False),
    "AUDCAD": ("AUDCAD=X", "FOREX", 3.6, "", False),
    "AUDNZD": ("AUDNZD=X", "FOREX", 3.6, "", False),
    "GBPCAD": ("GBPCAD=X", "FOREX", 4.2, "", False),
    "USDMXN": ("USDMXN=X", "FOREX", 6.0, "", False),
    "USDZAR": ("USDZAR=X", "FOREX", 7.0, "", False),
    "USDSEK": ("USDSEK=X", "FOREX", 5.0, "", False),
    "USDNOK": ("USDNOK=X", "FOREX", 5.0, "", False),
    # Cripto Pepperstone (Binance 4h nativo 2017-2026 + Yahoo D1)
    "BTCUSD": ("BTC-USD", "CRYPTO", 14.0, "BTCUSDT", False),
    "ETHUSD": ("ETH-USD", "CRYPTO", 15.0, "ETHUSDT", False),
    "SOLUSD": ("SOL-USD", "CRYPTO", 16.0, "SOLUSDT", False),
    "ADAUSD": ("ADA-USD", "CRYPTO", 18.0, "ADAUSDT", False),
    "DOGEUSD": ("DOGE-USD", "CRYPTO", 18.0, "DOGEUSDT", False),
    "XRPUSD": ("XRP-USD", "CRYPTO", 16.0, "XRPUSDT", False),
    "BNBUSD": ("BNB-USD", "CRYPTO", 16.0, "BNBUSDT", False),
    "LINKUSD": ("LINK-USD", "CRYPTO", 18.0, "LINKUSDT", False),
    "AVAXUSD": ("AVAX-USD", "CRYPTO", 18.0, "AVAXUSDT", False),
    "LTCUSD": ("LTC-USD", "CRYPTO", 18.0, "LTCUSDT", False),
    "BCHUSD": ("BCH-USD", "CRYPTO", 18.0, "BCHUSDT", False),
    "DOTUSD": ("DOT-USD", "CRYPTO", 18.0, "DOTUSDT", False),
    "XLMUSD": ("XLM-USD", "CRYPTO", 20.0, "XLMUSDT", False),
    "UNIUSD": ("UNI-USD", "CRYPTO", 20.0, "UNIUSDT", False),
    "ETCUSD": ("ETC-USD", "CRYPTO", 20.0, "ETCUSDT", False),
    "TRXUSD": ("TRX-USD", "CRYPTO", 20.0, "TRXUSDT", False),
    "HBARUSD": ("HBAR-USD", "CRYPTO", 22.0, "HBARUSDT", False),
    "SUIUSD": ("SUI-USD", "CRYPTO", 20.0, "SUIUSDT", False),
    "INJUSD": ("INJ-USD", "CRYPTO", 22.0, "INJUSDT", False),
    "APTUSD": ("APT-USD", "CRYPTO", 22.0, "APTUSDT", False),
    "ARBUSD": ("ARB-USD", "CRYPTO", 22.0, "ARBUSDT", False),
    "TONUSD": ("TON-USD", "CRYPTO", 22.0, "TONUSDT", False),
}

US_ETF_SET = {
    "SPY", "QQQ", "IWM", "DIA", "IEF", "TLT", "SHY", "SHV", "HYG", "VONG",
    "EEM", "EFA", "EWZ", "FXI", "EWJ", "EWC", "EWA", "EWG", "EWU", "EWP", "EWQ", "EWW", "EWY",
    "ACWI", "CIBR", "ICLN", "KRE", "KBE", "GDX", "GDXJ", "XLE", "XBI", "XHB", "XRT", "COPX",
    "SOXX", "SKYY", "ARKK", "ARKW", "ARKF", "SGOL", "AAAU", "LIT", "URA", "DVY", "SDY",
}


def build_pepperstone_universe(
    include_intl: bool = False,
) -> List[PepAsset]:
    """Construye el catálogo oficial de activos operables en Pepperstone sin símbolos fuera de lista."""
    df_all = pd.read_csv(PEP_ALL_PATH).fillna("")
    all_syms = set(df_all["SIMBOLO"].astype(str))
    assets: List[PepAsset] = []
    seen_mt5: set = set()

    # 1. CFDs Macro/FX/Commodities/Indices/Bonos/Crypto
    for mt5_sym, (yf_sym, aclass, cost, bsym, inv) in NO_DOT_PEP_MAP.items():
        if mt5_sym in all_syms and mt5_sym not in seen_mt5:
            seen_mt5.add(mt5_sym)
            assets.append(PepAsset(mt5_sym, yf_sym, aclass, cost, bsym, inv))

    # 2. Acciones y ETFs .US de Pepperstone
    df_us = pd.read_csv(PEP_US_PATH).fillna("")
    for _, row in df_us.iterrows():
        mt5_sym = str(row["symbol_mt5"])
        ticker = str(row["ticker"]).upper()
        if mt5_sym not in all_syms or mt5_sym in seen_mt5:
            continue
        seen_mt5.add(mt5_sym)
        yf_sym = ticker.replace(".", "-")
        aclass = "ETF_US" if ticker in US_ETF_SET else "EQUITY_US"
        cost = 4.0 if aclass == "ETF_US" else 6.0
        assets.append(PepAsset(mt5_sym, yf_sym, aclass, cost))

    # 3. Opcional: Top acciones internacionales reales Pepperstone (.DE, .GB, .AU, .FR, .HK)
    if include_intl:
        intl_limits = {".DE": 40, ".GB": 50, ".AU": 50, ".FR": 30, ".HK": 30}
        counts = {k: 0 for k in intl_limits}
        for sym in df_all["SIMBOLO"].astype(str):
            if sym in seen_mt5:
                continue
            for suf, lim in intl_limits.items():
                if sym.endswith(suf) and counts[suf] < lim:
                    stem = sym[:-len(suf)]
                    if suf == ".DE" and stem.endswith("d"):
                        yf_sym = f"{stem[:-1]}.DE"
                    elif suf == ".GB":
                        yf_sym = f"{stem}.L"
                    elif suf == ".AU":
                        yf_sym = f"{stem}.AX"
                    elif suf == ".FR":
                        yf_sym = f"{stem}.PA"
                    else:
                        yf_sym = sym
                    seen_mt5.add(sym)
                    counts[suf] += 1
                    assets.append(PepAsset(sym, yf_sym, "EQUITY_INTL", 8.0))
                    break

    return assets


def _clean_ohlcv(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0:
        return None
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [str(c[0]).lower() for c in d.columns]
    else:
        d.columns = [str(c).lower() for c in d.columns]
    if "date" not in d.columns:
        if "datetime" in d.columns:
            d = d.rename(columns={"datetime": "date"})
        else:
            d = d.reset_index()
            d.columns = [str(c).lower() for c in d.columns]
            if "index" in d.columns:
                d = d.rename(columns={"index": "date"})
            elif "datetime" in d.columns:
                d = d.rename(columns={"datetime": "date"})
    req = {"date", "open", "high", "low", "close"}
    if not req.issubset(d.columns):
        return None
    if "volume" not in d.columns:
        d["volume"] = 0.0
    d = d[["date", "open", "high", "low", "close", "volume"]].copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce", utc=True).dt.tz_localize(None)
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date", "open", "high", "low", "close"])
    d = d[(d["open"] > 0) & (d["high"] > 0) & (d["low"] > 0) & (d["close"] > 0)]
    d["volume"] = d["volume"].fillna(0.0).clip(lower=0.0)
    d = d.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    # Reparar mechas corruptas
    oc_max = np.maximum(d["open"].values, d["close"].values)
    oc_min = np.minimum(d["open"].values, d["close"].values)
    d["high"] = np.maximum(d["high"].values, oc_max)
    d["low"] = np.minimum(d["low"].values, oc_min)
    return d


def fetch_binance_klines(symbol_usdt: str, interval: str = "4h", start_date: str = "2017-08-01") -> Optional[pd.DataFrame]:
    """Descarga velas nativas desde Binance REST API pública (4h o 1d)."""
    start_ms = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ms = int(time.time() * 1000)
    step_ms = (24 if interval == "1d" else 4) * 3600 * 1000
    all_rows = []
    cur = start_ms
    for _ in range(30):
        url = (
            f"https://api.binance.com/api/v3/klines?symbol={symbol_usdt}"
            f"&interval={interval}&startTime={cur}&limit=1000"
        )
        try:
            with urllib.request.urlopen(url, timeout=8) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
        except Exception:
            break
        if not batch or not isinstance(batch, list):
            break
        all_rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        if last_open_ms <= cur or len(batch) < 1000 or last_open_ms >= end_ms - step_ms:
            break
        cur = last_open_ms + step_ms

    if len(all_rows) < 200:
        return None
    df = pd.DataFrame({
        "date": pd.to_datetime([int(r[0]) for r in all_rows], unit="ms", utc=True).tz_localize(None),
        "open": [float(r[1]) for r in all_rows],
        "high": [float(r[2]) for r in all_rows],
        "low": [float(r[3]) for r in all_rows],
        "close": [float(r[4]) for r in all_rows],
        "volume": [float(r[7]) for r in all_rows],
    })
    return _clean_ohlcv(df)


def _sanitized_mt5(sym: str) -> str:
    return sym.replace("/", "_").replace("=", "_").replace("^", "_")


def load_pepperstone_d1(asset: PepAsset, refresh_if_older_days: float = 5.0) -> Optional[pd.DataFrame]:
    """Carga D1 de Pepperstone priorizando CSV locales y completando/refrescando desde Yahoo."""
    PEP_CACHE_D1.mkdir(parents=True, exist_ok=True)
    p_pep = PEP_CACHE_D1 / f"{_sanitized_mt5(asset.mt5_symbol)}.csv"
    if p_pep.exists() and (time.time() - p_pep.stat().st_mtime) / 86400.0 < refresh_if_older_days:
        try:
            df = _clean_ohlcv(pd.read_csv(p_pep))
            if df is not None and len(df) >= 200:
                return df
        except Exception:
            pass

    # Reutilizar caché CLIMAX / d1 si termina >= 2026-11-20
    cand_paths = []
    if asset.asset_class in ("EQUITY_US", "ETF_US"):
        t = asset.yf_symbol
        cand_paths.extend([EXISTING_STOCK_CACHE / f"{t}.csv", EXISTING_STOCK_CACHE / f"{t.replace('-', '.')}.csv"])
    cand_paths.append(GLOBAL_DATA_CACHE / "d1" / f"{asset.yf_symbol.replace('^', '_idx_').replace('=', '_')}.csv")

    for cp in cand_paths:
        if cp.exists():
            try:
                df_c = _clean_ohlcv(pd.read_csv(cp))
                if df_c is not None and len(df_c) >= 400 and str(df_c["date"].iloc[-1])[:10] >= "2026-11-15":
                    df_c.to_csv(p_pep, index=False)
                    return df_c
            except Exception:
                pass

    if asset.binance_symbol:
        df_b = fetch_binance_klines(asset.binance_symbol, interval="1d", start_date="2017-08-01")
        if df_b is not None and len(df_b) >= 400:
            df_b.to_csv(p_pep, index=False)
            return df_b

    try:
        import yfinance as yf
        raw = yf.download(asset.yf_symbol, interval="1d", start="2004-01-01", auto_adjust=True, progress=False, threads=False)
        df = _clean_ohlcv(raw)
        if df is not None and len(df) >= 200:
            df.to_csv(p_pep, index=False)
            return df
    except Exception:
        pass

    for cp in cand_paths:
        if cp.exists():
            try:
                df_c = _clean_ohlcv(pd.read_csv(cp))
                if df_c is not None and len(df_c) >= 200:
                    return df_c
            except Exception:
                pass
    return None


def load_pepperstone_h4(asset: PepAsset, refresh_if_older_days: float = 2.0) -> Optional[pd.DataFrame]:
    """Carga H4 nativo (Binance 2017-2026 para Crypto, o resampleo simétrico 4h desde YFinance 1h)."""
    PEP_CACHE_H4.mkdir(parents=True, exist_ok=True)
    cache_tag = "_H4.csv" if asset.binance_symbol else "_H4v2.csv"
    p_h4 = PEP_CACHE_H4 / f"{_sanitized_mt5(asset.mt5_symbol)}{cache_tag}"
    if p_h4.exists() and (time.time() - p_h4.stat().st_mtime) / 86400.0 < refresh_if_older_days:
        try:
            df = _clean_ohlcv(pd.read_csv(p_h4))
            if df is not None and len(df) >= 200:
                return df
        except Exception:
            pass

    if asset.binance_symbol:
        df_b = fetch_binance_klines(asset.binance_symbol, interval="4h", start_date="2017-08-01")
        if df_b is not None and len(df_b) >= 400:
            df_b.to_csv(p_h4, index=False)
            return df_b

    try:
        import yfinance as yf
        raw = yf.download(asset.yf_symbol, interval="1h", period="730d", auto_adjust=True, progress=False, threads=False)
        df_h1 = _clean_ohlcv(raw)
        if df_h1 is None or len(df_h1) < 300:
            return None
        # offset='2h' alinea bloques UTC a 14:00-18:00 y 18:00-22:00 (evita velas parciales de 30m al cierre NYSE)
        res = df_h1.set_index("date").resample("4h", offset="2h")
        df_4h = (
            res.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "high", "low", "close"])
            .copy()
        )
        cnt = res["close"].count().reindex(df_4h.index).fillna(4.0).clip(lower=1.0, upper=4.0)
        df_4h["volume"] = df_4h["volume"] * (4.0 / cnt)
        df_4h = df_4h[cnt >= 2].reset_index()
        df_4h = _clean_ohlcv(df_4h)
        if df_4h is not None and len(df_4h) >= 250:
            df_4h.to_csv(p_h4, index=False)
            return df_4h
    except Exception:
        pass
    return None


def preload_pepperstone_datasets(
    assets: List[PepAsset],
    load_d1: bool = True,
    h4_assets: Optional[List[PepAsset]] = None,
    max_workers: int = 12,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Precarga en paralelo datasets D1 y H4 de Pepperstone."""
    d1_map: Dict[str, pd.DataFrame] = {}
    h4_map: Dict[str, pd.DataFrame] = {}

    if load_d1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(load_pepperstone_d1, a): a for a in assets}
            for fut in as_completed(futs):
                a = futs[fut]
                try:
                    df = fut.result()
                    if df is not None:
                        d1_map[a.mt5_symbol] = df
                except Exception:
                    pass

    h4_targets = h4_assets if h4_assets is not None else assets
    if h4_targets:
        with ThreadPoolExecutor(max_workers=min(max_workers, 8)) as pool:
            futs = {pool.submit(load_pepperstone_h4, a): a for a in h4_targets}
            for fut in as_completed(futs):
                a = futs[fut]
                try:
                    df = fut.result()
                    if df is not None:
                        h4_map[a.mt5_symbol] = df
                except Exception:
                    pass

    return d1_map, h4_map
