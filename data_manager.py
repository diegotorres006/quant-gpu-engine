"""Gestor multi-activo y multi-temporalidad (Forex, Crypto, Commodities, Índices, ETFs, Acciones)."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    ASSET_CLASS_COST_BPS,
    EXISTING_STOCK_CACHE,
    GLOBAL_DATA_CACHE,
    GLOBAL_MULTI_ASSET_UNIVERSE,
)


@dataclass
class AssetSpec:
    symbol: str
    yf_symbol: str
    asset_class: str
    cost_bps: float
    local_csv: Optional[Path] = None


def _sanitize_filename(sym: str) -> str:
    return sym.replace("=", "_eq_").replace("^", "_idx_").replace("/", "_")


def build_asset_catalog() -> List[AssetSpec]:
    """Construye catálogo intercalado multi-activo sin duplicados."""
    seen = set()
    buckets: Dict[str, List[AssetSpec]] = {
        "FOREX_FUTURES": [],
        "FOREX_MAJOR": [],
        "FOREX_CROSS": [],
        "CRYPTO": [],
        "COMMODITY": [],
        "INDEX_FUTURES": [],
        "INDEX_ETF": [],
        "INDEX": [],
        "EQUITY_US": [],
    }

    for aclass, symbols in GLOBAL_MULTI_ASSET_UNIVERSE.items():
        cost = ASSET_CLASS_COST_BPS.get(aclass, 6.0)
        for s in symbols:
            clean = s.replace("=X", "").replace("-USD", "USD").replace("=F", "").replace("^", "")
            if s in seen:
                continue
            seen.add(s)
            seen.add(clean)
            existing_file = EXISTING_STOCK_CACHE / f"{s}.csv"
            cache_file = GLOBAL_DATA_CACHE / "d1" / f"{_sanitize_filename(s)}.csv"
            local_p = existing_file if existing_file.exists() else cache_file
            buckets[aclass].append(
                AssetSpec(
                    symbol=s,
                    yf_symbol=s,
                    asset_class=aclass,
                    cost_bps=cost,
                    local_csv=local_p,
                )
            )

    if EXISTING_STOCK_CACHE.exists():
        csvs = sorted(EXISTING_STOCK_CACHE.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
        for p in csvs:
            sym = p.stem
            if sym in seen:
                continue
            if p.stat().st_size < 90_000:  # >= ~2000 velas diarias (~8 años)
                continue
            seen.add(sym)
            yf_sym = sym.replace(".B", "-B").replace(".A", "-A")
            buckets["EQUITY_US"].append(
                AssetSpec(
                    symbol=sym,
                    yf_symbol=yf_sym,
                    asset_class="EQUITY_US",
                    cost_bps=ASSET_CLASS_COST_BPS["EQUITY_US"],
                    local_csv=p,
                )
            )

    # Intercalar todas las clases de activos (incluyendo Futuros FX e Índices con volumen real)
    ordered: List[AssetSpec] = []
    macro_keys = [
        "FOREX_FUTURES", "CRYPTO", "COMMODITY", "INDEX_FUTURES",
        "INDEX_ETF", "FOREX_MAJOR", "INDEX", "FOREX_CROSS",
    ]
    macro_pool: List[AssetSpec] = []
    max_len = max((len(buckets[k]) for k in macro_keys), default=0)
    for idx in range(max_len):
        for k in macro_keys:
            if idx < len(buckets[k]):
                macro_pool.append(buckets[k][idx])

    eq_pool = buckets["EQUITY_US"]
    m_i, e_i = 0, 0
    while m_i < len(macro_pool) or e_i < len(eq_pool):
        if m_i < len(macro_pool):
            ordered.append(macro_pool[m_i])
            m_i += 1
        for _ in range(2):
            if e_i < len(eq_pool):
                ordered.append(eq_pool[e_i])
                e_i += 1

    return ordered


def build_macro_catalog() -> List[AssetSpec]:
    """Catálogo especializado en Forex (MT5 tick-vol + CME Futures), Commodities, Índices y Crypto."""
    from mt5_prefetch import MT5_MACRO_SYMBOLS

    ordered: List[AssetSpec] = []
    # 1. Activos reales de Pepperstone MT5 cacheados (con tick_volume real!)
    mt5_dir = GLOBAL_DATA_CACHE / "mt5_d1"
    for sym, aclass, cost in MT5_MACRO_SYMBOLS:
        p = mt5_dir / f"MT5_{sym}.csv"
        if p.exists():
            ordered.append(
                AssetSpec(
                    symbol=f"MT5_{sym}",
                    yf_symbol=sym,
                    asset_class=aclass,
                    cost_bps=cost,
                    local_csv=p,
                )
            )

    # 2. Activos macro globales de Yahoo (CME FX/Index Futures con volumen, Crypto, Commodities, ETFs, Índices)
    full = build_asset_catalog()
    for s in full:
        if s.asset_class != "EQUITY_US":
            ordered.append(s)

    return ordered


def passes_liquidity_filter(
    df: pd.DataFrame,
    spec: AssetSpec,
    min_daily_bars: int,
    min_crypto_bars: int,
    min_dollar_volume_usd: float,
) -> bool:
    """Descarta historiales cortos, feeds congelados o acciones/bonos ilíquidos."""
    req_bars = min_crypto_bars if spec.asset_class == "CRYPTO" else min_daily_bars
    if df is None or len(df) < req_bars:
        return False

    c = df["close"].values
    if len(c) > 50:
        zero_diff = float(np.mean(np.abs(np.diff(c)) < 1e-12))
        if zero_diff > 0.25:
            return False

    if spec.asset_class == "EQUITY_US":
        dv = df["close"].values * df["volume"].values
        med_dv = float(np.median(dv[-min(len(dv), 750):]))
        if med_dv < min_dollar_volume_usd:
            return False

    return True


def _normalize_ohlcv_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    lower_cols = {str(c).strip().lower() for c in df.columns}
    if not ({"date", "datetime", "time"} & lower_cols):
        df = df.reset_index()

    col_map = {}
    seen_targets = set()
    for c in df.columns:
        lc = str(c).strip().lower()
        target = None
        if lc in ("date", "datetime", "time", "index"):
            target = "date"
        elif lc in ("open", "high", "low", "close", "volume"):
            target = lc
        if target and target not in seen_targets:
            col_map[c] = target
            seen_targets.add(target)
    df = df.rename(columns=col_map)
    df = df.loc[:, ~df.columns.duplicated()]
    needed = ["date", "open", "high", "low", "close"]
    if not all(c in df.columns for c in needed):
        return None
    if "volume" not in df.columns:
        df["volume"] = 0.0

    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        return None

    # Consistencia OHLC
    oc_max = np.maximum(df["open"].values, df["close"].values)
    oc_min = np.minimum(df["open"].values, df["close"].values)
    df["high"] = np.maximum(df["high"].values, oc_max)
    df["low"] = np.minimum(df["low"].values, oc_min)
    return df


def fetch_yfinance_history(
    yf_symbol: str,
    interval: str = "1d",
    period: str = "max",
    start: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Descarga historial OHLCV limpio desde Yahoo Finance."""
    try:
        import yfinance as yf

        kwargs = dict(interval=interval, auto_adjust=True, progress=False, threads=False)
        if start is not None:
            kwargs["start"] = start
        else:
            kwargs["period"] = period
        raw = yf.download(yf_symbol, **kwargs)
        return _normalize_ohlcv_df(raw)
    except Exception:
        return None


def load_asset_daily(spec: AssetSpec, force_refresh: bool = False) -> Optional[pd.DataFrame]:
    """Carga datos D1 desde caché local o los descarga si faltan o están obsoletos."""
    GLOBAL_DATA_CACHE.joinpath("d1").mkdir(parents=True, exist_ok=True)
    cache_path = spec.local_csv or (GLOBAL_DATA_CACHE / "d1" / f"{_sanitize_filename(spec.symbol)}.csv")

    use_local = False
    if cache_path.exists() and not force_refresh:
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400.0
        # Los CSVs existentes del Russell 1000 son válidos sin descarga; globales se refrescan cada 3 días
        if EXISTING_STOCK_CACHE in cache_path.parents or age_days < 3.0:
            use_local = True

    if use_local:
        try:
            df = pd.read_csv(cache_path)
            norm = _normalize_ohlcv_df(df)
            if norm is not None and len(norm) >= 200:
                return norm
        except Exception:
            pass

    # Descargar desde yfinance (desde 2004-01-01 para uniformidad histórica)
    df_dl = fetch_yfinance_history(spec.yf_symbol, interval="1d", start="2004-01-01")
    if df_dl is not None and len(df_dl) >= 200:
        target = GLOBAL_DATA_CACHE / "d1" / f"{_sanitize_filename(spec.symbol)}.csv"
        if EXISTING_STOCK_CACHE not in cache_path.parents:
            target = cache_path
        try:
            df_dl.to_csv(target, index=False)
        except Exception:
            pass
        return df_dl

    # Fallback a caché local aunque sea viejo si la descarga falló
    if cache_path.exists():
        try:
            return _normalize_ohlcv_df(pd.read_csv(cache_path))
        except Exception:
            return None
    return None


def load_multitimeframe_for_verification(spec: AssetSpec) -> Dict[str, Optional[pd.DataFrame]]:
    """
    Descarga/carga temporalidades adicionales (1wk y 4h/1h) para verificación OOS multi-TF
    en el Bucle 3. Se cachean localmente para no repetir descargas.
    """
    if spec.symbol.startswith("MT5_"):
        from mt5_prefetch import fetch_mt5_multitimeframe
        raw_mt5 = fetch_mt5_multitimeframe(spec.yf_symbol)
        return {k: _normalize_ohlcv_df(v) if v is not None else None for k, v in raw_mt5.items()}

    out: Dict[str, Optional[pd.DataFrame]] = {"1wk": None, "4h": None, "1h": None}
    mtf_dir = GLOBAL_DATA_CACHE / "mtf"
    mtf_dir.mkdir(parents=True, exist_ok=True)
    base = _sanitize_filename(spec.symbol)

    # 1. Weekly (1wk) desde 2004
    wk_path = mtf_dir / f"{base}_1wk.csv"
    if wk_path.exists() and (time.time() - wk_path.stat().st_mtime) < 7 * 86400:
        try:
            out["1wk"] = _normalize_ohlcv_df(pd.read_csv(wk_path))
        except Exception:
            out["1wk"] = None
    if out["1wk"] is None:
        df_wk = fetch_yfinance_history(spec.yf_symbol, interval="1wk", start="2004-01-01")
        if df_wk is not None and len(df_wk) >= 150:
            out["1wk"] = df_wk
            try:
                df_wk.to_csv(wk_path, index=False)
            except Exception:
                pass

    # 2. Intraday 1h (últimos ~720 días permitidos por Yahoo Finance) + resampleo a 4h
    h1_path = mtf_dir / f"{base}_1h.csv"
    df_h1 = None
    if h1_path.exists() and (time.time() - h1_path.stat().st_mtime) < 3 * 86400:
        try:
            df_h1 = _normalize_ohlcv_df(pd.read_csv(h1_path))
        except Exception:
            df_h1 = None
    if df_h1 is None:
        df_h1 = fetch_yfinance_history(spec.yf_symbol, interval="720d" if False else "1h", period="720d")
        if df_h1 is not None and len(df_h1) >= 400:
            try:
                df_h1.to_csv(h1_path, index=False)
            except Exception:
                pass

    if df_h1 is not None and len(df_h1) >= 400:
        out["1h"] = df_h1
        try:
            tmp = df_h1.set_index("date")
            df_4h = (
                tmp.resample("4h")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["open", "high", "low", "close"])
                .reset_index()
            )
            if len(df_4h) >= 180:
                out["4h"] = _normalize_ohlcv_df(df_4h)
        except Exception:
            pass

    return out


def prefetch_global_assets(catalog: List[AssetSpec], max_workers: int = 12) -> int:
    """Precarga en paralelo los activos globales que no están todavía en caché local."""
    missing = [
        s for s in catalog
        if s.asset_class != "EQUITY_US"
        and not (s.local_csv and s.local_csv.exists())
    ]
    if not missing:
        return 0
    loaded = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(load_asset_daily, spec, False): spec for spec in missing}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None and len(res) >= 200:
                    loaded += 1
            except Exception:
                pass
    return loaded
