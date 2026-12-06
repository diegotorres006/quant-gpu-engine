"""Descargador y caché local desde Pepperstone MetaTrader 5 sin bloqueos (timeout por símbolo)."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import psutil

from config import GLOBAL_DATA_CACHE

MT5_MACRO_SYMBOLS: List[Tuple[str, str, float]] = [
    ("EURUSD", "MT5_FOREX", 1.8),
    ("GBPUSD", "MT5_FOREX", 2.0),
    ("USDJPY", "MT5_FOREX", 2.0),
    ("AUDUSD", "MT5_FOREX", 2.2),
    ("USDCAD", "MT5_FOREX", 2.4),
    ("USDCHF", "MT5_FOREX", 2.4),
    ("NZDUSD", "MT5_FOREX", 2.8),
    ("EURJPY", "MT5_FOREX", 2.8),
    ("GBPJPY", "MT5_FOREX", 3.5),
    ("EURGBP", "MT5_FOREX", 2.5),
    ("XAUUSD", "MT5_METAL", 3.5),
    ("XAGUSD", "MT5_METAL", 6.0),
    ("XPTUSD", "MT5_METAL", 9.0),
    ("SpotCrude", "MT5_COMMODITY", 6.0),
    ("SpotBrent", "MT5_COMMODITY", 6.0),
    ("NatGas", "MT5_COMMODITY", 10.0),
    ("Copper", "MT5_COMMODITY", 8.0),
    ("US500", "MT5_INDEX", 2.5),
    ("NAS100", "MT5_INDEX", 2.5),
    ("US30", "MT5_INDEX", 2.5),
    ("US2000", "MT5_INDEX", 4.0),
    ("GER40", "MT5_INDEX", 2.5),
    ("UK100", "MT5_INDEX", 3.0),
    ("JPN225", "MT5_INDEX", 4.0),
    ("EUSTX50", "MT5_INDEX", 3.5),
    ("BTCUSD", "MT5_CRYPTO", 14.0),
    ("ETHUSD", "MT5_CRYPTO", 16.0),
    ("SOLUSD", "MT5_CRYPTO", 18.0),
]


def _rates_to_df(rates) -> Optional[pd.DataFrame]:
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    if "time" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["time"], unit="s")
    vol_col = "tick_volume" if "tick_volume" in df.columns else "real_volume"
    out = pd.DataFrame({
        "date": df["date"],
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df[vol_col].astype(float) if vol_col in df.columns else 0.0,
    })
    out = out.dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out


def _mt5_is_running() -> bool:
    return any("terminal" in (p.info["name"] or "").lower() for p in psutil.process_iter(["name"]))


def prefetch_mt5_macro(force: bool = False) -> int:
    """Devuelve caché D1 MT5 al instante y opcionalmente sincroniza símbolos ya cacheados en MT5."""
    d1_dir = GLOBAL_DATA_CACHE / "mt5_d1"
    d1_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(d1_dir.glob("MT5_*.csv")))
    if existing >= 3 and not force:
        return existing
    if not _mt5_is_running():
        return existing

    synced = existing
    try:
        import MetaTrader5 as mt5
        if mt5.initialize():
            try:
                for sym, _, _ in MT5_MACRO_SYMBOLS:
                    p_d1 = d1_dir / f"MT5_{sym}.csv"
                    if p_d1.exists():
                        continue
                    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, 5000)
                    df_d1 = _rates_to_df(r)
                    if df_d1 is not None and len(df_d1) >= 400:
                        df_d1.to_csv(p_d1, index=False)
                        synced += 1
                        print(f"[MT5] {sym:10s}: D1={len(df_d1)}", flush=True)
            finally:
                mt5.shutdown()
    except Exception:
        pass
    return synced


def fetch_mt5_multitimeframe(sym: str) -> Dict[str, Optional[pd.DataFrame]]:
    """Carga 1wk (resample D1), 4h y 1h bajo demanda desde caché MT5 (con timeout seguro)."""
    out: Dict[str, Optional[pd.DataFrame]] = {"1wk": None, "4h": None, "1h": None}
    d1_path = GLOBAL_DATA_CACHE / "mt5_d1" / f"MT5_{sym}.csv"
    mtf_dir = GLOBAL_DATA_CACHE / "mtf"
    mtf_dir.mkdir(parents=True, exist_ok=True)

    if d1_path.exists():
        try:
            d1 = pd.read_csv(d1_path)
            d1["date"] = pd.to_datetime(d1["date"])
            wk = (
                d1.set_index("date")
                .resample("W-FRI")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["open", "high", "low", "close"])
                .reset_index()
            )
            if len(wk) >= 120:
                out["1wk"] = wk
        except Exception:
            pass

    h4_path = mtf_dir / f"MT5_{sym}_4h.csv"
    h1_path = mtf_dir / f"MT5_{sym}_1h.csv"
    if h4_path.exists():
        try:
            out["4h"] = pd.read_csv(h4_path)
        except Exception:
            pass
    if h1_path.exists():
        try:
            out["1h"] = pd.read_csv(h1_path)
        except Exception:
            pass

    if (out["4h"] is None or out["1h"] is None) and _mt5_is_running():
        # Ejecutar extracción MTF en subproceso con timeout de 6s para nunca colgar el motor
        code = (
            "import MetaTrader5 as mt5, pandas as pd\n"
            f"sym = {sym!r}\n"
            "if mt5.initialize():\n"
            "  try:\n"
            "    for tf, name, n in [(mt5.TIMEFRAME_H4,'4h',3000),(mt5.TIMEFRAME_H1,'1h',3000)]:\n"
            "      r = mt5.copy_rates_from_pos(sym, tf, 0, n)\n"
            "      if r is not None and len(r)>150:\n"
            "        df = pd.DataFrame(r)\n"
            "        df['date']=pd.to_datetime(df['time'],unit='s')\n"
            "        df[['date','open','high','low','close']].assign(volume=df['tick_volume'].astype(float)).to_csv(rf'" + str(mtf_dir) + f"\\\\MT5_{sym}_' + name + '.csv', index=False)\n"
            "  finally: mt5.shutdown()\n"
        )
        try:
            subprocess.run([sys.executable, "-c", code], timeout=6, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if h4_path.exists():
                out["4h"] = pd.read_csv(h4_path)
            if h1_path.exists():
                out["1h"] = pd.read_csv(h1_path)
        except Exception:
            pass
    return out


if __name__ == "__main__":
    print("MT5 ready:", prefetch_mt5_macro(force=False))
