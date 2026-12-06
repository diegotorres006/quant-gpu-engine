"""Núcleo compartido de simulación OOS multi-activo, resolución MT5 Pepperstone y reportes HTML."""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DISCOVERIES_DIR, GLOBAL_DATA_CACHE, LOGS_DIR
from data_manager import AssetSpec, build_asset_catalog, fetch_yfinance_history, load_asset_daily
from features import compute_features_and_outcomes, evaluate_rule_mask

BASE_DIR = Path(r"C:\cTraderLogs\PROYECTO_QUANT_GPU_ENGINE")
PEP_US_PATH = Path(r"C:\cTraderLogs\pepperstone_all_770_us_stocks.csv")
PEP_ALL_PATH = Path(r"C:\cTraderLogs\pepperstone_todos_simbolos_full.csv")

MACRO_PEP_EXACT: Dict[str, Tuple[str, bool, str]] = {
    "^GSPC": ("US500", False, "US500"),
    "ES=F": ("US500-F", False, "US500"),
    "SPY": ("SPY.US", False, "US500"),
    "NQ=F": ("NAS100-F", False, "NAS100"),
    "^DJI": ("US30", False, "US30"),
    "RTY=F": ("US2000", False, "US2000"),
    "IWM": ("IWM.US", False, "US2000"),
    "^FTSE": ("UK100", False, "UK100"),
    "^GDAXI": ("GER40", False, "GER40"),
    "GLD": ("XAUUSD", False, "GOLD"),
    "SLV": ("XAGUSD", False, "SILVER"),
    "PL=F": ("XPTUSD", False, "PLATINUM"),
    "BZ=F": ("SpotBrent", False, "BRENT"),
    "NG=F": ("NatGas", False, "NATGAS"),
    "KC=F": ("Coffee", False, "COFFEE"),
    "ZC=F": ("Corn", False, "CORN"),
    "ZS=F": ("Soybeans", False, "SOYBEANS"),
    "ZW=F": ("Wheat", False, "WHEAT"),
    "SB=F": ("Sugar", False, "SUGAR"),
    "EURJPY=X": ("EURJPY", False, "EURJPY"),
    "6S=F": ("USDCHF", True, "USDCHF"),  # 6S=F cotiza CHF/USD -> dirección opuesta en USDCHF
    "FXB": ("GBPUSD", False, "GBPUSD"),
    "UUP": ("USDX", False, "USDX"),
    "ADA-USD": ("ADAUSD", False, "ADAUSD"),
    "DOGE-USD": ("DOGEUSD", False, "DOGEUSD"),
}

PROXY_OVERRIDES: Dict[str, str] = {
    "GDX": "GOLD_MINERS",
    "GDXJ": "GOLD_MINERS",
    "IEF": "TREASURY_7_10Y",
    "XLE": "US_ENERGY_EQ",
    "EWZ": "BRAZIL_EQ",
    "ACWI": "GLOBAL_EQ",
    "CIBR": "CYBER_EQ",
    "KRE": "REG_BANKS_EQ",
    "EEM": "EM_EQ",
    "EFA": "EAFE_EQ",
    "ICLN": "CLEAN_ENERGY_EQ",
}


@dataclass
class PortfolioStrategy:
    uid: str
    symbol: str
    mt5_symbol: str
    inverse_mt5: bool
    exec_direction: str
    proxy_group: str
    asset_class: str
    quality_score: float
    cost_bps: float
    direction: int
    exit_profile: Dict
    params: np.ndarray
    ops: np.ndarray
    active: np.ndarray
    oos1_start_date: str
    rule_desc: str
    cycle: int = 0
    snooping_tier: str = "FASE1"
    discovered_at: str = ""
    n_oos: int = 0
    pf_oos: float = 0.0
    sharpe_oos: float = 0.0
    mtf_score: int = 0
    json_file: str = ""


def load_pepperstone_maps() -> Tuple[Dict[str, str], set]:
    """Carga diccionarios exactos de símbolos disponibles en Pepperstone MT5."""
    pep_us = pd.read_csv(PEP_US_PATH).fillna("")
    pep_all = pd.read_csv(PEP_ALL_PATH).fillna("")
    us_map = dict(zip(pep_us["ticker"].astype(str).str.upper(), pep_us["symbol_mt5"].astype(str)))
    all_syms = set(pep_all["SIMBOLO"].astype(str))
    return us_map, all_syms


def resolve_mt5_symbol(
    sym: str, us_map: Dict[str, str], all_syms: set
) -> Optional[Tuple[str, bool, str]]:
    """Resuelve un ticker descubierto a `(mt5_symbol, inverse_mt5, proxy_group)` si es operable en Pepperstone."""
    s = sym.upper()
    if s in MACRO_PEP_EXACT:
        mt5_sym, inv, grp = MACRO_PEP_EXACT[s]
        if mt5_sym in all_syms:
            return mt5_sym, inv, grp
    m = us_map.get(s) or us_map.get(s.replace("-", "."))
    if m and m in all_syms:
        return m, False, PROXY_OVERRIDES.get(s, s)
    if f"{s}.US" in all_syms:
        return f"{s}.US", False, PROXY_OVERRIDES.get(s, s)
    return None


def parse_discovery_cycles_from_logs() -> Dict[Tuple[str, str], int]:
    """Extrae el ciclo exacto en que fue aprobada cada estrategia desde logs del 2026-11-29."""
    cycles: Dict[Tuple[str, str], int] = {}
    if not LOGS_DIR.exists():
        return cycles
    for lp in sorted(LOGS_DIR.glob("engine_*.log")):
        started_p2 = False
        cur_cyc = 0
        try:
            text = lp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for ln in text.splitlines():
            if "14:33:" in ln:
                started_p2 = True
                cur_cyc = 1
            m_cyc = re.search(r"INICIANDO CICLO\s+(\d+)", ln)
            if m_cyc:
                cur_cyc = int(m_cyc.group(1))
            if "B3 " in ln and "LITE OOS" in ln:
                m_sym = re.search(r"\]\s+\*\*\*.*?\]\s+(\S+)\s+\(", ln)
                m_dos = re.search(r"Dossier:\s+.*\\([^\\]+)\.html", ln)
                if m_sym and m_dos:
                    cycles[(m_sym.group(1), m_dos.group(1))] = cur_cyc if started_p2 else 0
    return cycles


def _classify_snooping_tier(cycle: int) -> str:
    if cycle <= 0:
        return "FASE1"
    if cycle <= 60:
        return "EARLY"
    if cycle <= 204:
        return "MID"
    return "LATE"


def load_pepperstone_strategies(
    include_classes: Optional[Iterable[str]] = None,
    exclude_classes: Optional[Iterable[str]] = None,
) -> Tuple[List[PortfolioStrategy], List[str]]:
    """Carga estrategias OOS aprobadas mapeables a Pepperstone MT5 y lista las no mapeables."""
    us_map, all_syms = load_pepperstone_maps()
    cycles_map = parse_discovery_cycles_from_logs()
    feature_idx = {"vol_rel": 0, "range_atr": 1, "close_pos": 2, "ext_z": 3, "trend_dist": 4}
    strats: List[PortfolioStrategy] = []
    unmapped: List[str] = []

    inc_set = set(include_classes) if include_classes is not None else None
    exc_set = set(exclude_classes) if exclude_classes is not None else set()

    for idx_file, p in enumerate(sorted(DISCOVERIES_DIR.glob("*.json"))):
        d = json.loads(p.read_text(encoding="utf-8"))
        aclass = d.get("asset_class", "UNKNOWN")
        if inc_set is not None and aclass not in inc_set:
            continue
        if aclass in exc_set:
            continue

        resolved = resolve_mt5_symbol(d["symbol"], us_map, all_syms)
        if resolved is None:
            unmapped.append(f"{d['symbol']} ({aclass})")
            continue
        mt5_sym, is_inv, proxy_grp = resolved

        st = d["strategy"]
        params = np.zeros(5, dtype=np.float32)
        ops = np.ones(5, dtype=np.int8)
        active = np.zeros(5, dtype=np.int8)
        for cond in st["conditions"]:
            idx = feature_idx[cond["feature"]]
            params[idx] = float(cond["threshold"])
            ops[idx] = 1 if cond["op"] == ">=" else -1
            active[idx] = 1

        sig_dir = 1 if st["direction"] == "LONG" else -1
        if is_inv:
            exec_dir = "SELL" if sig_dir == 1 else "BUY"
        else:
            exec_dir = "BUY" if sig_dir == 1 else "SELL"

        stem = p.stem
        cyc = cycles_map.get((d["symbol"], stem), 0)
        if cyc == 0:
            # Fallback por hora del archivo si el prefijo coincide con Fase 2 (>= 14:33:38)
            mtime_str = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%H:%M:%S")
            if mtime_str >= "17:39:00":
                cyc = 210
            elif mtime_str >= "14:33:38":
                cyc = 50

        mtf = d.get("multitf") or {}
        mtf_ok = sum(1 for tf in ("1wk", "4h", "1h") if (mtf.get(tf) or {}).get("pf", 0.0) >= 1.10)
        oos1_start_str = d["splits_dates"]["OOS1"].split(" -> ")[0].strip()

        strats.append(
            PortfolioStrategy(
                uid=f"{idx_file:03d}_{d['symbol']}_{st['direction']}_{mt5_sym}",
                symbol=d["symbol"],
                mt5_symbol=mt5_sym,
                inverse_mt5=is_inv,
                exec_direction=exec_dir,
                proxy_group=proxy_grp,
                asset_class=aclass,
                quality_score=float(d.get("quality_score", 0.0)),
                cost_bps=float(d["cost_bps"]),
                direction=sig_dir,
                exit_profile=st["exit_profile"],
                params=params,
                ops=ops,
                active=active,
                oos1_start_date=oos1_start_str,
                rule_desc=st["description"],
                cycle=cyc,
                snooping_tier=_classify_snooping_tier(cyc),
                discovered_at=datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                n_oos=int(d.get("oos_combined", {}).get("n", 0)),
                pf_oos=float(d.get("oos_combined", {}).get("pf", 0.0)),
                sharpe_oos=float(d.get("oos_equity", {}).get("daily_sharpe", 0.0)),
                mtf_score=mtf_ok,
                json_file=p.name,
            )
        )

    strats.sort(key=lambda x: x.quality_score, reverse=True)
    return strats, unmapped


def load_macro_series() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga SPY, ^VIX y QQQ desde caché local o yfinance."""
    GLOBAL_DATA_CACHE.joinpath("d1").mkdir(parents=True, exist_ok=True)
    out = {}
    for sym, fname in [("SPY", "SPY.csv"), ("^VIX", "_idx_VIX.csv"), ("QQQ", "QQQ.csv")]:
        p = GLOBAL_DATA_CACHE / "d1" / fname
        p_alt = Path(r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\cache") / fname
        df = None
        for cand in (p, p_alt):
            if cand.exists():
                try:
                    df = pd.read_csv(cand)
                    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
                    break
                except Exception:
                    df = None
        if df is None or len(df) < 2000:
            df = fetch_yfinance_history(sym, interval="1d", start="2004-01-01")
            if df is not None:
                df.to_csv(p, index=False)
        out[sym] = df
    return out["SPY"], out["^VIX"], out["QQQ"]


def load_strategy_market_data(strats: List[PortfolioStrategy]) -> Dict[str, Dict]:
    """Carga OHLCV D1 y precomputa features causales sin duplicar entre estrategias del mismo símbolo."""
    catalog = {s.symbol: s for s in build_asset_catalog()}
    asset_data: Dict[str, Dict] = {}
    seen: set = set()
    for st in strats:
        if st.symbol in seen:
            continue
        seen.add(st.symbol)
        spec = catalog.get(st.symbol)
        if spec is None:
            spec = AssetSpec(symbol=st.symbol, yf_symbol=st.symbol, asset_class=st.asset_class, cost_bps=st.cost_bps)
        df = load_asset_daily(spec, force_refresh=False)
        if df is not None and len(df) >= 350:
            bundle = compute_features_and_outcomes(
                df["open"].values, df["high"].values, df["low"].values,
                df["close"].values, df["volume"].values, cost_bps=st.cost_bps,
            )
            asset_data[st.symbol] = {"df": df, "bundle": bundle}
    return asset_data


def _prepare_calendar_and_macro(
    asset_data: Dict[str, Dict],
    strats: List[PortfolioStrategy],
    macro_dates: np.ndarray,
    spy_above_sma200: np.ndarray,
    spy_ret20: np.ndarray,
    vix_close: np.ndarray,
    use_union_calendar: bool,
    oos_start_str: str = "2017-01-03",
) -> Tuple[np.ndarray, Dict[pd.Timestamp, int], np.ndarray, np.ndarray, np.ndarray]:
    oos_start = pd.Timestamp(oos_start_str)
    spy_dt = pd.to_datetime(macro_dates)
    if use_union_calendar:
        all_dt_set = set(spy_dt[spy_dt >= oos_start])
        for st in strats:
            ad = asset_data.get(st.symbol)
            if ad is None:
                continue
            dts = pd.to_datetime(ad["df"]["date"])
            all_dt_set.update(dts[dts >= oos_start])
        cal_dates = np.array(sorted(all_dt_set))
    else:
        cal_dates = spy_dt[spy_dt >= oos_start].values

    macro_df = pd.DataFrame({
        "date": spy_dt,
        "above": spy_above_sma200.astype(bool),
        "ret20": spy_ret20.astype(float),
        "vix": vix_close.astype(float),
    }).drop_duplicates("date").set_index("date").sort_index()
    aligned = macro_df.reindex(pd.to_datetime(cal_dates)).ffill().bfill()
    cal_map = {pd.Timestamp(dt): idx for idx, dt in enumerate(cal_dates)}
    return (
        cal_dates,
        cal_map,
        aligned["above"].values.astype(bool),
        aligned["ret20"].values.astype(float),
        aligned["vix"].values.astype(float),
    )


def simulate_portfolio_mode(
    strats: List[PortfolioStrategy],
    asset_data: Dict[str, Dict],
    macro_dates: np.ndarray,
    spy_above_sma200: np.ndarray,
    spy_ret20: np.ndarray,
    vix_close: np.ndarray,
    mode: str = "A_ORIG",
    initial_capital: float = 10000.0,
    risk_per_trade_pct: float = 1.5,
    max_pos_notional_pct: float = 20.0,
    max_open_positions: int = 12,
    max_leverage: float = 1.8,
    use_union_calendar: bool = False,
    cost_multiplier: float = 1.0,
) -> Dict:
    """
    Simulador diario cronológico multi-activo sobre ventana estrictamente OOS
    (cada estrategia solo opera desde su propio `oos1_start_date`).
    """
    use_hybrid_exit = mode in ("B_HYBRID_V4", "C_HYBRID_MACRO")
    use_macro_filter = mode in ("C_HYBRID_MACRO", "D_ORIG_MACRO")

    cal_dates, _, cal_above, cal_ret20, cal_vix = _prepare_calendar_and_macro(
        asset_data, strats, macro_dates, spy_above_sma200, spy_ret20, vix_close, use_union_calendar
    )
    n_days = len(cal_dates)

    strat_lookup: Dict[str, Dict] = {}
    for st in strats:
        ad = asset_data.get(st.symbol)
        if ad is None:
            continue
        df = ad["df"]
        bundle = ad["bundle"]
        mask = evaluate_rule_mask(bundle["features"], st.params, st.ops, st.active)
        close = bundle["close"]
        ema10 = pd.Series(close).ewm(span=10, adjust=False).mean().values
        ret20 = np.zeros(len(close), dtype=np.float64)
        ret20[20:] = (close[20:] - close[:-20]) / np.maximum(close[:-20], 1e-12)
        date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(df["date"])}
        strat_lookup[st.uid] = {
            "strat": st,
            "mask": mask,
            "open": bundle["open"],
            "high": bundle["high"],
            "low": bundle["low"],
            "close": close,
            "atr": bundle["atr"],
            "ema10": ema10,
            "ret20": ret20,
            "date_to_idx": date_to_idx,
            "oos_start": pd.Timestamp(st.oos1_start_date),
            "cooldown_until": pd.Timestamp("1990-01-01"),
        }

    cash = initial_capital
    equity_curve = np.zeros(n_days, dtype=np.float64)
    open_pos: List[Dict] = []
    pending_orders: List[Dict] = []
    closed_trades: List[Dict] = []

    for d_i in range(n_days):
        today = pd.Timestamp(cal_dates[d_i])

        # 1. Ejecutar órdenes pendientes en Open[hoy]
        for ord_ in pending_orders:
            st = ord_["strat"]
            sdata = strat_lookup.get(st.uid)
            if sdata is None:
                continue
            idx_t = sdata["date_to_idx"].get(today)
            if idx_t is None:
                continue
            if any(p["uid"] == st.uid or p["mt5"] == st.mt5_symbol for p in open_pos):
                continue
            if len(open_pos) >= max_open_positions:
                continue

            entry_p = float(sdata["open"][idx_t])
            if entry_p <= 1e-9:
                continue

            cur_eq = cash + sum(
                p["shares"] * (float(strat_lookup[p["uid"]]["close"][strat_lookup[p["uid"]]["date_to_idx"].get(today, p["last_idx"])]) - p["entry_p"]) * p["dir"]
                + p["margin_used"]
                for p in open_pos
            )
            cur_used = sum(p["margin_used"] for p in open_pos)
            max_allowed_notional = cur_eq * max_leverage - cur_used

            atr_sig = float(ord_["atr_sig"])
            if use_hybrid_exit:
                sl_dist = 1.8 * atr_sig
            elif st.exit_profile["exit_type"] == 1:
                sl_dist = st.exit_profile["sl"] * atr_sig
            else:
                sl_dist = 2.0 * atr_sig

            risk_pct_dist = max(sl_dist / entry_p, 0.008)
            risk_usd = cur_eq * (risk_per_trade_pct / 100.0)
            # Cripto: limitar nocional al 12% para controlar saltos de fin de semana
            cap_pct = 12.0 if st.asset_class == "CRYPTO" else max_pos_notional_pct
            notional = min(risk_usd / risk_pct_dist, cur_eq * (cap_pct / 100.0), max_allowed_notional)
            if notional < 100.0 or cash < notional * 0.2:
                continue

            shares = notional / entry_p
            eff_cost_bps = st.cost_bps * cost_multiplier
            fee_open = notional * (eff_cost_bps / 20000.0)
            cash -= (notional + fee_open)

            sl_p = (entry_p - sl_dist) if st.direction == 1 else (entry_p + sl_dist)
            if use_hybrid_exit:
                tp1_p = (entry_p + 2.0 * sl_dist) if st.direction == 1 else (entry_p - 2.0 * sl_dist)
                max_hold = 40
            elif st.exit_profile["exit_type"] == 1:
                tp1_p = (entry_p + st.exit_profile["tp"] * atr_sig) if st.direction == 1 else (entry_p - st.exit_profile["tp"] * atr_sig)
                max_hold = int(st.exit_profile["hold"])
            else:
                tp1_p = 0.0
                max_hold = int(st.exit_profile["hold"])

            open_pos.append({
                "uid": st.uid,
                "symbol": st.symbol,
                "mt5": st.mt5_symbol,
                "strat": st,
                "dir": st.direction,
                "entry_date": today,
                "entry_p": entry_p,
                "shares": shares,
                "init_shares": shares,
                "margin_used": notional,
                "sl_p": sl_p,
                "tp1_p": tp1_p,
                "tp1_hit": False,
                "be_active": False,
                "bars_held": 0,
                "max_hold": max_hold,
                "last_idx": idx_t,
                "realized_partial": -fee_open,
                "cost_half": eff_cost_bps / 20000.0,
            })

        pending_orders = []

        # 2. Gestionar salidas en barra [hoy]
        still_open = []
        for pos in open_pos:
            sdata = strat_lookup[pos["uid"]]
            idx_t = sdata["date_to_idx"].get(today)
            if idx_t is None:
                still_open.append(pos)
                continue

            pos["last_idx"] = idx_t
            pos["bars_held"] += 1
            o_p = float(sdata["open"][idx_t])
            h_p = float(sdata["high"][idx_t])
            l_p = float(sdata["low"][idx_t])
            c_p = float(sdata["close"][idx_t])
            ema10_p = float(sdata["ema10"][idx_t])
            st = pos["strat"]
            d = pos["dir"]
            cost_half = pos["cost_half"]

            closed_now = False
            exit_p = c_p
            reason = "TIME"

            if use_hybrid_exit:
                if d == 1:
                    if o_p <= pos["sl_p"]:
                        exit_p, reason, closed_now = o_p, "SL/BE_GAP", True
                    elif l_p <= pos["sl_p"]:
                        exit_p, reason, closed_now = pos["sl_p"], "SL/BE", True
                    elif not pos["tp1_hit"] and h_p >= pos["tp1_p"]:
                        part_sh = pos["shares"] * 0.5
                        fee_p = (part_sh * pos["tp1_p"]) * cost_half
                        pnl_p = (pos["tp1_p"] - pos["entry_p"]) * part_sh - fee_p
                        cash += pos["entry_p"] * part_sh + pnl_p
                        pos["shares"] -= part_sh
                        pos["margin_used"] -= pos["entry_p"] * part_sh
                        pos["realized_partial"] += pnl_p
                        pos["tp1_hit"] = True
                        pos["be_active"] = True
                        pos["sl_p"] = pos["entry_p"] * 1.0005
                else:
                    if o_p >= pos["sl_p"]:
                        exit_p, reason, closed_now = o_p, "SL/BE_GAP", True
                    elif h_p >= pos["sl_p"]:
                        exit_p, reason, closed_now = pos["sl_p"], "SL/BE", True
                    elif not pos["tp1_hit"] and l_p <= pos["tp1_p"]:
                        part_sh = pos["shares"] * 0.5
                        fee_p = (part_sh * pos["tp1_p"]) * cost_half
                        pnl_p = (pos["entry_p"] - pos["tp1_p"]) * part_sh - fee_p
                        cash += pos["entry_p"] * part_sh + pnl_p
                        pos["shares"] -= part_sh
                        pos["margin_used"] -= pos["entry_p"] * part_sh
                        pos["realized_partial"] += pnl_p
                        pos["tp1_hit"] = True
                        pos["be_active"] = True
                        pos["sl_p"] = pos["entry_p"] * 0.9995

                if not closed_now and pos["be_active"] and pos["bars_held"] >= 4:
                    if (d == 1 and c_p < ema10_p) or (d == -1 and c_p > ema10_p):
                        exit_p, reason, closed_now = c_p, "EMA10_TRAIL", True
                if not closed_now and pos["bars_held"] >= pos["max_hold"]:
                    exit_p, reason, closed_now = c_p, "TIME_40D", True
            else:
                if st.exit_profile["exit_type"] == 1:
                    if d == 1:
                        if o_p <= pos["sl_p"]:
                            exit_p, reason, closed_now = o_p, "SL_GAP", True
                        elif o_p >= pos["tp1_p"]:
                            exit_p, reason, closed_now = o_p, "TP_GAP", True
                        elif l_p <= pos["sl_p"]:
                            exit_p, reason, closed_now = pos["sl_p"], "SL", True
                        elif h_p >= pos["tp1_p"]:
                            exit_p, reason, closed_now = pos["tp1_p"], "TP", True
                    else:
                        if o_p >= pos["sl_p"]:
                            exit_p, reason, closed_now = o_p, "SL_GAP", True
                        elif o_p <= pos["tp1_p"]:
                            exit_p, reason, closed_now = o_p, "TP_GAP", True
                        elif h_p >= pos["sl_p"]:
                            exit_p, reason, closed_now = pos["sl_p"], "SL", True
                        elif l_p <= pos["tp1_p"]:
                            exit_p, reason, closed_now = pos["tp1_p"], "TP", True
                if not closed_now and pos["bars_held"] >= pos["max_hold"]:
                    exit_p, reason, closed_now = c_p, "TIME_H", True

            if closed_now:
                fee_c = (pos["shares"] * exit_p) * cost_half
                pnl_rem = ((exit_p - pos["entry_p"]) * d) * pos["shares"] - fee_c
                cash += pos["margin_used"] + pnl_rem
                tot_pnl = pos["realized_partial"] + pnl_rem
                closed_trades.append({
                    "uid": st.uid,
                    "symbol": st.symbol,
                    "mt5": st.mt5_symbol,
                    "asset_class": st.asset_class,
                    "dir": st.exec_direction,
                    "entry_date": str(pos["entry_date"])[:10],
                    "exit_date": str(today)[:10],
                    "bars": pos["bars_held"],
                    "reason": reason,
                    "pnl_usd": round(tot_pnl, 2),
                    "ret_pct": round((tot_pnl / (pos["init_shares"] * pos["entry_p"])) * 100.0, 2),
                })
                sdata["cooldown_until"] = today
            else:
                still_open.append(pos)

        open_pos = still_open

        # 3. Mark-to-market al cierre
        mtm = 0.0
        for pos in open_pos:
            sdata = strat_lookup[pos["uid"]]
            c_p = float(sdata["close"][pos["last_idx"]])
            mtm += pos["margin_used"] + ((c_p - pos["entry_p"]) * pos["dir"]) * pos["shares"]
        equity_curve[d_i] = cash + mtm

        # 4. Señales al cierre para Open[mañana]
        is_bull_spy = bool(cal_above[d_i])
        cur_vix = float(cal_vix[d_i])
        cur_spy_r20 = float(cal_ret20[d_i])
        for st in strats:
            sdata = strat_lookup.get(st.uid)
            if sdata is None or today < sdata["oos_start"] or today <= sdata["cooldown_until"]:
                continue
            if any(p["uid"] == st.uid or p["mt5"] == st.mt5_symbol for p in open_pos):
                continue
            idx_t = sdata["date_to_idx"].get(today)
            if idx_t is None or idx_t < 60 or not sdata["mask"][idx_t]:
                continue

            if use_macro_filter:
                if st.direction == 1:
                    if not is_bull_spy:
                        rs_pos = float(sdata["ret20"][idx_t]) > cur_spy_r20
                        panic_ok = cur_vix >= 32.0
                        if not (rs_pos or panic_ok):
                            continue
                else:
                    if is_bull_spy and cur_vix < 16.0:
                        continue

            pending_orders.append({
                "uid": st.uid,
                "symbol": st.symbol,
                "strat": st,
                "atr_sig": float(sdata["atr"][idx_t]),
            })

    eq = equity_curve
    daily_rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    years = max((pd.Timestamp(cal_dates[-1]) - pd.Timestamp(cal_dates[0])).days / 365.25, 0.5) if n_days > 1 else 1.0
    periods_per_year = (len(daily_rets) / years) if use_union_calendar else 252.0

    mean_d = float(daily_rets.mean()) if len(daily_rets) > 1 else 0.0
    std_d = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 1e-9
    sharpe = float((mean_d / std_d) * np.sqrt(periods_per_year)) if std_d > 1e-12 else 0.0

    neg_d = daily_rets[daily_rets < 0.0]
    down_std = float(np.sqrt(np.mean(neg_d ** 2))) if len(neg_d) > 0 else 1e-9
    sortino = float((mean_d / down_std) * np.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0

    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / np.maximum(peak, 1e-9)).max() * 100.0)
    tot_ret = float((eq[-1] / initial_capital - 1.0) * 100.0)
    cagr = float(((eq[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0) if eq[-1] > 0 else -100.0
    calmar = float(cagr / max(max_dd, 1.0))

    pnls = np.array([t["pnl_usd"] for t in closed_trades], dtype=np.float64)
    n_tr = len(pnls)
    wr = float((pnls > 0).mean() * 100.0) if n_tr > 0 else 0.0
    gw = float(pnls[pnls > 0].sum()) if n_tr > 0 else 0.0
    gl = float(-pnls[pnls < 0].sum()) if n_tr > 0 else 0.0
    pf = float(gw / gl) if gl > 1e-9 else 9.99

    return {
        "mode": mode,
        "dates": [str(pd.Timestamp(d))[:10] for d in cal_dates],
        "equity_curve": np.round(eq, 2).tolist(),
        "daily_rets": daily_rets,
        "final_equity": round(float(eq[-1]), 2),
        "tot_ret_pct": round(tot_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "n_trades": int(n_tr),
        "win_rate_pct": round(wr, 2),
        "pf": round(pf, 3),
        "closed_trades": closed_trades,
    }


def compute_benchmark_and_regime_metrics(
    res: Dict,
    df_qqq: pd.DataFrame,
    oos_start_str: str = "2017-01-03",
) -> Dict:
    """Calcula correlación contra QQQ (en sesiones reales de QQQ) y retornos Bear 2022 / Covid 2020."""
    q_df = df_qqq[df_qqq["date"] >= pd.Timestamp(oos_start_str)].copy()
    q_df["d_str"] = q_df["date"].dt.strftime("%Y-%m-%d")
    eq_df = pd.DataFrame({"d_str": res["dates"], "eq": res["equity_curve"]}).drop_duplicates("d_str")
    merged = pd.merge(q_df[["d_str", "close"]], eq_df, on="d_str", how="inner").sort_values("d_str")

    corr_qqq = 0.0
    if len(merged) > 30:
        r_eq = merged["eq"].pct_change().dropna().values
        r_qq = merged["close"].pct_change().dropna().values
        n = min(len(r_eq), len(r_qq))
        if n > 20 and np.std(r_eq[:n]) > 1e-12 and np.std(r_qq[:n]) > 1e-12:
            corr_qqq = float(np.corrcoef(r_eq[:n], r_qq[:n])[0, 1])

    dates_arr = pd.to_datetime(res["dates"])
    eq_arr = np.array(res["equity_curve"])
    b22 = (dates_arr >= pd.Timestamp("2022-01-03")) & (dates_arr <= pd.Timestamp("2022-12-30"))
    c20 = (dates_arr >= pd.Timestamp("2020-02-19")) & (dates_arr <= pd.Timestamp("2020-03-23"))
    ret22 = float((eq_arr[b22][-1] / eq_arr[b22][0] - 1.0) * 100.0) if b22.any() else 0.0
    ret20 = float((eq_arr[c20][-1] / eq_arr[c20][0] - 1.0) * 100.0) if c20.any() else 0.0

    return {
        "corr_qqq": round(corr_qqq, 3),
        "ret_2022_bear_pct": round(ret22, 2),
        "ret_2020_covid_pct": round(ret20, 2),
    }


def strategy_to_dict(s: PortfolioStrategy, core_selected: bool = True) -> Dict:
    return {
        "uid": s.uid,
        "symbol": s.symbol,
        "mt5_symbol": s.mt5_symbol,
        "inverse_mt5": s.inverse_mt5,
        "exec_direction": s.exec_direction,
        "proxy_group": s.proxy_group,
        "asset_class": s.asset_class,
        "quality_score": s.quality_score,
        "cycle": s.cycle,
        "snooping_tier": s.snooping_tier,
        "core_selected": core_selected,
        "direction": "LONG" if s.direction == 1 else "SHORT",
        "exit_profile": s.exit_profile,
        "rule": s.rule_desc,
        "conditions": [
            {"idx": int(i), "op": ">=" if s.ops[i] >= 0 else "<=", "threshold": float(s.params[i])}
            for i in range(5) if s.active[i]
        ],
        "cost_bps": s.cost_bps,
        "oos1_start_date": s.oos1_start_date,
        "n_oos": s.n_oos,
        "pf_oos": s.pf_oos,
        "sharpe_oos": s.sharpe_oos,
        "mtf_score": s.mtf_score,
    }
