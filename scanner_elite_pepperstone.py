#!/usr/bin/env python3
"""Scanner Diario/H4 Unificado Pepperstone MT5 (V3 Zero-Snooping + Cartera Maestra V2)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from config import FEATURE_NAMES
from data_manager import fetch_yfinance_history
from features import compute_features_and_outcomes, evaluate_rule_mask
from pepperstone_catalog import PepAsset, load_pepperstone_d1, load_pepperstone_h4

BASE_DIR = Path(r"C:\cTraderLogs\PROYECTO_QUANT_GPU_ENGINE")
V3_JSON = BASE_DIR / "v3_pepperstone_verified.json"
EQ_JSON = BASE_DIR / "portfolio_elite_pepperstone.json"
MACRO_JSON = BASE_DIR / "portfolio_macro_pepperstone.json"
OUT_TXT = BASE_DIR / "SENALES_ELITE_MANANA.txt"


def _to_yf_symbol(sym: str) -> str:
    if sym.endswith(".B"):
        return sym[:-2] + "-B"
    if sym.endswith(".A"):
        return sym[:-2] + "-A"
    return sym


def load_unified_strategies(include_extra: bool = False, scope: str = "master") -> List[Dict]:
    """Combina estrategias Fase 1 Equities y Fase 2 Macro sin duplicar subyacentes."""
    combined: List[Dict] = []
    seen_uids: set = set()
    macro_symbols: set = set()

    if scope in ("master", "macro") and MACRO_JSON.exists():
        m_data = json.loads(MACRO_JSON.read_text(encoding="utf-8"))
        for st in m_data.get("strategies", []):
            if not include_extra and not st.get("core_selected", True):
                continue
            uid = st.get("uid") or f"{st['symbol']}_{st['direction']}"
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            macro_symbols.add(st["symbol"])
            st_copy = dict(st)
            st_copy.setdefault("timeframe", "D1")
            st_copy["_portfolio_tag"] = "FASE2_CORE" if st.get("core_selected", True) else "FASE2_EXTRA"
            combined.append(st_copy)

    if scope in ("master", "equities") and EQ_JSON.exists():
        e_data = json.loads(EQ_JSON.read_text(encoding="utf-8"))
        for st in e_data.get("strategies", []):
            if scope == "master" and st["symbol"] in macro_symbols:
                continue
            uid = st.get("uid") or f"{st['symbol']}_{st['direction']}"
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            st_copy = dict(st)
            st_copy.setdefault("exec_direction", "BUY" if st["direction"] == "LONG" else "SELL")
            st_copy.setdefault("inverse_mt5", False)
            st_copy.setdefault("cycle", 0)
            st_copy.setdefault("snooping_tier", "FASE1")
            st_copy.setdefault("timeframe", "D1")
            st_copy["_portfolio_tag"] = "FASE1_EQUITY"
            combined.append(st_copy)

    combined.sort(key=lambda x: x.get("quality_score", 0.0), reverse=True)
    return combined


def load_v3_verified_strategies(max_equities: int = 80, min_vault_pf: float = 1.15) -> List[Dict]:
    """Carga estrategias V3 verificadas que además mantuvieron `Vault PF >= min_vault_pf`."""
    if not V3_JSON.exists():
        return []
    v3 = json.loads(V3_JSON.read_text(encoding="utf-8"))
    out: List[Dict] = []

    for rule_group_key, tf_label in (("canonical_d1_rules", "D1"), ("canonical_h4_rules", "H4")):
        for r in v3.get(rule_group_key, []):
            vlt_pf = float(r.get("blind_vault", {}).get("pf", 0.0))
            tst_pf = float(r.get("test", {}).get("pf", 0.0))
            if vlt_pf < min_vault_pf:
                continue
            assets = r.get("assets", [])
            if r["asset_class"] == "EQUITY_US" and tf_label == "D1" and len(assets) > max_equities:
                assets = assets[:max_equities]
            for a in assets:
                mt5 = a["mt5_symbol"]
                out.append({
                    "symbol": a["yf_symbol"],
                    "yf_symbol": a["yf_symbol"],
                    "mt5_symbol": mt5,
                    "binance_symbol": f"{mt5[:-3]}USDT" if r["asset_class"] == "CRYPTO" and mt5.endswith("USD") else "",
                    "asset_class": r["asset_class"],
                    "timeframe": tf_label,
                    "direction": r["direction"],
                    "exec_direction": "BUY" if r["direction"] == "LONG" else "SELL",
                    "inverse_mt5": False,
                    "cost_bps": float(a["cost_bps"]),
                    "exit_profile": r["exit_profile"],
                    "conditions": r["conditions"],
                    "rule": r["description"],
                    "quality_score": round(vlt_pf * 50.0, 1),
                    "_portfolio_tag": f"V3_{tf_label}_POOLED (TestPF={tst_pf:.2f}/VaultPF={vlt_pf:.2f})",
                })

    for key, tf_label in (("fdr_d1_strategies", "D1"), ("fdr_h4_strategies", "H4")):
        for s in v3.get(key, []):
            if float(s.get("vault_pf", 0.0)) < min_vault_pf:
                continue
            out.append({
                "symbol": s["yf_symbol"],
                "yf_symbol": s["yf_symbol"],
                "mt5_symbol": s["mt5_symbol"],
                "asset_class": s["asset_class"],
                "timeframe": tf_label,
                "direction": s["direction"],
                "exec_direction": "BUY" if s["direction"] == "LONG" else "SELL",
                "inverse_mt5": False,
                "cost_bps": float(s["cost_bps"]),
                "exit_profile": s["exit_profile"],
                "conditions": s["conditions"],
                "rule": s["rule"],
                "quality_score": round(float(s.get("vault_pf", 1.0)) * 50.0, 1),
                "_portfolio_tag": f"V3_{tf_label}_FDR (q={s.get('bh_q', 1.0):.3f})",
            })
    return out


def _evaluate_hits(
    st: Dict,
    df,
    lookback: int,
    skip_today_forming: bool,
    today_str: str,
) -> List[str]:
    if df is None or len(df) < 70:
        return []
    tf = st.get("timeframe", "D1")
    if skip_today_forming and tf == "D1" and str(df["date"].iloc[-1])[:10] == today_str and len(df) > 71:
        df = df.iloc[:-1].reset_index(drop=True)

    bundle = compute_features_and_outcomes(
        df["open"].values, df["high"].values, df["low"].values,
        df["close"].values, df["volume"].values, cost_bps=st["cost_bps"],
    )
    params = np.zeros(5, dtype=np.float32)
    ops = np.ones(5, dtype=np.int8)
    active = np.zeros(5, dtype=np.int8)
    for c in st["conditions"]:
        idx = int(c["idx"])
        params[idx] = float(c["threshold"])
        ops[idx] = 1 if c["op"] == ">=" else -1
        active[idx] = 1
    if not bundle["has_volume"]:
        active[0] = 0
        if active.sum() == 0:
            return []

    mask = evaluate_rule_mask(bundle["features"], params, ops, active)
    look_start = max(60, len(df) - max(1, lookback))
    hits: List[str] = []
    sym = st["symbol"]

    for bar_i in range(look_start, len(df)):
        if not mask[bar_i]:
            continue
        bar_date = str(df["date"].iloc[bar_i])[:16]
        forming_note = " [VELA EN CURSO]" if bar_date[:10] == today_str else ""
        c_p = float(bundle["close"][bar_i])
        atr_p = float(bundle["atr"][bar_i])
        atr_pct = (atr_p / max(c_p, 1e-9)) * 100.0
        exec_dir = st.get("exec_direction") or ("BUY" if st["direction"] == "LONG" else "SELL")
        inv_note = f" [INVERSA desde {sym} {st['direction']}]" if st.get("inverse_mt5") else f" ({sym})"

        prof = st["exit_profile"]
        if prof["exit_type"] == 1:
            sl_pct = prof["sl"] * atr_pct
            tp_pct = prof["tp"] * atr_pct
            exit_info = f"SL={prof['sl']}ATR (-{sl_pct:.2f}%) | TP={prof['tp']}ATR (+{tp_pct:.2f}%) | MaxHold={prof['hold']} velas {tf}"
        else:
            exit_info = f"Salida por Horizonte Fijo: {prof['hold']} barras {tf} ({prof['name']})"

        feat_vals = " | ".join(
            f"{FEATURE_NAMES[c['idx']]}={bundle['features'][c['idx'], bar_i]:.2f}"
            for c in st["conditions"]
        )
        hits.append(
            f"* [{tf}] [{exec_dir:4s} MT5: {st['mt5_symbol']:10s}]{inv_note} | {st['_portfolio_tag']}\n"
            f"  -> Barra: {bar_date}{forming_note} | Cierre={c_p:.4f} | ATR14={atr_p:.4f} ({atr_pct:.2f}%)\n"
            f"  -> {exit_info}\n"
            f"  -> Valores: {feat_vals}\n"
            f"  -> Regla: {st['rule']}"
        )
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Scanner Diario/H4 Unificado Pepperstone MT5")
    parser.add_argument("--all", action="store_true", help="Incluye estrategias Macro EXTRA en modo V2")
    parser.add_argument("--scope", choices=["v3", "master", "macro", "equities"], default="v3")
    parser.add_argument("--lookback", type=int, default=1, help="Evaluar últimos N cierres por activo (default 1)")
    parser.add_argument("--skip-today-forming", action="store_true", help="Omite la barra D1 de hoy si está en curso")
    parser.add_argument("--refresh", action="store_true", help="Fuerza descarga reciente antes de escanear")
    args = parser.parse_args()

    if args.scope == "v3":
        strats = load_v3_verified_strategies(max_equities=100)
    else:
        strats = load_unified_strategies(include_extra=args.all, scope=args.scope)

    if not strats:
        print("No se encontraron estrategias verificadas para el scope seleccionado.")
        return

    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    lines = [
        "=" * 94,
        f"SCANNER PEPPERSTONE MT5 ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        f"Scope={args.scope.upper()} | Evaluaciones={len(strats)} | Temporalidades: D1 + H4",
        "=" * 94,
    ]
    df_cache: Dict[tuple, object] = {}

    if args.scope == "v3":
        # Carga paralela desde caché/actualización V3 D1 + H4
        tasks = {}
        with ThreadPoolExecutor(max_workers=10) as pool:
            for st in strats:
                tf = st["timeframe"]
                key = (st["mt5_symbol"], tf)
                if key in tasks:
                    continue
                pa = PepAsset(
                    mt5_symbol=st["mt5_symbol"],
                    yf_symbol=st["yf_symbol"],
                    asset_class=st["asset_class"],
                    cost_bps=st["cost_bps"],
                    binance_symbol=st.get("binance_symbol", ""),
                )
                ref_days = 0.01 if args.refresh else (1.5 if tf == "H4" else 3.0)
                fn = load_pepperstone_h4 if tf == "H4" else load_pepperstone_d1
                tasks[key] = pool.submit(fn, pa, ref_days)
            for key, fut in tasks.items():
                try:
                    df_cache[key] = fut.result()
                except Exception:
                    df_cache[key] = None
    else:
        for st in strats:
            key = (st["symbol"], "D1")
            if key not in df_cache:
                df_cache[key] = fetch_yfinance_history(_to_yf_symbol(st["symbol"]), interval="1d", period="6mo")

    hits: List[str] = []
    priority_cls = {"INDEX": 0, "ETF_US": 1, "COMMODITY": 2, "CRYPTO": 3, "BOND": 4, "FOREX": 5, "EQUITY_US": 6}
    ordered_strats = sorted(strats, key=lambda x: (priority_cls.get(x.get("asset_class", ""), 9), -x.get("quality_score", 0.0)))
    for st in ordered_strats:
        key = (st["mt5_symbol"], st["timeframe"]) if args.scope == "v3" else (st["symbol"], "D1")
        df = df_cache.get(key)
        hits.extend(_evaluate_hits(st, df, args.lookback, args.skip_today_forming, today_str))

    if hits:
        lines.append(f"SENALES DETECTADAS ({len(hits)}):")
        lines.extend(hits[:40])
        if len(hits) > 40:
            lines.append(f"... y {len(hits) - 40} señales adicionales de acciones .US")
    else:
        lines.append("Sin señales activas en los cierres evaluados (0 órdenes nuevas).")

    lines.append("=" * 94)
    txt = "\n".join(lines)
    print(txt, flush=True)
    OUT_TXT.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
