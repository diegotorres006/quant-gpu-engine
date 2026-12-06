"""
V3.0 Motor Científico Pepperstone-Only (Estrictamente H4 y D1 | Anti-Coincidencias):
  1. Catálogo 100% Pepperstone MT5 (CFDs FX, Índices, Metales, Commodities, Crypto, ETFs, Acciones).
  2. Solo 2 temporalidades permitidas: D1 (1 día) y H4 (4 horas).
  3. División de 4 bloques con Caja Fuerte Ciega (BLIND VAULT) jamás vista durante optimización.
  4. Experimento A: Descubrimiento POOLED UNIVERSAL (0 parámetros por ticker) + verificación cruzada D1 <-> H4.
  5. Experimento B: Barrido 1-SHOT con Meseta + Deflated Sharpe Ratio (DSR) + Benjamini-Hochberg FDR vs Control PLACEBO.
  6. Experimento C: Backtest de portafolio estrictamente dentro del BLIND VAULT nunca tocado + stress 2x costes.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from anti_snooping_stats import (
    benjamini_hochberg_fdr,
    compute_4block_splits,
    compute_deflated_sharpe_ratio,
    discover_pooled_universal_rules,
    eval_rule_on_slice_nb,
)
from config import BASE_DIR, EngineConfig, FEATURE_NAMES
from data_manager import AssetSpec, passes_liquidity_filter
from features import EXIT_PROFILES, compute_features_and_outcomes, evaluate_rule_mask
from gpu_engine import CudaQuantAccelerator, compute_trade_stats
from pepperstone_catalog import PepAsset, build_pepperstone_universe, preload_pepperstone_datasets

V3_JSON = BASE_DIR / "v3_pepperstone_verified.json"
V3_HTML = BASE_DIR / "v3_anti_snooping_report.html"

TOP_LIQUID_US_FOR_H4 = {
    "AAPL.US", "MSFT.US", "NVDA.US", "AMZN.US", "GOOGL.US", "META.US", "TSLA.US",
    "JPM.US", "V.US", "MA.US", "UNH.US", "LLY.US", "AVGO.US", "XOM.US", "CVX.US",
    "WMT.US", "PG.US", "KO.US", "PEP.US", "COST.US", "HD.US", "NFLX.US", "AMD.US",
    "ORCL.US", "CRM.US", "ADBE.US", "BAC.US", "MRK.US", "ABBV.US", "CAT.US",
}


def _prepare_prepared_records(
    assets: List[PepAsset],
    df_map: Dict[str, pd.DataFrame],
    tf_label: str,
) -> List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]]:
    """Precalcula features causales y splits de 4 bloques (con BLIND VAULT sellado) por activo."""
    records: List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]] = []
    min_bars = 1200 if tf_label == "D1" else 900
    purge = 15 if tf_label == "D1" else 20

    for a in assets:
        df = df_map.get(a.mt5_symbol)
        if df is None or len(df) < min_bars:
            continue

        # Filtro mínimo de liquidez para acciones
        if a.asset_class in ("EQUITY_US", "EQUITY_INTL") and tf_label == "D1":
            spec = AssetSpec(a.mt5_symbol, a.yf_symbol, "EQUITY_US", a.cost_bps)
            if not passes_liquidity_filter(df, spec, min_daily_bars=1200, min_crypto_bars=900, min_dollar_volume_usd=3_500_000.0):
                continue

        # Determinar fecha fija del Blind Vault para alinear portafolios ciegos
        if tf_label == "D1":
            vault_date = "2023-10-01" if len(df) >= 2200 else None
        else:
            # Crypto Binance H4 tiene ~15k-20k barras desde 2017 -> Blind Vault fijo 2 años reales!
            vault_date = "2024-11-01" if (a.asset_class == "CRYPTO" and len(df) >= 8000) else None

        splits = compute_4block_splits(
            df["date"],
            warmup_bars=60,
            purge_bars=purge,
            vault_start_date=vault_date,
            vault_fraction=0.22,
            min_total_bars=min_bars,
            min_block_bars=150 if tf_label == "H4" else 140,
        )
        if splits is None:
            continue

        bundle = compute_features_and_outcomes(
            df["open"].values, df["high"].values, df["low"].values,
            df["close"].values, df["volume"].values, cost_bps=a.cost_bps,
        )
        records.append((a, df, bundle, splits))
    return records


def _group_by_class(records: List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]]) -> Dict[str, List]:
    groups: Dict[str, List] = defaultdict(list)
    for a, df, b, sp in records:
        groups[a.asset_class].append((a.mt5_symbol, df, b, sp))
    return dict(groups)


def cross_timeframe_evaluate_rule(
    rule: Dict,
    target_records: List[Tuple[str, pd.DataFrame, Dict, Dict[str, int]]],
    use_slice: str = "full",
) -> Dict:
    """Evalúa una regla descubierta en D1 directamente en H4 (o viceversa) sin reoptimizar parámetros."""
    if not target_records:
        return {"available": False, "n": 0, "pf": 0.0, "pos_assets": 0, "total_assets": 0}

    p = np.asarray(rule["params"], dtype=np.float32)
    o = np.asarray(rule["ops"], dtype=np.int8)
    a_mask = np.asarray(rule["active"], dtype=np.int8)
    direction = int(rule["dir_int"])
    prof_id = int(rule["profile_id"])
    prof = EXIT_PROFILES[prof_id]

    all_r, all_h = [], []
    pos_assets = 0
    for sym, df_t, b, sp in target_records:
        a_use = a_mask.copy()
        if not b["has_volume"]:
            a_use[0] = 0
            if a_use.sum() == 0:
                continue
        if use_slice == "vault":
            rs, _, _, hs = eval_rule_on_slice_nb(b, sp, "vault", p, o, a_use, direction, prof_id)
        elif use_slice == "prevault":
            rs, _, _, hs = eval_rule_on_slice_nb(
                b, {"is_start": sp["is_start"], "is_end": sp["test_end"]}, "is", p, o, a_use, direction, prof_id
            )
        else:
            rs, _, _, hs = eval_rule_on_slice_nb(
                b, {"is_start": 60, "is_end": len(df_t) - 2}, "is", p, o, a_use, direction, prof_id
            )
        if len(rs) > 0:
            all_r.append(rs)
            all_h.append(hs)
            if rs.sum() > 0:
                pos_assets += 1

    if not all_r:
        return {"available": False, "n": 0, "pf": 0.0, "pos_assets": 0, "total_assets": len(target_records)}
    st = compute_trade_stats(np.concatenate(all_r), np.concatenate(all_h))
    st["available"] = True
    st["pos_assets"] = int(pos_assets)
    st["total_assets"] = int(len(target_records))
    return st


def run_one_shot_per_ticker_fdr(
    records: List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]],
    tf_label: str,
    gpu_acc: CudaQuantAccelerator,
    seed_base: int = 20261201,
) -> Dict:
    """
    Experimento B (1-SHOT estricto + DSR + Benjamini-Hochberg FDR vs Control Placebo):
      1. En IS: GPU prueba 16,384 reglas x 16 perfiles (<=4 params) en 1 sola pasada.
      2. En VAL: selecciona 1 único campeón estable por activo (meseta >= 60%, PF_VAL >= 1.15)
         + 1 regla PLACEBO que ganó por ruido en IS pero sin validación estricta.
      3. En TEST (1 vez): mide p-perm GPU, DSR (M_eff=250) y aplica BH-FDR sobre TODOS los activos evaluados.
      4. En BLIND VAULT (nunca visto): compara Grupo Aprobado FDR+DSR vs Grupo Rechazado vs Placebo.
    """
    tested_records: List[Dict] = []
    placebo_records: List[Dict] = []

    print(f"\n[{tf_label} 1-SHOT FDR] Evaluando {len(records)} activos Pepperstone (1 sola pasada IS -> VAL -> TEST)...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as cpu_pool:
        for idx, (asset, df, bundle, splits) in enumerate(records, 1):
            is_len = splits["is_end"] - splits["is_start"]
            cfg_i = EngineConfig()
            cfg_i.l1_hypotheses_per_asset = 16384
            cfg_i.l1_min_trades_is = max(18, min(38, int(is_len * 0.015)))
            cfg_i.l1_min_pf_is = 1.25
            cfg_i.l1_min_tstat_is = 2.50
            cfg_i.l1_min_winrate_is = 0.34
            cfg_i.l1_max_perm_p_is = 0.012
            cfg_i.l2_min_plateau_ratio = 0.60
            cfg_i.l2_min_wf_folds_pass = 2
            cfg_i.l2_min_wf_pf = 1.10

            # 1. Descubrimiento único en IS
            cands = gpu_acc.loop1_discover_edge(
                bundle, splits["is_start"], splits["is_end"], cfg_i,
                seed=seed_base + idx * 17, cycle=1, cpu_pool=cpu_pool,
            )
            if not cands:
                continue

            # Guardar el Top-1 Ingenuo de IS (sin meseta, sin VAL, sin FDR/DSR) como Control Placebo
            c_plac = cands[0]
            if int(c_plac.active.sum()) > 0:
                r_pv, _, _, h_pv = eval_rule_on_slice_nb(
                    bundle, splits, "vault", c_plac.params, c_plac.ops, c_plac.active, c_plac.direction, c_plac.profile_id
                )
                st_pv = compute_trade_stats(r_pv, h_pv)
                placebo_records.append({"symbol": asset.mt5_symbol, "vault": st_pv})

            # 2. Meseta + validación estricta en VAL (jamás toca TEST ni VAULT)
            best_champ = None
            best_score_val = -1.0
            min_val_tr = 10 if (splits["val_end"] - splits["val_start"]) >= 450 else 5
            for c in cands[:6]:
                if int(c.active.sum()) > 4:
                    act_idx = np.flatnonzero(c.active)
                    c.active[act_idx[4:]] = 0
                opt = gpu_acc.loop2_optimize_plateau(bundle, c, splits["is_start"], splits["is_end"], cfg_i)
                if opt is None:
                    continue
                r_val, _, _, h_val = eval_rule_on_slice_nb(
                    bundle, splits, "val", opt.params, opt.ops, opt.active, opt.direction, opt.profile_id
                )
                st_val = compute_trade_stats(r_val, h_val)
                if st_val["n"] >= min_val_tr and st_val["pf"] >= 1.15 and st_val["t_stat"] >= 1.1:
                    sc_val = st_val["t_stat"] * np.log(min(st_val["pf"], 4.0)) * opt.plateau_ratio
                    if sc_val > best_score_val:
                        best_score_val = sc_val
                        best_champ = (opt, st_val)

            if best_champ is None:
                continue

            opt, st_val = best_champ
            # 3. Evaluación única en TEST (con p_perm GPU + DSR + Stress 2x)
            r_tst, e_tst, _, h_tst = eval_rule_on_slice_nb(
                bundle, splits, "test", opt.params, opt.ops, opt.active, opt.direction, opt.profile_id
            )
            st_tst = compute_trade_stats(r_tst, h_tst)
            r_tst2, _, _, h_tst2 = eval_rule_on_slice_nb(
                bundle, splits, "test", opt.params, opt.ops, opt.active, opt.direction, opt.profile_id, cost_mult=2.0
            )
            st_tst2 = compute_trade_stats(r_tst2, h_tst2)

            min_test_tr = 8 if (splits["test_end"] - splits["test_start"]) >= 450 else 5
            if st_tst["n"] >= min_test_tr:
                ret_vec = bundle["ret_long"][opt.profile_id] if opt.direction == 1 else bundle["ret_short"][opt.profile_id]
                t_vec = ret_vec[splits["test_start"]:splits["test_end"]]
                off_t = (e_tst - 1) - splits["test_start"]
                off_t = off_t[(off_t >= 0) & (off_t < len(t_vec))]
                p_perm_test = gpu_acc.gpu_circular_permutation_p(t_vec, off_t, st_tst["t_stat"], n_perms=10000)
                dsr_info = compute_deflated_sharpe_ratio(np.concatenate([
                    eval_rule_on_slice_nb(bundle, splits, "val", opt.params, opt.ops, opt.active, opt.direction, opt.profile_id)[0],
                    r_tst,
                ]), effective_trials=250)
            else:
                p_perm_test = 1.0
                dsr_info = {"dsr": 0.0, "sr_per_trade": 0.0, "sr0_threshold": 0.0, "skew": 0.0, "kurtosis": 3.0}

            # 4. Lectura sellada de BLIND_VAULT solo para auditoría final
            r_vlt, _, _, h_vlt = eval_rule_on_slice_nb(
                bundle, splits, "vault", opt.params, opt.ops, opt.active, opt.direction, opt.profile_id
            )
            st_vlt = compute_trade_stats(r_vlt, h_vlt)

            tested_records.append({
                "asset": asset,
                "df": df,
                "bundle": bundle,
                "splits": splits,
                "cand": opt,
                "val": st_val,
                "test": st_tst,
                "test_2x": st_tst2,
                "p_perm_test": float(p_perm_test),
                "dsr": dsr_info,
                "vault": st_vlt,
                "min_test_tr": min_test_tr,
            })

            if idx % 100 == 0 or idx == len(records):
                print(
                    f"  [{tf_label} 1-SHOT] {idx}/{len(records)} activos | Campeones VAL={len(tested_records)} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    p_all = [r["p_perm_test"] for r in tested_records] + [1.0] * max(0, len(records) - len(tested_records))
    q_all, _ = benjamini_hochberg_fdr(p_all, alpha=0.10)

    # También calcular BH-FDR dentro de cada clase de activo Pepperstone
    cls_totals: Dict[str, int] = defaultdict(int)
    for a, _, _, _ in records:
        cls_totals[a.asset_class] += 1
    cls_indices: Dict[str, List[int]] = defaultdict(list)
    for i, rec in enumerate(tested_records):
        cls_indices[rec["asset"].asset_class].append(i)
    q_class = [1.0] * len(tested_records)
    for cls, idxs in cls_indices.items():
        p_cls = [tested_records[i]["p_perm_test"] for i in idxs] + [1.0] * max(0, cls_totals[cls] - len(idxs))
        qc, _ = benjamini_hochberg_fdr(p_cls, alpha=0.15)
        for pos, orig_i in enumerate(idxs):
            q_class[orig_i] = qc[pos]

    for i, rec in enumerate(tested_records):
        rec["bh_q_value"] = q_all[i]
        rec["bh_q_class"] = q_class[i]
        rec["passed_fdr_dsr"] = bool(
            (rec["bh_q_value"] <= 0.15 or rec["bh_q_class"] <= 0.15)
            and rec["dsr"]["dsr"] >= 0.85
            and rec["test"]["pf"] >= 1.25
            and rec["test_2x"]["pf"] >= 1.10
            and rec["test"]["n"] >= rec["min_test_tr"]
        )

    approved = [r for r in tested_records if r["passed_fdr_dsr"]]
    rejected_test = [r for r in tested_records if not r["passed_fdr_dsr"]]

    # Mostrar Top-8 más significativos estadísticamente en TEST (independiente de si pasaron q<=0.15)
    top_ranked = sorted(tested_records, key=lambda r: (r["p_perm_test"], -r["dsr"]["dsr"]))[:8]

    def _summarize_vault(grp: List[Dict]) -> Dict:
        valid = [g for g in grp if g["vault"]["n"] >= 3]
        if not valid:
            return {"count": 0, "pass_pf110_pct": 0.0, "pass_pf100_pct": 0.0, "median_pf": 0.0, "mean_ret_pct": 0.0}
        pfs = [g["vault"]["pf"] for g in valid]
        means = [g["vault"]["mean_ret_pct"] for g in valid]
        return {
            "count": len(valid),
            "pass_pf110_pct": round(float(np.mean([x >= 1.10 for x in pfs]) * 100.0), 1),
            "pass_pf100_pct": round(float(np.mean([x >= 1.00 for x in pfs]) * 100.0), 1),
            "median_pf": round(float(np.median(pfs)), 3),
            "mean_ret_pct": round(float(np.mean(means)), 3),
        }

    return {
        "total_assets_scanned": len(records),
        "val_champions": len(tested_records),
        "fdr_dsr_approved_count": len(approved),
        "vault_audit": {
            "fdr_dsr_approved": _summarize_vault(approved),
            "val_champions_failed_fdr": _summarize_vault(rejected_test),
            "placebo_is_only": _summarize_vault(placebo_records),
        },
        "top_ranked": top_ranked,
        "approved": approved,
    }


def simulate_vault_portfolio(
    strategies: List[Dict],
    df_map: Dict[str, pd.DataFrame],
    initial_capital: float = 10000.0,
    max_open_positions: int = 12,
    max_pos_pct: float = 18.0,
    risk_pct: float = 1.4,
    cost_mult: float = 1.0,
    tf_label: str = "D1",
    max_per_class: Optional[Dict[str, int]] = None,
) -> Dict:
    """
    Simulador cronológico 100% dentro del BLIND VAULT nunca visto.
    Si es regla Pooled Universal, evalúa sobre su lista exacta de activos asignados;
    si es 1-Shot FDR, opera cada activo en su símbolo MT5 Pepperstone.
    """
    if not strategies:
        return {"final_equity": initial_capital, "cagr_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "n_trades": 0, "win_rate_pct": 0.0, "pf": 0.0}

    # Precomputar lookup por cada par (strat_uid, asset)
    entries_lookup: Dict[str, Dict] = {}
    all_vault_dates: set = set()

    for s_idx, st in enumerate(strategies):
        sym = st["mt5_symbol"]
        df = df_map.get(sym)
        if df is None:
            continue
        bundle = compute_features_and_outcomes(
            df["open"].values, df["high"].values, df["low"].values,
            df["close"].values, df["volume"].values, cost_bps=st["cost_bps"],
        )
        p = np.asarray(st["params"], dtype=np.float32)
        o = np.asarray(st["ops"], dtype=np.int8)
        a_m = np.asarray(st["active"], dtype=np.int8)
        if not bundle["has_volume"]:
            a_m = a_m.copy()
            a_m[0] = 0
            if a_m.sum() == 0:
                continue

        mask = evaluate_rule_mask(bundle["features"], p, o, a_m)
        dts = pd.to_datetime(df["date"])
        v_start = pd.Timestamp(st["vault_start_date"])
        all_vault_dates.update(dts[dts >= v_start])
        uid = f"{s_idx:04d}_{sym}_{st['direction']}"
        entries_lookup[uid] = {
            "mt5": sym,
            "asset_class": st["asset_class"],
            "dir": 1 if st["direction"] == "LONG" else -1,
            "exit_profile": st["exit_profile"],
            "cost_bps": float(st["cost_bps"]) * cost_mult,
            "mask": mask,
            "open": bundle["open"],
            "high": bundle["high"],
            "low": bundle["low"],
            "close": bundle["close"],
            "atr": bundle["atr"],
            "date_to_idx": {pd.Timestamp(d): i for i, d in enumerate(dts)},
            "vault_start": v_start,
            "cooldown": pd.Timestamp("1990-01-01"),
        }

    cal = sorted(all_vault_dates)
    if len(cal) < 20:
        return {"final_equity": initial_capital, "cagr_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "n_trades": 0, "win_rate_pct": 0.0, "pf": 0.0}

    cash = initial_capital
    eq_curve = np.zeros(len(cal), dtype=np.float64)
    open_pos: List[Dict] = []
    pending: List[Dict] = []
    closed_pnls: List[float] = []

    for di, today in enumerate(cal):
        for ord_ in pending:
            uid = ord_["uid"]
            sd = entries_lookup[uid]
            it = sd["date_to_idx"].get(today)
            if it is None or any(p["mt5"] == sd["mt5"] for p in open_pos) or len(open_pos) >= max_open_positions:
                continue
            if max_per_class is not None:
                cls_lim = max_per_class.get(sd["asset_class"], max_open_positions)
                if sum(1 for p in open_pos if p["asset_class"] == sd["asset_class"]) >= cls_lim:
                    continue
            ep = float(sd["open"][it])
            if ep <= 1e-9:
                continue
            cur_eq = cash + sum(
                p["margin"] + (float(entries_lookup[p["uid"]]["close"][entries_lookup[p["uid"]]["date_to_idx"].get(today, p["last_idx"])]) - p["ep"]) * p["dir"] * p["sh"]
                for p in open_pos
            )
            prof = sd["exit_profile"]
            sl_d = (prof["sl"] if prof["exit_type"] == 1 else 2.0) * ord_["atr_sig"]
            r_dist = max(sl_d / ep, 0.008)
            cap = 10.0 if sd["asset_class"] == "CRYPTO" else max_pos_pct
            notional = min((cur_eq * risk_pct / 100.0) / r_dist, cur_eq * cap / 100.0, max(0.0, cur_eq * 1.4 - sum(p["margin"] for p in open_pos)))
            if notional < 100.0 or cash < notional * 0.2:
                continue
            sh = notional / ep
            fee = notional * (sd["cost_bps"] / 20000.0)
            cash -= (notional + fee)
            d = sd["dir"]
            open_pos.append({
                "uid": uid, "mt5": sd["mt5"], "asset_class": sd["asset_class"], "dir": d, "ep": ep, "sh": sh, "margin": notional,
                "sl_p": ep - sl_d if d == 1 else ep + sl_d,
                "tp_p": (ep + prof["tp"] * ord_["atr_sig"] if d == 1 else ep - prof["tp"] * ord_["atr_sig"]) if prof["exit_type"] == 1 else 0.0,
                "exit_type": prof["exit_type"], "max_hold": int(prof["hold"]),
                "bars": 0, "last_idx": it, "cost_half": sd["cost_bps"] / 20000.0, "fee_open": fee,
            })
        pending = []

        still = []
        for pos in open_pos:
            sd = entries_lookup[pos["uid"]]
            it = sd["date_to_idx"].get(today)
            if it is None:
                still.append(pos)
                continue
            pos["last_idx"] = it
            pos["bars"] += 1
            op, hp, lp, cp = float(sd["open"][it]), float(sd["high"][it]), float(sd["low"][it]), float(sd["close"][it])
            d = pos["dir"]
            closed = False
            xp = cp
            if pos["exit_type"] == 1:
                if d == 1:
                    if op <= pos["sl_p"]: xp, closed = op, True
                    elif op >= pos["tp_p"]: xp, closed = op, True
                    elif lp <= pos["sl_p"]: xp, closed = pos["sl_p"], True
                    elif hp >= pos["tp_p"]: xp, closed = pos["tp_p"], True
                else:
                    if op >= pos["sl_p"]: xp, closed = op, True
                    elif op <= pos["tp_p"]: xp, closed = op, True
                    elif hp >= pos["sl_p"]: xp, closed = pos["sl_p"], True
                    elif lp <= pos["tp_p"]: xp, closed = pos["tp_p"], True
            if not closed and pos["bars"] >= pos["max_hold"]:
                xp, closed = cp, True

            if closed:
                fee_c = (pos["sh"] * xp) * pos["cost_half"]
                pnl = ((xp - pos["ep"]) * d) * pos["sh"] - pos["fee_open"] - fee_c
                cash += pos["margin"] + pnl + pos["fee_open"]
                closed_pnls.append(pnl)
                sd["cooldown"] = today
            else:
                still.append(pos)
        open_pos = still

        mtm = sum(
            p["margin"] + (float(entries_lookup[p["uid"]]["close"][p["last_idx"]]) - p["ep"]) * p["dir"] * p["sh"]
            for p in open_pos
        )
        eq_curve[di] = cash + mtm

        for uid, sd in entries_lookup.items():
            if today < sd["vault_start"] or today <= sd["cooldown"] or any(p["mt5"] == sd["mt5"] for p in open_pos):
                continue
            it = sd["date_to_idx"].get(today)
            if it is not None and it >= 60 and sd["mask"][it]:
                pending.append({"uid": uid, "atr_sig": float(sd["atr"][it])})

    rets = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-9)
    years = max((cal[-1] - cal[0]).days / 365.25, 0.25)
    ppy = len(rets) / years
    sh = float((rets.mean() / rets.std(ddof=1)) * np.sqrt(ppy)) if len(rets) > 2 and rets.std(ddof=1) > 1e-12 else 0.0
    pk = np.maximum.accumulate(eq_curve)
    mdd = float(((pk - eq_curve) / np.maximum(pk, 1e-9)).max() * 100.0)
    cagr = float(((eq_curve[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0) if eq_curve[-1] > 0 else -100.0
    arr_p = np.asarray(closed_pnls, dtype=np.float64)
    gw = float(arr_p[arr_p > 0].sum()) if len(arr_p) else 0.0
    gl = float(-arr_p[arr_p < 0].sum()) if len(arr_p) else 0.0
    return {
        "vault_range": f"{str(cal[0])[:10]} -> {str(cal[-1])[:10]}",
        "years": round(years, 2),
        "final_equity": round(float(eq_curve[-1]), 2),
        "tot_ret_pct": round(float((eq_curve[-1] / initial_capital - 1.0) * 100.0), 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(mdd, 2),
        "sharpe": round(sh, 3),
        "calmar": round(cagr / max(mdd, 1.0), 2),
        "n_trades": int(len(arr_p)),
        "win_rate_pct": round(float((arr_p > 0).mean() * 100.0) if len(arr_p) else 0.0, 1),
        "pf": round(gw / gl if gl > 1e-9 else 9.99, 2),
        "dates": [str(d)[:10] for d in cal],
        "equity_curve": np.round(eq_curve, 2).tolist(),
    }


def main() -> None:
    t_start = time.time()
    print("=" * 98)
    print("V3.0 MOTOR CIENTIFICO PEPPERSTONE-ONLY (SOLO H4 Y D1 | ZERO DATA-SNOOPING | BLIND VAULT)")
    print("=" * 98, flush=True)

    # 1. Universo 100% Pepperstone
    all_assets_d1 = build_pepperstone_universe(include_intl=False)
    h4_assets = [
        a for a in all_assets_d1
        if a.asset_class != "EQUITY_US" or a.mt5_symbol in TOP_LIQUID_US_FOR_H4
    ]
    print(f"Catálogo Pepperstone: D1 targets={len(all_assets_d1)} | H4 targets={len(h4_assets)}", flush=True)

    d1_raw, h4_raw = preload_pepperstone_datasets(all_assets_d1, load_d1=True, h4_assets=h4_assets, max_workers=12)
    print(f"Descargados/cacheados válidos -> D1: {len(d1_raw)} | H4: {len(h4_raw)}", flush=True)

    d1_recs = _prepare_prepared_records(all_assets_d1, d1_raw, "D1")
    h4_recs = _prepare_prepared_records(h4_assets, h4_raw, "H4")
    d1_groups = _group_by_class(d1_recs)
    h4_groups = _group_by_class(h4_recs)

    print("Activos válidos con 4 bloques (IS + VAL + TEST + BLIND_VAULT):", flush=True)
    print("  D1:", {k: len(v) for k, v in d1_groups.items()})
    print("  H4:", {k: len(v) for k, v in h4_groups.items()}, flush=True)

    gpu = CudaQuantAccelerator(use_gpu=True)
    print(f"GPU CUDA activa: {gpu.device_name}", flush=True)

    # 2. EXPERIMENTO A: POOLED UNIVERSAL FACTORS (0 grados de libertad por ticker)
    pooled_d1_all: List[Dict] = []
    for cls, recs in d1_groups.items():
        if len(recs) < 4:
            continue
        min_is = max(120, len(recs) * 5) if cls in ("EQUITY_US", "ETF_US") else 80
        min_val = max(40, len(recs) * 2) if cls in ("EQUITY_US", "ETF_US") else 30
        found = discover_pooled_universal_rules(
            f"D1_{cls}", recs, gpu, n_rules=8192, seed=7001 + len(cls),
            min_pooled_is_trades=min_is, min_pooled_val_trades=min_val,
        )
        # Cross-TF Check: validar primero en pre-Vault (cero look-ahead) y auditar también Vault
        h4_target = h4_groups.get(cls, [])
        for r in found:
            r["cross_tf_prevault"] = cross_timeframe_evaluate_rule(r, h4_target, use_slice="prevault")
            r["cross_tf"] = cross_timeframe_evaluate_rule(r, h4_target, use_slice="full")
            r["class_raw"] = cls
        pooled_d1_all.extend(found)
        print(f"  [POOLED D1_{cls:10s}] ({len(recs):3d} activos) -> reglas universales aprobadas en VAL+TEST: {len(found)}", flush=True)

    pooled_h4_all: List[Dict] = []
    for cls, recs in h4_groups.items():
        if len(recs) < 4:
            continue
        min_is = 180 if cls == "CRYPTO" else 70
        min_val = 60 if cls == "CRYPTO" else 25
        found = discover_pooled_universal_rules(
            f"H4_{cls}", recs, gpu, n_rules=8192, seed=9001 + len(cls),
            min_pooled_is_trades=min_is, min_pooled_val_trades=min_val,
        )
        d1_target = d1_groups.get(cls, [])
        for r in found:
            r["cross_tf_prevault"] = cross_timeframe_evaluate_rule(r, d1_target, use_slice="prevault")
            r["cross_tf"] = cross_timeframe_evaluate_rule(r, d1_target, use_slice="vault")
            r["class_raw"] = cls
        pooled_h4_all.extend(found)
        print(f"  [POOLED H4_{cls:10s}] ({len(recs):3d} activos) -> reglas universales aprobadas en VAL+TEST: {len(found)}", flush=True)

    # 3. EXPERIMENTO B: 1-SHOT PER-TICKER FDR + DSR vs CONTROL PLACEBO
    fdr_d1 = run_one_shot_per_ticker_fdr(d1_recs, "D1", gpu, seed_base=20261201)
    fdr_h4 = run_one_shot_per_ticker_fdr(h4_recs, "H4", gpu, seed_base=30261201)

    print("\n" + "=" * 98)
    print("AUDITORÍA BLIND VAULT (DATOS JAMAÁS VISTOS DURANTE BÚSQUEDA/SELECCIÓN):")
    print("  D1 1-SHOT Audit:", fdr_d1["vault_audit"])
    print("  H4 1-SHOT Audit:", fdr_h4["vault_audit"])
    print("=" * 98)

    print("\n--- TOP REGLAS POOLED UNIVERSALES D1 (0 parámetros por activo | Vault 2023-10 -> 2026-12) ---")
    for r in pooled_d1_all:
        xtf = r["cross_tf"]
        xtf_s = f"H4 PF={xtf['pf']:.2f}({xtf['n']})" if xtf.get("available") else "H4 N/A"
        print(
            f"  {r['class_group']:14s} | TEST PF={r['test']['pf']:.2f}(N={r['test']['n']}) "
            f"| BLIND_VAULT PF={r['blind_vault']['pf']:.2f} (N={r['blind_vault']['n']}, WR={r['blind_vault']['win_rate']*100:.1f}%, Pos={r['blind_vault']['pos_assets']}/{r['blind_vault']['total_assets']}) "
            f"| {xtf_s} | {r['description']}"
        )

    print("\n--- TOP REGLAS POOLED UNIVERSALES H4 (0 parámetros por activo | Vault Blind H4) ---")
    for r in pooled_h4_all:
        xtf = r["cross_tf"]
        xtf_s = f"D1_Vlt PF={xtf['pf']:.2f}({xtf['n']})" if xtf.get("available") else "D1 N/A"
        print(
            f"  {r['class_group']:14s} | TEST PF={r['test']['pf']:.2f}(N={r['test']['n']}) "
            f"| BLIND_VAULT PF={r['blind_vault']['pf']:.2f} (N={r['blind_vault']['n']}, WR={r['blind_vault']['win_rate']*100:.1f}%, Pos={r['blind_vault']['pos_assets']}/{r['blind_vault']['total_assets']}) "
            f"| {xtf_s} | {r['description']}"
        )

    print("\n--- TOP 8 CANDIDATOS INDIVIDUALES POR p-VALOR TEST (D1 & H4) ---")
    for lbl_r, fdr_res in (("D1", fdr_d1), ("H4", fdr_h4)):
        print(f"  Top {lbl_r}:")
        for r in fdr_res["top_ranked"]:
            print(
                f"    {r['asset'].mt5_symbol:10s} [{r['asset'].asset_class:9s}] p={r['p_perm_test']:.4f} "
                f"qG={r['bh_q_value']:.3f} qCls={r['bh_q_class']:.3f} DSR={r['dsr']['dsr']:.3f} | "
                f"TEST PF={r['test']['pf']:.2f}(N={r['test']['n']}) | BLIND_VAULT PF={r['vault']['pf']:.2f}(N={r['vault']['n']}) | "
                f"{r['cand'].describe()}"
            )

    def _fdr_to_dicts(fdr_res: Dict, tf_label: str) -> List[Dict]:
        out_l = []
        for rec in fdr_res["approved"]:
            a, df, opt, sp = rec["asset"], rec["df"], rec["cand"], rec["splits"]
            out_l.append({
                "mt5_symbol": a.mt5_symbol, "yf_symbol": a.yf_symbol, "asset_class": a.asset_class,
                "cost_bps": a.cost_bps, "direction": "LONG" if opt.direction == 1 else "SHORT",
                "exit_profile": EXIT_PROFILES[opt.profile_id], "params": opt.params.tolist(),
                "ops": opt.ops.tolist(), "active": opt.active.tolist(),
                "conditions": opt.to_dict()["conditions"], "rule": opt.describe(),
                "bh_q": rec["bh_q_value"], "bh_q_class": rec["bh_q_class"], "dsr": rec["dsr"]["dsr"],
                "test_pf": rec["test"]["pf"], "vault_pf": rec["vault"]["pf"], "vault_n": rec["vault"]["n"],
                "vault_start_date": str(df["date"].iloc[sp["vault_start"]])[:10], "timeframe": tf_label,
            })
        return out_l

    def _pooled_rule_score(r: Dict) -> float:
        """Ranking causal usando SOLO VAL+TEST y Cross-TF pre-Vault (jamás mira el BLIND VAULT)."""
        tst = r["test"]
        val = r["val"]
        breadth_t = tst["pos_assets"] / max(tst["total_assets"], 1)
        breadth_v = val["pos_assets"] / max(val["total_assets"], 1)
        xtf_pre = r.get("cross_tf_prevault") or {}
        xtf_bonus = 1.25 if (xtf_pre.get("available") and xtf_pre.get("pf", 0.0) >= 1.05 and xtf_pre.get("n", 0) >= 30) else 0.85
        # Capar PF a 3.0 para evitar elegir outliers extremos en pocos trades (ej. 9.99)
        return (
            math.log(min(max(tst["pf"], 1.0), 3.0))
            * math.log(min(max(val["pf"], 1.0), 3.0))
            * min(tst["t_stat"], 5.0)
            * (0.5 * breadth_t + 0.5 * breadth_v)
            * xtf_bonus
        )

    def _pooled_to_port(
        pooled_list: List[Dict],
        recs: List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]],
        tf_label: str,
        allowed_classes: Optional[set] = None,
        min_test_pf: float = 1.20,
        require_cross_tf_prevault: bool = False,
    ) -> Tuple[List[Dict], Dict[str, Dict]]:
        best_by_cls: Dict[str, Dict] = {}
        for r in pooled_list:
            cls = r["class_raw"]
            if allowed_classes is not None and cls not in allowed_classes:
                continue
            if r["test"]["pf"] < min_test_pf:
                continue
            if require_cross_tf_prevault:
                xtf_pre = r.get("cross_tf_prevault") or {}
                if xtf_pre.get("available") and (xtf_pre.get("pf", 0.0) < 1.05):
                    continue
            if cls not in best_by_cls or _pooled_rule_score(r) > _pooled_rule_score(best_by_cls[cls]):
                best_by_cls[cls] = r
        port: List[Dict] = []
        used: set = set()
        for cls, r in best_by_cls.items():
            for a, df, b, sp in recs:
                if a.asset_class != cls or a.mt5_symbol in used:
                    continue
                used.add(a.mt5_symbol)
                port.append({
                    "mt5_symbol": a.mt5_symbol, "yf_symbol": a.yf_symbol, "asset_class": cls,
                    "cost_bps": a.cost_bps, "direction": r["direction"], "exit_profile": r["exit_profile"],
                    "params": r["params"], "ops": r["ops"], "active": r["active"],
                    "conditions": r["conditions"], "rule": r["description"],
                    "vault_start_date": str(df["date"].iloc[sp["vault_start"]])[:10], "timeframe": tf_label,
                })
        return port, best_by_cls

    # 4. EXPERIMENTO C: PORTAFOLIOS REALES EN EL BLIND VAULT
    d1_fdr_strats = _fdr_to_dicts(fdr_d1, "D1")
    h4_fdr_strats = _fdr_to_dicts(fdr_h4, "H4")

    caps_balanced = {"EQUITY_US": 3, "ETF_US": 3, "INDEX": 3, "COMMODITY": 2, "CRYPTO": 1}
    pooled_d1_bal, d1_selected_rules = _pooled_to_port(
        pooled_d1_all, d1_recs, "D1",
        allowed_classes={"INDEX", "ETF_US", "COMMODITY", "CRYPTO", "EQUITY_US"},
        min_test_pf=1.20, require_cross_tf_prevault=False,
    )
    pooled_d1_dual, d1_dual_rules = _pooled_to_port(
        pooled_d1_all, d1_recs, "D1",
        allowed_classes={"INDEX", "ETF_US", "CRYPTO", "EQUITY_US"},
        min_test_pf=1.20, require_cross_tf_prevault=True,
    )
    pooled_h4_crypto, h4_crypto_rules = _pooled_to_port(
        pooled_h4_all, h4_recs, "H4", allowed_classes={"CRYPTO"}, min_test_pf=1.25
    )
    pooled_h4_noncrypto, h4_nc_rules = _pooled_to_port(
        pooled_h4_all, h4_recs, "H4",
        allowed_classes={"INDEX", "COMMODITY", "EQUITY_US", "ETF_US"},
        min_test_pf=1.18, require_cross_tf_prevault=True,
    )

    print("\n--- REGLAS CANÓNICAS ELEGIDAS POR ESTABILIDAD PRE-VAULT (VAL+TEST + CROSS-TF) ---")
    for lbl_s, rdict in (("D1_BALANCED", d1_selected_rules), ("D1_DUAL_TF", d1_dual_rules), ("H4_CRYPTO", h4_crypto_rules), ("H4_NONCRYPTO", h4_nc_rules)):
        print(f"  {lbl_s}: {[(c, r['description'], 'VAULT_PF='+str(r['blind_vault']['pf'])) for c, r in rdict.items()]}")

    port_specs = [
        ("D1_POOLED_BAL (1x)", pooled_d1_bal, d1_raw, 1.0, "D1", caps_balanced, 12, 16.0),
        ("D1_POOLED_BAL (2x)", pooled_d1_bal, d1_raw, 2.0, "D1", caps_balanced, 12, 16.0),
        ("D1_POOLED_DUALTF(1x)", pooled_d1_dual, d1_raw, 1.0, "D1", caps_balanced, 10, 16.0),
        ("D1_POOLED_DUALTF(2x)", pooled_d1_dual, d1_raw, 2.0, "D1", caps_balanced, 10, 16.0),
        ("H4_CRYPTO_2Y (1x)", pooled_h4_crypto, h4_raw, 1.0, "H4", {"CRYPTO": 3}, 3, 12.0),
        ("H4_CRYPTO_2Y (2x)", pooled_h4_crypto, h4_raw, 2.0, "H4", {"CRYPTO": 3}, 3, 12.0),
        ("H4_NONCRYPTO_26 (1x)", pooled_h4_noncrypto, h4_raw, 1.0, "H4", caps_balanced, 10, 16.0),
        ("H4_NONCRYPTO_26 (2x)", pooled_h4_noncrypto, h4_raw, 2.0, "H4", caps_balanced, 10, 16.0),
    ]
    vault_ports: Dict[str, Dict] = {}
    print("\n--- PORTAFOLIOS REALES DENTRO DEL BLIND VAULT (0% OVERFITTING / NUNCA VISTO) ---")
    for nm, slist, raw_m, cm, tf_l, mpc, max_p, max_pct in port_specs:
        p = simulate_vault_portfolio(slist, raw_m, cost_mult=cm, tf_label=tf_l, max_per_class=mpc, max_open_positions=max_p, max_pos_pct=max_pct)
        vault_ports[nm] = p
        print(
            f"  [{nm:21s}] Rango={p.get('vault_range','-')} | Eq=${p['final_equity']:>8,.0f} | "
            f"CAGR={p['cagr_pct']:6.2f}% | MaxDD={p['max_dd_pct']:5.2f}% | Sh={p['sharpe']:5.3f} | "
            f"Calmar={p['calmar']:5.2f} | Tr={p['n_trades']:4d} WR={p['win_rate_pct']:4.1f}% PF={p['pf']:.2f}"
        )

    def _serialize_rule(r: Dict, recs_src: List[Tuple[PepAsset, pd.DataFrame, Dict, Dict[str, int]]], cls_name: str, tf_l: str) -> Dict:
        return {
            "timeframe": tf_l,
            "asset_class": cls_name,
            "class_group": r["class_group"],
            "description": r["description"],
            "direction": r["direction"],
            "exit_profile": r["exit_profile"],
            "conditions": r["conditions"],
            "test": r["test"],
            "blind_vault": r["blind_vault"],
            "cross_tf": r.get("cross_tf", {}),
            "assets": [{"mt5_symbol": a.mt5_symbol, "yf_symbol": a.yf_symbol, "cost_bps": a.cost_bps} for a, _, _, _ in recs_src if a.asset_class == cls_name],
        }

    out_payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "runtime_sec": round(time.time() - t_start, 1),
        "hypotheses_evaluated": gpu.total_hypotheses_evaluated,
        "universe_counts": {"d1_valid": len(d1_recs), "h4_valid": len(h4_recs)},
        "vault_audit": {"D1": fdr_d1["vault_audit"], "H4": fdr_h4["vault_audit"]},
        "canonical_d1_rules": [_serialize_rule(r, d1_recs, c, "D1") for c, r in d1_selected_rules.items()],
        "canonical_h4_rules": [_serialize_rule(r, h4_recs, c, "H4") for c, r in {**h4_crypto_rules, **h4_nc_rules}.items()],
        "pooled_d1": [{k: v for k, v in r.items() if k not in ("dir_int", "profile_id")} for r in pooled_d1_all],
        "pooled_h4": [{k: v for k, v in r.items() if k not in ("dir_int", "profile_id")} for r in pooled_h4_all],
        "fdr_d1_strategies": d1_fdr_strats,
        "fdr_h4_strategies": h4_fdr_strats,
        "vault_portfolios": {
            nm: {k: v for k, v in p.items() if k not in ("dates", "equity_curve")}
            for nm, p in vault_ports.items()
        },
    }
    V3_JSON.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _audit_row(name: str, au: Dict) -> str:
        return (
            f"<tr><td><b>{name}</b></td>"
            f"<td>{au['fdr_dsr_approved']['count']} ({au['fdr_dsr_approved']['pass_pf100_pct']:.1f}% &gt;1.0 | Med PF={au['fdr_dsr_approved']['median_pf']:.2f})</td>"
            f"<td>{au['val_champions_failed_fdr']['count']} ({au['val_champions_failed_fdr']['pass_pf100_pct']:.1f}% &gt;1.0 | Med PF={au['val_champions_failed_fdr']['median_pf']:.2f})</td>"
            f"<td>{au['placebo_is_only']['count']} ({au['placebo_is_only']['pass_pf100_pct']:.1f}% &gt;1.0 | Med PF={au['placebo_is_only']['median_pf']:.2f})</td></tr>"
        )

    pooled_rows = "".join(
        f"<tr><td><b>{r['class_group']}</b></td><td>{r['direction']} {r['exit_profile']['name']}</td>"
        f"<td>PF={r['test']['pf']:.2f} (N={r['test']['n']})</td>"
        f"<td><b>PF={r['blind_vault']['pf']:.2f}</b> (N={r['blind_vault']['n']}, Pos={r['blind_vault']['pos_assets']}/{r['blind_vault']['total_assets']})</td>"
        f"<td>{'PF='+str(round(r['cross_tf']['pf'],2))+' ('+str(r['cross_tf']['n'])+')' if r['cross_tf'].get('available') else 'N/A'}</td>"
        f"<td><code>{r['description']}</code></td></tr>"
        for r in (pooled_d1_all + pooled_h4_all)
    )
    fdr_rows = "".join(
        f"<tr><td><b>{s['timeframe']}</b></td><td><b>{s['mt5_symbol']}</b></td><td>{s['asset_class']}</td><td>{s['direction']}</td>"
        f"<td>qG={s['bh_q']:.3f} | qC={s['bh_q_class']:.3f} | DSR={s['dsr']:.2f}</td><td>PF={s['test_pf']:.2f}</td>"
        f"<td><b>PF={s['vault_pf']:.2f} (N={s['vault_n']})</b></td><td><code>{s['rule']}</code></td></tr>"
        for s in (d1_fdr_strats + h4_fdr_strats)
    )
    port_rows = "".join(
        f"<tr><td><b>{nm}</b></td><td>{p.get('vault_range','-')}</td><td>${p['final_equity']:,.0f}</td>"
        f"<td><b>{p['cagr_pct']:.2f}%</b></td><td>{p['max_dd_pct']:.2f}%</td><td><b>{p['sharpe']:.3f}</b></td>"
        f"<td>{p['n_trades']} ({p['win_rate_pct']:.1f}%)</td><td>{p['pf']:.2f}</td></tr>"
        for nm, p in vault_ports.items()
    )
    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>V3.0 Auditoría Anti-Coincidencia Pepperstone (H4 & D1)</title>
<style>body{{background:#090d14;color:#e2e8f0;font-family:'Segoe UI',sans-serif;padding:24px}}
.w{{max-width:1420px;margin:auto}} h1,h2{{color:#00d4aa}}
table{{width:100%;border-collapse:collapse;background:#111827;margin:14px 0}}
th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left;font-size:12.5px}}
th{{background:#172133;color:#94a3b8}} code{{background:#1e293b;padding:2px 6px;border-radius:4px;color:#fbbf24}}</style>
</head><body><div class="w">
<h1>V3.0 Pepperstone Only (D1 & H4) — Prueba Anti-Coincidencia y Blind Vault</h1>
<p>Activos válidos: D1={len(d1_recs)} | H4={len(h4_recs)} | Hipótesis GPU evaluadas={gpu.total_hypotheses_evaluated:,} | Tiempo={time.time()-t_start:.1f}s</p>
<h2>1. Experimento Científico en Blind Vault: Filtro FDR+DSR vs Sin FDR vs Placebo</h2>
<table><thead><tr><th>Track</th><th>Aprobados BH-FDR + DSR (Vault Ciego)</th><th>Ganaron VAL pero fallaron FDR/DSR (Vault Ciego)</th><th>Placebo IS-Only (Vault Ciego)</th></tr></thead><tbody>
{_audit_row('D1 (2023-10 -> 2026-12)', fdr_d1['vault_audit'])}
{_audit_row('H4 (Últimos 22-25%)', fdr_h4['vault_audit'])}
</tbody></table>
<h2>2. Portafolios Cronológicos dentro del Blind Vault</h2>
<table><thead><tr><th>Portafolio Blind Vault</th><th>Ventana Ciega</th><th>Capital</th><th>CAGR</th><th>MaxDD</th><th>Sharpe</th><th>Trades (WR)</th><th>PF</th></tr></thead><tbody>{port_rows}</tbody></table>
<h2>3. Reglas Pooled Universales (0 parámetros ajustados por ticker)</h2>
<table><thead><tr><th>Clase</th><th>Dirección</th><th>TEST</th><th>BLIND VAULT</th><th>Cross-TF (D1↔H4)</th><th>Regla Universal</th></tr></thead><tbody>{pooled_rows}</tbody></table>
<h2>4. Estrategias 1-Shot Pepperstone Aprobadas por BH-FDR + DSR ({len(d1_fdr_strats) + len(h4_fdr_strats)})</h2>
<table><thead><tr><th>TF</th><th>Pepperstone MT5</th><th>Clase</th><th>Dir</th><th>Estadística FDR</th><th>TEST</th><th>BLIND VAULT</th><th>Regla</th></tr></thead><tbody>{fdr_rows}</tbody></table>
</div></body></html>"""
    V3_HTML.write_text(html, encoding="utf-8")
    print(f"\nGuardado V3 JSON: {V3_JSON}\nGuardado V3 HTML: {V3_HTML}\nTiempo total: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
