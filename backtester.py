"""BUCLE 3: Backtesting riguroso Multi-OOS, Multi-Régimen, Costes 2x, Monte Carlo GPU y Multi-Temporalidad."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config import EngineConfig
from data_manager import AssetSpec, load_multitimeframe_for_verification
from features import (
    EXIT_PROFILES,
    compute_features_and_outcomes,
    evaluate_rule_mask,
    simulate_non_overlapping_trades_nb,
)
from gpu_engine import CudaQuantAccelerator, RuleCandidate, compute_trade_stats


def compute_chronological_splits(
    n_bars: int,
    cfg: EngineConfig,
    asset_class: str = "EQUITY_US",
) -> Optional[Dict[str, int]]:
    """Calcula splits estrictamente cronológicos con purga entre bloques."""
    req_bars = cfg.min_crypto_bars if asset_class == "CRYPTO" else cfg.min_daily_bars
    valid_start = cfg.warmup_bars
    usable = n_bars - valid_start - 16
    if usable < req_bars - cfg.warmup_bars:
        return None

    is_len = int(usable * cfg.is_fraction)
    oos1_len = int(usable * cfg.oos1_fraction)

    is_start = valid_start
    is_end = is_start + is_len
    oos1_start = is_end + cfg.purge_bars
    oos1_end = oos1_start + oos1_len
    oos2_start = oos1_end + cfg.purge_bars
    oos2_end = n_bars - 2

    if (oos1_end - oos1_start) < 200 or (oos2_end - oos2_start) < 200:
        return None

    return {
        "is_start": is_start,
        "is_end": is_end,
        "oos1_start": oos1_start,
        "oos1_end": oos1_end,
        "oos2_start": oos2_start,
        "oos2_end": oos2_end,
    }


def compute_daily_equity_metrics(
    start_idx: int,
    end_idx: int,
    close: np.ndarray,
    open_: np.ndarray,
    trade_rets: np.ndarray,
    entries: np.ndarray,
    exits: np.ndarray,
    direction: int,
    cost_frac: float,
) -> Dict:
    """
    Construye la curva de capital diaria exacta (mark-to-market sobre todo el rango OOS,
    incluyendo días sin posición = 0% retorno) para obtener Sharpe anualizado real,
    Sortino, Calmar, % exposición al mercado y comparación vs Buy & Hold.
    """
    span = max(1, end_idx - start_idx)
    daily_rets = np.zeros(span, dtype=np.float64)
    in_market_days = 0

    for k in range(len(trade_rets)):
        e_bar = int(entries[k])
        x_bar = int(exits[k])
        if e_bar < start_idx or x_bar >= end_idx:
            continue

        # Distribuir retorno exacto día a día en la tenencia
        entry_p = open_[e_bar]
        if entry_p <= 1e-12:
            continue
        in_market_days += (x_bar - e_bar + 1)

        # Día de entrada: Open[e_bar] -> Close[e_bar] (o salida intra-día si x_bar == e_bar)
        if e_bar == x_bar:
            daily_rets[e_bar - start_idx] = trade_rets[k]
        else:
            # Asignamos la variación diaria real mark-to-market y el residuo de ejecución/coste al cierre
            prev_eq = 1.0
            for d in range(e_bar, x_bar + 1):
                if d == e_bar:
                    r_d = (close[d] - entry_p) / entry_p * direction
                elif d == x_bar:
                    # Ajustar para que el producto coincida exactamente con (1 + trade_rets[k])
                    target_tot = 1.0 + trade_rets[k]
                    r_d = (target_tot / max(prev_eq, 1e-9)) - 1.0
                else:
                    r_d = (close[d] - close[d - 1]) / close[d - 1] * direction
                r_d = max(-0.95, min(r_d, 3.0))
                daily_rets[d - start_idx] = r_d
                prev_eq *= (1.0 + r_d)

    eq_curve = np.cumprod(1.0 + daily_rets)
    peak = np.maximum.accumulate(np.concatenate(([1.0], eq_curve)))[1:]
    dd = (peak - eq_curve) / peak
    max_dd = float(dd.max() * 100.0)
    tot_ret = float((eq_curve[-1] - 1.0) * 100.0)

    mean_d = float(daily_rets.mean())
    std_d = float(daily_rets.std(ddof=1)) if span > 1 else 0.0
    sharpe_daily = float((mean_d / std_d) * np.sqrt(252.0)) if std_d > 1e-12 else 0.0

    neg_d = daily_rets[daily_rets < 0.0]
    downside_std = float(np.sqrt(np.mean(neg_d ** 2))) if len(neg_d) > 0 else 1e-9
    sortino = float((mean_d / downside_std) * np.sqrt(252.0)) if downside_std > 1e-12 else 0.0

    years = span / 252.0
    cagr = float(((eq_curve[-1] ** (1.0 / max(years, 0.25))) - 1.0) * 100.0) if eq_curve[-1] > 0 else -100.0
    calmar = float(cagr / max(max_dd, 1.0))
    exposure_pct = float((in_market_days / span) * 100.0)

    # Buy & Hold en el mismo rango OOS
    bh_ret = float(((close[end_idx - 1] - close[start_idx]) / close[start_idx]) * 100.0)
    bh_daily = np.diff(close[start_idx:end_idx]) / np.maximum(close[start_idx:end_idx - 1], 1e-12)
    bh_std = float(bh_daily.std(ddof=1)) if len(bh_daily) > 1 else 0.0
    bh_sharpe = float((bh_daily.mean() / bh_std) * np.sqrt(252.0)) if bh_std > 1e-12 else 0.0

    return {
        "equity_curve": eq_curve,
        "daily_sharpe": round(sharpe_daily, 3),
        "sortino": round(sortino, 3),
        "cagr_pct": round(cagr, 2),
        "calmar": round(calmar, 3),
        "tot_ret_pct": round(tot_ret, 2),
        "max_dd_pct": round(max_dd, 2),
        "exposure_pct": round(exposure_pct, 2),
        "bh_ret_pct": round(bh_ret, 2),
        "bh_sharpe": round(bh_sharpe, 3),
    }


def _evaluate_timeframe_oos(
    df_tf: pd.DataFrame,
    candidate: RuleCandidate,
    cost_bps: float,
    tf_name: str,
    oos_only_second_half: bool = True,
) -> Dict:
    """Evalúa la misma regla causal de <=5 parámetros en otra temporalidad (1wk, 4h, 1h)."""
    if df_tf is None or len(df_tf) < 130:
        return {"tf": tf_name, "available": False, "n": 0, "pf": 0.0}

    bundle = compute_features_and_outcomes(
        df_tf["open"].values,
        df_tf["high"].values,
        df_tf["low"].values,
        df_tf["close"].values,
        df_tf["volume"].values,
        cost_bps=cost_bps,
    )
    feats = bundle["features"]
    # Si esta TF no tiene volumen real pero la regla usaba vol_rel, desactivar solo condición de volumen en evaluación proxy
    ops = candidate.ops.copy()
    active = candidate.active.copy()
    if not bundle["has_volume"]:
        active[0] = 0
        if active.sum() == 0:
            return {"tf": tf_name, "available": False, "n": 0, "pf": 0.0}

    mask = evaluate_rule_mask(feats, candidate.params, ops, active)
    n_bars = len(df_tf)
    start_idx = max(60, int(n_bars * 0.55) if oos_only_second_half else 60)
    end_idx = n_bars - 2
    if end_idx - start_idx < 40:
        return {"tf": tf_name, "available": False, "n": 0, "pf": 0.0}

    prof = EXIT_PROFILES[candidate.profile_id]
    base_hold = prof["hold"]
    if tf_name == "1wk":
        tf_hold = max(1, round(base_hold / 3))
    elif tf_name == "4h":
        tf_hold = max(2, base_hold * 2)
    elif tf_name == "1h":
        tf_hold = max(4, base_hold * 6)
    else:
        tf_hold = base_hold

    rets, _, _, holds = simulate_non_overlapping_trades_nb(
        mask, start_idx, end_idx,
        bundle["open"], bundle["high"], bundle["low"], bundle["close"], bundle["atr"],
        candidate.direction, prof["exit_type"], tf_hold, prof["sl"], prof["tp"], bundle["cost_frac"]
    )
    st = compute_trade_stats(rets, holds)
    st["tf"] = tf_name
    st["available"] = True
    st["bars_evaluated"] = int(end_idx - start_idx)
    st["date_start"] = str(df_tf["date"].iloc[start_idx])[:10]
    st["date_end"] = str(df_tf["date"].iloc[end_idx])[:10]
    return st


def loop3_rigorous_backtest(
    spec: AssetSpec,
    df_d1: pd.DataFrame,
    bundle: Dict,
    candidate: RuleCandidate,
    splits: Dict[str, int],
    cfg: EngineConfig,
    gpu_acc: CudaQuantAccelerator,
) -> Tuple[bool, Dict]:
    """
    Ejecuta la batería completa del Bucle 3:
      1. OOS-1 y OOS-2 independientes (sin solapamiento, sin look-ahead)
      2. OOS Combinado con Sharpe/Sortino/Calmar diarios exactos
      3. Consistencia en 4 sub-periodos temporales distintos de OOS
      4. Desglose por Régimen de Mercado (Alcista vs Bajista, Alta vs Baja Volatilidad)
      5. Stress test de Costes 2x
      6. Simulación Monte Carlo 10,000 trayectorias + Permutación OOS en GPU
      7. Verificación Multi-Temporalidad (1wk, 4h, 1h)
    """
    feats = bundle["features"]
    o, h, l, c, atr, cost_frac = (
        bundle["open"], bundle["high"], bundle["low"], bundle["close"],
        bundle["atr"], bundle["cost_frac"],
    )
    prof = EXIT_PROFILES[candidate.profile_id]
    mask = evaluate_rule_mask(feats, candidate.params, candidate.ops, candidate.active)
    dates = df_d1["date"].astype(str).str[:10].values

    # 1. OOS-1 y OOS-2 independientes
    r_oos1, e_oos1, x_oos1, h_oos1 = simulate_non_overlapping_trades_nb(
        mask, splits["oos1_start"], splits["oos1_end"], o, h, l, c, atr,
        candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
    )
    st_oos1 = compute_trade_stats(r_oos1, h_oos1)

    r_oos2, e_oos2, x_oos2, h_oos2 = simulate_non_overlapping_trades_nb(
        mask, splits["oos2_start"], splits["oos2_end"], o, h, l, c, atr,
        candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
    )
    st_oos2 = compute_trade_stats(r_oos2, h_oos2)

    if (
        st_oos1["n"] < cfg.l3_min_trades_each_oos
        or st_oos2["n"] < cfg.l3_min_trades_each_oos
        or st_oos1["pf"] < cfg.l3_min_pf_oos1
        or st_oos2["pf"] < cfg.l3_min_pf_oos2
    ):
        return False, {"reject_reason": "OOS1/OOS2 gate failed", "oos1": st_oos1, "oos2": st_oos2}

    # 2. OOS Combinado (respetando la purga entre OOS1 y OOS2)
    r_oos = np.concatenate([r_oos1, r_oos2])
    e_oos = np.concatenate([e_oos1, e_oos2])
    x_oos = np.concatenate([x_oos1, x_oos2])
    h_oos = np.concatenate([h_oos1, h_oos2])
    st_oos = compute_trade_stats(r_oos, h_oos)

    if st_oos["n"] < cfg.l3_min_trades_oos or st_oos["pf"] < cfg.l3_min_pf_oos_total or st_oos["t_stat"] < cfg.l3_min_tstat_oos:
        return False, {"reject_reason": "OOS combined trade stats failed", "oos": st_oos}

    eq_oos = compute_daily_equity_metrics(
        splits["oos1_start"], splits["oos2_end"], c, o, r_oos, e_oos, x_oos, candidate.direction, cost_frac
    )
    if eq_oos["daily_sharpe"] < cfg.l3_min_sharpe_oos or eq_oos["max_dd_pct"] > cfg.l3_max_dd_oos_pct:
        return False, {"reject_reason": "OOS daily Sharpe/DD failed", "eq_oos": {k: v for k, v in eq_oos.items() if k != "equity_curve"}}

    # Alfa real sobre Buy & Hold para estrategias LONG (evita montar la tendencia alcista pasiva)
    if cfg.l3_require_beat_bh_long and candidate.direction == 1:
        beats_bh = eq_oos["daily_sharpe"] >= eq_oos["bh_sharpe"]
        elite_low_exp = (eq_oos["daily_sharpe"] >= 1.05) and (eq_oos["exposure_pct"] <= 20.0)
        if not (beats_bh or elite_low_exp):
            return False, {"reject_reason": f"LONG Sharpe {eq_oos['daily_sharpe']:.2f} < B&H {eq_oos['bh_sharpe']:.2f}"}

    # 3. Stress Test Costes 2x en OOS
    r_2x_1, _, _, h_2x_1 = simulate_non_overlapping_trades_nb(
        mask, splits["oos1_start"], splits["oos1_end"], o, h, l, c, atr,
        candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac * 2.0
    )
    r_2x_2, _, _, h_2x_2 = simulate_non_overlapping_trades_nb(
        mask, splits["oos2_start"], splits["oos2_end"], o, h, l, c, atr,
        candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac * 2.0
    )
    st_2x = compute_trade_stats(np.concatenate([r_2x_1, r_2x_2]), np.concatenate([h_2x_1, h_2x_2]))
    if st_2x["pf"] < cfg.l3_min_pf_2x_cost:
        return False, {"reject_reason": "2x Cost stress failed", "oos_2x": st_2x}

    # 4. Consistencia temporal en 4 sub-periodos OOS
    sub_ranges = [
        (splits["oos1_start"], (splits["oos1_start"] + splits["oos1_end"]) // 2),
        ((splits["oos1_start"] + splits["oos1_end"]) // 2, splits["oos1_end"]),
        (splits["oos2_start"], (splits["oos2_start"] + splits["oos2_end"]) // 2),
        ((splits["oos2_start"] + splits["oos2_end"]) // 2, splits["oos2_end"]),
    ]
    subperiods = []
    sub_passed = 0
    for s_a, s_b in sub_ranges:
        rs, _, _, hs = simulate_non_overlapping_trades_nb(
            mask, s_a, s_b, o, h, l, c, atr,
            candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
        )
        st_s = compute_trade_stats(rs, hs)
        st_s["period"] = f"{dates[s_a]} -> {dates[s_b]}"
        subperiods.append(st_s)
        if st_s["n"] >= 3 and st_s["pf"] >= 1.00 and st_s["mean_ret_pct"] > 0:
            sub_passed += 1

    if sub_passed < cfg.l3_min_subperiods_pass:
        return False, {"reject_reason": f"Subperiods consistency {sub_passed}/4", "subperiods": subperiods}

    # 5. Desglose por Régimen de Mercado en OOS
    sig_bars = e_oos - 1
    bull_mask = feats[4, sig_bars] >= 0.0
    atr_pct = atr[sig_bars] / np.maximum(c[sig_bars], 1e-12)
    med_vol = float(np.median(atr[splits["oos1_start"]:splits["oos2_end"]] / np.maximum(c[splits["oos1_start"]:splits["oos2_end"]], 1e-12)))
    high_vol_mask = atr_pct >= med_vol

    regimes = {
        "bull_trend": compute_trade_stats(r_oos[bull_mask], h_oos[bull_mask]),
        "bear_trend": compute_trade_stats(r_oos[~bull_mask], h_oos[~bull_mask]),
        "high_vol": compute_trade_stats(r_oos[high_vol_mask], h_oos[high_vol_mask]),
        "low_vol": compute_trade_stats(r_oos[~high_vol_mask], h_oos[~high_vol_mask]),
    }

    # 6. GPU Monte Carlo 10,000 + GPU Permutación OOS
    mc_oos = gpu_acc.gpu_monte_carlo_oos(r_oos, n_runs=cfg.gpu_mc_runs_oos)
    if mc_oos["mc_prob_profit"] < cfg.l3_min_mc_prob_profit:
        return False, {"reject_reason": "Monte Carlo OOS prob failed", "mc_oos": mc_oos}

    ret_vec = bundle["ret_long"][candidate.profile_id] if candidate.direction == 1 else bundle["ret_short"][candidate.profile_id]
    oos_vec = np.concatenate([ret_vec[splits["oos1_start"]:splits["oos1_end"]], ret_vec[splits["oos2_start"]:splits["oos2_end"]]])
    # Offsets relativos al vector concatenado OOS
    off1 = (e_oos1 - 1) - splits["oos1_start"]
    off2 = (e_oos2 - 1) - splits["oos2_start"] + (splits["oos1_end"] - splits["oos1_start"])
    off_all = np.concatenate([off1, off2])
    off_all = off_all[(off_all >= 0) & (off_all < len(oos_vec))]
    p_perm_oos = gpu_acc.gpu_circular_permutation_p(
        oos_vec, off_all, st_oos["t_stat"], n_perms=cfg.gpu_perm_runs_oos
    )
    if p_perm_oos > cfg.l3_max_perm_p_oos:
        return False, {"reject_reason": f"OOS permutation p={p_perm_oos:.4f} failed"}

    # 7. Verificación Multi-Temporalidad (1wk, 4h, 1h)
    if cfg.l3_require_multitf_check and not spec.symbol.startswith("SYNTH"):
        mtf_dfs = load_multitimeframe_for_verification(spec)
        mtf_results = {
            "1wk": _evaluate_timeframe_oos(mtf_dfs.get("1wk"), candidate, spec.cost_bps, "1wk", oos_only_second_half=True),
            "4h": _evaluate_timeframe_oos(mtf_dfs.get("4h"), candidate, spec.cost_bps, "4h", oos_only_second_half=False),
            "1h": _evaluate_timeframe_oos(mtf_dfs.get("1h"), candidate, spec.cost_bps, "1h", oos_only_second_half=False),
        }
        avail_tfs = [v for v in mtf_results.values() if v.get("available") and v.get("n", 0) >= 8]
        if avail_tfs:
            aligned_tfs = [v for v in avail_tfs if v["pf"] >= 1.05 and v["mean_ret_pct"] > 0]
            severe_inversions = [v for v in avail_tfs if v["n"] >= 15 and v["pf"] < 0.72]
            if not aligned_tfs or severe_inversions:
                return False, {"reject_reason": "Multi-TF coherence gate failed", "multitf": mtf_results}
    else:
        mtf_results = {
            "1wk": {"tf": "1wk", "available": False, "n": 0, "pf": 0.0},
            "4h": {"tf": "4h", "available": False, "n": 0, "pf": 0.0},
            "1h": {"tf": "1h", "available": False, "n": 0, "pf": 0.0},
        }

    # También guardar serie de equity IS + OOS para el reporte HTML
    r_is, e_is, x_is, h_is = simulate_non_overlapping_trades_nb(
        mask, splits["is_start"], splits["is_end"], o, h, l, c, atr,
        candidate.direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
    )
    eq_is = compute_daily_equity_metrics(
        splits["is_start"], splits["is_end"], c, o, r_is, e_is, x_is, candidate.direction, cost_frac
    )

    trade_log = []
    for k in range(len(r_oos)):
        trade_log.append({
            "entry_date": str(dates[e_oos[k]]),
            "exit_date": str(dates[x_oos[k]]),
            "entry_price": round(float(o[e_oos[k]]), 5),
            "hold_days": int(h_oos[k]),
            "net_ret_pct": round(float(r_oos[k] * 100.0), 3),
        })

    quality_score = round(
        min(eq_oos["daily_sharpe"], 3.0) * 30.0
        + min(st_oos["pf"], 5.0) * 12.0
        + mc_oos["mc_prob_profit"] * 20.0
        + candidate.plateau_ratio * 15.0
        + (sub_passed / 4.0) * 10.0
        + min(st_oos["t_stat"], 5.0) * 3.0,
        2,
    )

    dossier = {
        "symbol": spec.symbol,
        "asset_class": spec.asset_class,
        "quality_score": quality_score,
        "cost_bps": spec.cost_bps,
        "has_volume": bool(bundle["has_volume"]),
        "total_bars": int(len(df_d1)),
        "date_range": f"{dates[0]} -> {dates[-1]}",
        "splits_dates": {
            "IS": f"{dates[splits['is_start']]} -> {dates[splits['is_end']]}",
            "OOS1": f"{dates[splits['oos1_start']]} -> {dates[splits['oos1_end']]}",
            "OOS2": f"{dates[splits['oos2_start']]} -> {dates[splits['oos2_end']]}",
        },
        "strategy": candidate.to_dict(),
        "is_equity": {k: v for k, v in eq_is.items() if k != "equity_curve"},
        "oos1": st_oos1,
        "oos2": st_oos2,
        "oos_combined": st_oos,
        "oos_equity": {k: v for k, v in eq_oos.items() if k != "equity_curve"},
        "oos_2x_cost": st_2x,
        "oos_subperiods": subperiods,
        "oos_subperiods_passed": int(sub_passed),
        "oos_regimes": regimes,
        "oos_monte_carlo": mc_oos,
        "p_perm_oos": round(float(p_perm_oos), 5),
        "multitf": mtf_results,
        "equity_curve_oos": np.round(eq_oos["equity_curve"], 4).tolist(),
        "equity_dates_oos": [str(d) for d in dates[splits["oos1_start"]:splits["oos2_end"]]],
        "recent_oos_trades": trade_log[-25:],
    }
    return True, dossier
