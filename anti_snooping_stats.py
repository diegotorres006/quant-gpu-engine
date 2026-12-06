"""Estadística anti-coincidencias: Vault Ciego de 4 bloques, DSR, BH-FDR y Evaluador Pooled GPU."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config import FEATURE_NAMES
from features import EXIT_PROFILES, evaluate_rule_mask, simulate_non_overlapping_trades_nb
from gpu_engine import CudaQuantAccelerator, compute_trade_stats


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Aproximación exacta (Acklam) de inversa normal estándar."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


def compute_deflated_sharpe_ratio(
    trade_returns: np.ndarray,
    effective_trials: int = 200,
    trial_sr_std: Optional[float] = None,
) -> Dict[str, float]:
    """
    Deflated Sharpe Ratio (Bailey & López de Prado, 2014):
    Penaliza simultáneamente por:
      - Número efectivo de pruebas independientes (M_eff)
      - Asimetría (skew) y curtosis (fat tails) de los retornos reales
      - Tamaño muestral N
    """
    r = np.asarray(trade_returns, dtype=np.float64)
    n = len(r)
    if n < 8:
        return {"sr_per_trade": 0.0, "sr0_threshold": 0.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0}

    mean_r = float(r.mean())
    std_r = float(r.std(ddof=1))
    if std_r <= 1e-12:
        return {"sr_per_trade": 0.0, "sr0_threshold": 0.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0}

    sr_hat = mean_r / std_r
    z = (r - mean_r) / std_r
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    m_eff = max(int(effective_trials), 2)
    euler_gamma = 0.5772156649
    # Desviación estándar del Sharpe estimado bajo H0 (~1/sqrt(N) si no se provee muestral mayor)
    sr_scale = max(float(trial_sr_std or 0.0), 1.0 / math.sqrt(max(n - 1, 1)))
    z1 = norm_ppf(1.0 - 1.0 / m_eff)
    z2 = norm_ppf(1.0 - 1.0 / (m_eff * math.e))
    sr0 = sr_scale * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_var = max(1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2), 1e-6)
    z_dsr = ((sr_hat - sr0) * math.sqrt(max(n - 1, 1))) / math.sqrt(denom_var)
    dsr = norm_cdf(z_dsr)
    return {
        "sr_per_trade": round(sr_hat, 4),
        "sr0_threshold": round(sr0, 4),
        "dsr": round(dsr, 5),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
    }


def benjamini_hochberg_fdr(p_values: List[float], alpha: float = 0.10) -> Tuple[List[float], List[bool]]:
    """Calcula q-values ajustados (Benjamini-Hochberg) y máscara de rechazo H0 al nivel `alpha`."""
    m = len(p_values)
    if m == 0:
        return [], []
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    sorted_p = arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * (m / ranks)
    # Monotonicidad decreciente desde el final
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_sorted
    passed = [bool(q <= alpha) for q in q_vals]
    return [round(float(q), 5) for q in q_vals], passed


def compute_4block_splits(
    dates: pd.Series,
    warmup_bars: int = 60,
    purge_bars: int = 15,
    vault_start_date: Optional[str] = "2023-10-01",
    vault_fraction: float = 0.20,
    min_total_bars: int = 900,
    min_block_bars: int = 120,
) -> Optional[Dict[str, int]]:
    """
    Parte la serie en 4 bloques cronológicos estrictos con purga entre bloques:
      - IS: In-Sample (descubrimiento único)
      - VAL: Validación de meseta y selección preliminar
      - TEST: Test múltiple FDR + DSR
      - VAULT: Caja Fuerte Ciega (100% sellada hasta la evaluación final)
    """
    n = len(dates)
    if n < min_total_bars:
        return None
    dt_arr = pd.to_datetime(dates).values
    end_lim = n - 2

    if vault_start_date is not None:
        v_idx = int(np.searchsorted(dt_arr, np.datetime64(pd.Timestamp(vault_start_date))))
        if (end_lim - v_idx) >= min_block_bars and (v_idx - warmup_bars - 3 * purge_bars) >= int(min_total_bars * 0.65):
            vault_start = v_idx
        else:
            vault_start = int(end_lim - max(min_block_bars, int((n - warmup_bars) * vault_fraction)))
    else:
        vault_start = int(end_lim - max(min_block_bars, int((n - warmup_bars) * vault_fraction)))

    vault_end = end_lim
    pre_vault_end = vault_start - purge_bars
    usable_pre = pre_vault_end - warmup_bars - 2 * purge_bars
    if usable_pre < min_block_bars * 3:
        return None

    is_len = int(usable_pre * 0.56)
    val_len = int(usable_pre * 0.22)

    is_start = warmup_bars
    is_end = is_start + is_len
    val_start = is_end + purge_bars
    val_end = val_start + val_len
    test_start = val_end + purge_bars
    test_end = pre_vault_end

    if (is_end - is_start) < min_block_bars or (val_end - val_start) < min_block_bars or (test_end - test_start) < min_block_bars:
        return None

    return {
        "is_start": is_start,
        "is_end": is_end,
        "val_start": val_start,
        "val_end": val_end,
        "test_start": test_start,
        "test_end": test_end,
        "vault_start": vault_start,
        "vault_end": vault_end,
    }


def eval_rule_on_slice_nb(
    bundle: Dict,
    splits: Dict[str, int],
    slice_name: str,
    params: np.ndarray,
    ops: np.ndarray,
    active: np.ndarray,
    direction: int,
    profile_id: int,
    cost_mult: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa una regla sin solapamiento sobre 'is', 'val', 'test' o 'vault'."""
    s0 = splits[f"{slice_name}_start"]
    s1 = splits[f"{slice_name}_end"]
    mask = evaluate_rule_mask(bundle["features"], params, ops, active)
    prof = EXIT_PROFILES[profile_id]
    return simulate_non_overlapping_trades_nb(
        mask, s0, s1,
        bundle["open"], bundle["high"], bundle["low"], bundle["close"], bundle["atr"],
        direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"],
        bundle["cost_frac"] * cost_mult,
    )


def discover_pooled_universal_rules(
    class_label: str,
    asset_bundles: List[Tuple[str, pd.DataFrame, Dict, Dict[str, int]]],
    gpu_acc: CudaQuantAccelerator,
    n_rules: int = 8192,
    seed: int = 42026,
    min_pooled_is_trades: int = 150,
    min_pooled_val_trades: int = 50,
) -> List[Dict]:
    """
    Busca REGLAS UNIVERSALES (0 parámetros ajustados por ticker) sumando estadísticas
    exactas en GPU sobre TODOS los activos de una clase Pepperstone:
      - Ranking SOLO en IS (nunca toca TEST ni VAULT)
      - Filtra en VAL por consistencia entre activos y meseta de umbral
      - Reporta TEST y luego abre el BLIND_VAULT una única vez para auditoría honesta.
    """
    if not asset_bundles:
        return []

    has_vol = (sum(1 for b in asset_bundles if b[2]["has_volume"]) / max(len(asset_bundles), 1)) >= 0.80
    params_np, ops_np, active_np = gpu_acc.generate_hypothesis_batch(
        n_rules=n_rules, has_volume=has_vol, seed=seed, cycle=1
    )
    # Limitar a <= 4 parámetros activos para máxima parsimonia universal
    over4 = active_np.sum(axis=1) > 4
    if over4.any():
        for row_i in np.flatnonzero(over4):
            act_cols = np.flatnonzero(active_np[row_i])
            active_np[row_i, act_cols[4:]] = 0

    tot_hits_is = np.zeros((n_rules, 16), dtype=np.float64)
    tot_sum_is = np.zeros((n_rules, 16), dtype=np.float64)
    tot_sq_is = np.zeros((n_rules, 16), dtype=np.float64)
    tot_gw_is = np.zeros((n_rules, 16), dtype=np.float64)
    tot_gl_is = np.zeros((n_rules, 16), dtype=np.float64)
    tot_wins_is = np.zeros((n_rules, 16), dtype=np.float64)
    pos_assets_is = np.zeros((n_rules, 16), dtype=np.int32)

    tot_hits_val = np.zeros((n_rules, 16), dtype=np.float64)
    tot_sum_val = np.zeros((n_rules, 16), dtype=np.float64)
    tot_gw_val = np.zeros((n_rules, 16), dtype=np.float64)
    tot_gl_val = np.zeros((n_rules, 16), dtype=np.float64)
    pos_assets_val = np.zeros((n_rules, 16), dtype=np.int32)

    device = gpu_acc.device
    with gpu_acc._cuda_lock:
        feats_3d_zero = None
        for _, _, b, sp in asset_bundles:
            # Slice IS
            i0, i1 = sp["is_start"], sp["is_end"]
            f_is = torch.from_numpy(b["features"][:, i0:i1]).to(device)
            r_is = torch.from_numpy(np.concatenate([b["ret_long"][:, i0:i1], b["ret_short"][:, i0:i1]], axis=0)).to(device)
            # Slice VAL
            v0, v1 = sp["val_start"], sp["val_end"]
            f_val = torch.from_numpy(b["features"][:, v0:v1]).to(device)
            r_val = torch.from_numpy(np.concatenate([b["ret_long"][:, v0:v1], b["ret_short"][:, v0:v1]], axis=0)).to(device)

            batch_sz = 4096
            for start in range(0, n_rules, batch_sz):
                end = min(start + batch_sz, n_rules)
                p_b = torch.from_numpy(params_np[start:end]).to(device).unsqueeze(2)
                o_b = torch.from_numpy(ops_np[start:end]).to(device).unsqueeze(2)
                a_b = torch.from_numpy(active_np[start:end]).to(device).unsqueeze(2)

                for sl_f, sl_r, h_acc, s_acc, sq_acc, gw_acc, gl_acc, w_acc, pa_acc in (
                    (f_is, r_is, tot_hits_is, tot_sum_is, tot_sq_is, tot_gw_is, tot_gl_is, tot_wins_is, pos_assets_is),
                    (f_val, r_val, tot_hits_val, tot_sum_val, None, tot_gw_val, tot_gl_val, None, pos_assets_val),
                ):
                    f3 = sl_f.unsqueeze(0)
                    cond = torch.where(o_b >= 0, f3 >= p_b, f3 <= p_b)
                    cond = torch.where(a_b > 0, cond, torch.ones_like(cond))
                    sig = cond.all(dim=1)
                    prev1 = torch.zeros_like(sig)
                    prev1[:, 1:] = sig[:, :-1]
                    onset = sig & (~prev1)
                    hits = onset.sum(dim=1).float()

                    m_f = onset.float()
                    rp_T = torch.clamp(sl_r, min=0.0).T.contiguous()
                    rn_T = torch.clamp(-sl_r, min=0.0).T.contiguous()
                    ra_T = sl_r.T.contiguous()

                    sr = (m_f @ ra_T).cpu().numpy()
                    gw = (m_f @ rp_T).cpu().numpy()
                    gl = (m_f @ rn_T).cpu().numpy()
                    h_np = hits.cpu().numpy()[:, None]

                    h_acc[start:end] += h_np
                    s_acc[start:end] += sr
                    gw_acc[start:end] += gw
                    gl_acc[start:end] += gl
                    pa_acc[start:end] += ((sr > 0.0) & (h_np >= 3)).astype(np.int32)
                    if sq_acc is not None and w_acc is not None:
                        sq = (m_f @ (sl_r * sl_r).T.contiguous()).cpu().numpy()
                        wn = (m_f @ (sl_r > 0.0).float().T.contiguous()).cpu().numpy()
                        sq_acc[start:end] += sq
                        w_acc[start:end] += wn

            gpu_acc.total_hypotheses_evaluated += n_rules * 16

    # Selección estrictamente usando IS + VAL (JAMAIS TEST ni VAULT)
    n_assets = len(asset_bundles)
    min_bread_is = max(1, int(n_assets * 0.45)) if n_assets >= 4 else max(1, n_assets - 1)
    min_bread_val = max(1, int(n_assets * 0.45)) if n_assets >= 4 else max(1, n_assets - 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        pf_is = np.where(tot_gl_is > 1e-9, tot_gw_is / tot_gl_is, 0.0)
        mean_is = tot_sum_is / np.maximum(tot_hits_is, 1.0)
        var_is = np.maximum((tot_sq_is / np.maximum(tot_hits_is, 1.0)) - mean_is ** 2, 1e-10)
        t_is = mean_is / np.sqrt(var_is / np.maximum(tot_hits_is, 1.0))

        pf_val = np.where(tot_gl_val > 1e-9, tot_gw_val / tot_gl_val, 0.0)

    qual_mat = np.where(
        (tot_hits_is >= min_pooled_is_trades)
        & (tot_hits_val >= min_pooled_val_trades)
        & (pf_is >= 1.18)
        & (pf_val >= 1.15)
        & (t_is >= 3.0)
        & (pos_assets_is >= min_bread_is)
        & (pos_assets_val >= min_bread_val),
        t_is * np.log(np.clip(pf_val, 1.0, 3.0)) * (pos_assets_val / max(n_assets, 1)),
        -1.0,
    )

    flat = qual_mat.ravel()
    pos_idx = np.flatnonzero(flat > 0.0)
    if len(pos_idx) == 0:
        return []
    top_k = pos_idx[np.argsort(flat[pos_idx])[::-1][:40]]

    # Desduplicar por (direction, profile_id) para cubrir familias diversas y validar con Numba zero-overlap
    results: List[Dict] = []
    profile_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for flat_i in top_k:
        r_idx = int(flat_i // 16)
        col = int(flat_i % 16)
        direction = 1 if col < 8 else -1
        prof_id = col if col < 8 else col - 8
        key = (direction, prof_id)
        if profile_counts[key] >= 1:
            continue

        p = params_np[r_idx].copy()
        o = ops_np[r_idx].copy()
        a = active_np[r_idx].copy()

        # Evaluación exacta Numba no-solapada por cada bloque IS, VAL, TEST, BLIND_VAULT
        slice_stats = {}
        asset_pass_vault = 0
        for sl in ("is", "val", "test", "vault"):
            all_r, all_h = [], []
            pos_cnt = 0
            for sym, df_a, b, sp in asset_bundles:
                rs, _, _, hs = eval_rule_on_slice_nb(b, sp, sl, p, o, a, direction, prof_id, cost_mult=1.0)
                if len(rs) > 0:
                    all_r.append(rs)
                    all_h.append(hs)
                    if rs.sum() > 0:
                        pos_cnt += 1
            cat_r = np.concatenate(all_r) if all_r else np.empty(0, dtype=np.float64)
            cat_h = np.concatenate(all_h) if all_h else np.empty(0, dtype=np.float64)
            st = compute_trade_stats(cat_r, cat_h)
            st["pos_assets"] = int(pos_cnt)
            st["total_assets"] = int(n_assets)
            slice_stats[sl] = st
            if sl == "vault":
                asset_pass_vault = pos_cnt

        # Filtro limpio SOLO usando VAL y TEST (nunca mirando VAULT para seleccionar!)
        if slice_stats["val"]["pf"] < 1.12 or slice_stats["test"]["pf"] < 1.12:
            continue
        if slice_stats["test"]["n"] < max(25, min_pooled_val_trades // 2):
            continue

        # Stress 2x en TEST
        all_r2x, all_h2x = [], []
        for sym, df_a, b, sp in asset_bundles:
            rs2, _, _, hs2 = eval_rule_on_slice_nb(b, sp, "test", p, o, a, direction, prof_id, cost_mult=2.0)
            if len(rs2) > 0:
                all_r2x.append(rs2)
                all_h2x.append(hs2)
        st_2x = compute_trade_stats(np.concatenate(all_r2x) if all_r2x else np.empty(0), np.concatenate(all_h2x) if all_h2x else np.empty(0))
        if st_2x["pf"] < 1.05:
            continue

        profile_counts[key] += 1
        parts = [f"{FEATURE_NAMES[i]} {'>=' if o[i] >= 0 else '<='} {p[i]:.3f}" for i in range(5) if a[i]]
        desc = f"[{'LONG' if direction == 1 else 'SHORT'} | {EXIT_PROFILES[prof_id]['name']}] " + " AND ".join(parts)

        results.append({
            "class_group": class_label,
            "description": desc,
            "direction": "LONG" if direction == 1 else "SHORT",
            "dir_int": direction,
            "profile_id": prof_id,
            "exit_profile": EXIT_PROFILES[prof_id],
            "params": p.tolist(),
            "ops": o.tolist(),
            "active": a.tolist(),
            "conditions": [
                {"idx": int(i), "feature": FEATURE_NAMES[i], "op": ">=" if o[i] >= 0 else "<=", "threshold": round(float(p[i]), 4)}
                for i in range(5) if a[i]
            ],
            "is": slice_stats["is"],
            "val": slice_stats["val"],
            "test": slice_stats["test"],
            "test_2x_cost": st_2x,
            "blind_vault": slice_stats["vault"],
        })
        if len(results) >= 5:
            break

    return results
