"""Cálculo causal de los 5 parámetros y simulación exacta bar-a-bar con Numba."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False, nogil=True)
def _compute_5_features_nb(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Calcula estrictamente causalmente las 5 features al cierre de la barra t:
      0: vol_rel    = volume[t] / SMA(volume, 20)[t-1]  (o 1.0 si no hay volumen)
      1: range_atr  = (high[t] - low[t]) / ATR14[t-1]
      2: close_pos  = (close[t] - low[t]) / (high[t] - low[t])
      3: ext_z      = (close[t] - close[t-5]) / (ATR14[t-1] * sqrt(5))
      4: trend_dist = (close[t] - EMA50[t]) / ATR14[t-1]
    Devuelve (features[5, N], atr14[N], has_volume).
    """
    n = len(close)
    feats = np.zeros((5, n), dtype=np.float32)
    atr = np.zeros(n, dtype=np.float64)
    tr = np.zeros(n, dtype=np.float64)

    # Verificar si el activo tiene volumen real (>0 en >30% de barras)
    nz_vol = 0
    for i in range(n):
        if volume[i] > 0.0:
            nz_vol += 1
    has_volume = nz_vol > int(0.30 * n)

    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl >= hc else hc
        if lc > m:
            m = lc
        tr[i] = m

    # ATR14 de Wilder
    alpha_atr = 1.0 / 14.0
    s = 0.0
    init_end = 14 if n >= 14 else n
    for i in range(init_end):
        s += tr[i]
    if init_end > 0:
        atr[init_end - 1] = s / init_end
    for i in range(init_end, n):
        atr[i] = atr[i - 1] * (1.0 - alpha_atr) + tr[i] * alpha_atr

    # EMA50
    ema50 = np.zeros(n, dtype=np.float64)
    alpha_ema = 2.0 / 51.0
    ema50[0] = close[0]
    for i in range(1, n):
        ema50[i] = close[i] * alpha_ema + ema50[i - 1] * (1.0 - alpha_ema)

    # Suma móvil de volumen previo de 20 días (excluye barra t para causalidad limpia)
    vol_prefix = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        v = volume[i] if volume[i] > 0.0 else 0.0
        vol_prefix[i + 1] = vol_prefix[i] + v

    sqrt5 = np.sqrt(5.0)
    for i in range(21, n):
        prev_atr = atr[i - 1]
        if prev_atr <= 1e-12:
            prev_atr = close[i - 1] * 0.01 + 1e-9

        # P1: vol_rel
        if has_volume:
            mean_v = (vol_prefix[i] - vol_prefix[i - 20]) / 20.0
            if mean_v > 0.0:
                vr = volume[i] / mean_v
                if vr > 20.0:
                    vr = 20.0
            else:
                vr = 1.0
        else:
            vr = 1.0
        feats[0, i] = vr

        # P2: range_atr
        rng = high[i] - low[i]
        ra = rng / prev_atr
        if ra > 15.0:
            ra = 15.0
        feats[1, i] = ra

        # P3: close_pos (IBS)
        if rng > 1e-12:
            cp = (close[i] - low[i]) / rng
            if cp < 0.0:
                cp = 0.0
            elif cp > 1.0:
                cp = 1.0
        else:
            cp = 0.5
        feats[2, i] = cp

        # P4: ext_z
        ez = (close[i] - close[i - 5]) / (prev_atr * sqrt5)
        if ez > 12.0:
            ez = 12.0
        elif ez < -12.0:
            ez = -12.0
        feats[3, i] = ez

        # P5: trend_dist
        td = (close[i] - ema50[i]) / prev_atr
        if td > 15.0:
            td = 15.0
        elif td < -15.0:
            td = -15.0
        feats[4, i] = td

    return feats, atr, has_volume


@njit(cache=True, fastmath=False, nogil=True)
def precompute_exit_outcomes_nb(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    horizons: np.ndarray,
    sl_mults: np.ndarray,
    tp_mults: np.ndarray,
    max_hold_barriers: np.ndarray,
    cost_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precalcula los retornos netos causales (descontando cost_frac ida+vuelta) si
    la señal dispara al cierre de la barra t y se ejecuta en Open[t+1].

    Salida:
      ret_long[K, N]: K = len(horizons) + len(sl_mults)
      ret_short[K, N]
    """
    n = len(close)
    nh = len(horizons)
    nb = len(sl_mults)
    k_tot = nh + nb
    ret_long = np.zeros((k_tot, n), dtype=np.float32)
    ret_short = np.zeros((k_tot, n), dtype=np.float32)

    # 1. Horizontes fijos H días: entrada Open[t+1], salida Close[t+H]
    for hi in range(nh):
        h = int(horizons[hi])
        for t in range(n - h - 1):
            entry = open_[t + 1]
            exit_p = close[t + h]
            if entry > 1e-12 and exit_p > 1e-12:
                rl = (exit_p - entry) / entry - cost_frac
                rs = (entry - exit_p) / entry - cost_frac
                ret_long[hi, t] = rl
                ret_short[hi, t] = rs

    # 2. Barreras ATR causales (SL/TP): entrada Open[t+1], ATR[t] conocido al cierre t
    # Conservador: si en una vela chocan SL y TP a la vez, asume SL primero.
    for bi in range(nb):
        sl_m = sl_mults[bi]
        tp_m = tp_mults[bi]
        mh = int(max_hold_barriers[bi])
        idx = nh + bi
        for t in range(n - 2):
            entry = open_[t + 1]
            a = atr[t]
            if entry <= 1e-12 or a <= 1e-12:
                continue
            end_j = t + mh
            if end_j >= n:
                end_j = n - 1

            # LONG
            sl_p = entry - sl_m * a
            tp_p = entry + tp_m * a
            exit_p = close[end_j]
            for j in range(t + 1, end_j + 1):
                # Gap en apertura
                if open_[j] <= sl_p:
                    exit_p = open_[j]
                    break
                if open_[j] >= tp_p:
                    exit_p = open_[j]
                    break
                # Intra-barra (conservador: SL antes que TP)
                if low[j] <= sl_p:
                    exit_p = sl_p
                    break
                if high[j] >= tp_p:
                    exit_p = tp_p
                    break
            ret_long[idx, t] = (exit_p - entry) / entry - cost_frac

            # SHORT
            sl_ps = entry + sl_m * a
            tp_ps = entry - tp_m * a
            exit_ps = close[end_j]
            for j in range(t + 1, end_j + 1):
                if open_[j] >= sl_ps:
                    exit_ps = open_[j]
                    break
                if open_[j] <= tp_ps:
                    exit_ps = open_[j]
                    break
                if high[j] >= sl_ps:
                    exit_ps = sl_ps
                    break
                if low[j] <= tp_ps:
                    exit_ps = tp_ps
                    break
            ret_short[idx, t] = (entry - exit_ps) / entry - cost_frac

    return ret_long, ret_short


@njit(cache=True, fastmath=False, nogil=True)
def simulate_non_overlapping_trades_nb(
    signal_mask: np.ndarray,
    start_idx: int,
    end_idx: int,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    direction: int,
    exit_type: int,     # 0 = fixed horizon, 1 = ATR barrier
    hold_bars: int,
    sl_mult: float,
    tp_mult: float,
    cost_frac: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulador secuencial exacto sin solapamiento de operaciones y sin look-ahead.
    Retorna arrays por operación:
      (trade_returns, entry_indices, exit_indices, hold_durations)
    """
    max_trades = max(1, (end_idx - start_idx) + 1)
    rets = np.empty(max_trades, dtype=np.float64)
    entries = np.empty(max_trades, dtype=np.int64)
    exits = np.empty(max_trades, dtype=np.int64)
    holds = np.empty(max_trades, dtype=np.int64)
    cnt = 0

    t = start_idx
    n = len(close)
    limit = end_idx if end_idx < n - 1 else n - 2

    while t < limit:
        if signal_mask[t]:
            entry_bar = t + 1
            entry_p = open_[entry_bar]
            a = atr[t]
            if entry_p <= 1e-12 or a <= 1e-12:
                t += 1
                continue

            max_j = t + hold_bars
            if max_j >= n:
                break

            exit_bar = max_j
            exit_p = close[max_j]

            if exit_type == 1:
                if direction == 1:
                    sl_p = entry_p - sl_mult * a
                    tp_p = entry_p + tp_mult * a
                    for j in range(entry_bar, max_j + 1):
                        if open_[j] <= sl_p:
                            exit_p = open_[j]
                            exit_bar = j
                            break
                        if open_[j] >= tp_p:
                            exit_p = open_[j]
                            exit_bar = j
                            break
                        if low[j] <= sl_p:
                            exit_p = sl_p
                            exit_bar = j
                            break
                        if high[j] >= tp_p:
                            exit_p = tp_p
                            exit_bar = j
                            break
                else:
                    sl_p = entry_p + sl_mult * a
                    tp_p = entry_p - tp_mult * a
                    for j in range(entry_bar, max_j + 1):
                        if open_[j] >= sl_p:
                            exit_p = open_[j]
                            exit_bar = j
                            break
                        if open_[j] <= tp_p:
                            exit_p = open_[j]
                            exit_bar = j
                            break
                        if high[j] >= sl_p:
                            exit_p = sl_p
                            exit_bar = j
                            break
                        if low[j] <= tp_p:
                            exit_p = tp_p
                            exit_bar = j
                            break

            if direction == 1:
                r = (exit_p - entry_p) / entry_p - cost_frac
            else:
                r = (entry_p - exit_p) / entry_p - cost_frac

            rets[cnt] = r
            entries[cnt] = entry_bar
            exits[cnt] = exit_bar
            holds[cnt] = (exit_bar - entry_bar) + 1
            cnt += 1

            # Avanzar hasta después de cerrar la operación (cero solapamiento)
            t = exit_bar + 1
        else:
            t += 1

    return rets[:cnt], entries[:cnt], exits[:cnt], holds[:cnt]


# Catálogo estándar de esquemas de salida evaluados por el motor
EXIT_PROFILES: List[Dict] = [
    {"id": 0, "name": "H1",  "exit_type": 0, "hold": 1,  "sl": 0.0, "tp": 0.0},
    {"id": 1, "name": "H3",  "exit_type": 0, "hold": 3,  "sl": 0.0, "tp": 0.0},
    {"id": 2, "name": "H5",  "exit_type": 0, "hold": 5,  "sl": 0.0, "tp": 0.0},
    {"id": 3, "name": "H10", "exit_type": 0, "hold": 10, "sl": 0.0, "tp": 0.0},
    {"id": 4, "name": "ATR_1.2_2.0_H10", "exit_type": 1, "hold": 10, "sl": 1.2, "tp": 2.0},
    {"id": 5, "name": "ATR_1.5_2.5_H12", "exit_type": 1, "hold": 12, "sl": 1.5, "tp": 2.5},
    {"id": 6, "name": "ATR_1.5_3.0_H15", "exit_type": 1, "hold": 15, "sl": 1.5, "tp": 3.0},
    {"id": 7, "name": "ATR_2.0_3.5_H15", "exit_type": 1, "hold": 15, "sl": 2.0, "tp": 3.5},
]


def compute_features_and_outcomes(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    cost_bps: float,
) -> Dict:
    """Wrapper limpio para calcular features y resultados de salida precomputados."""
    o = np.ascontiguousarray(open_, dtype=np.float64)
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    v = np.ascontiguousarray(volume, dtype=np.float64)

    feats, atr, has_volume = _compute_5_features_nb(o, h, l, c, v)

    horizons = np.array([1, 3, 5, 10], dtype=np.int64)
    sl_mults = np.array([1.2, 1.5, 1.5, 2.0], dtype=np.float64)
    tp_mults = np.array([2.0, 2.5, 3.0, 3.5], dtype=np.float64)
    max_holds = np.array([10, 12, 15, 15], dtype=np.int64)
    cost_frac = cost_bps / 10000.0

    ret_long, ret_short = precompute_exit_outcomes_nb(
        o, h, l, c, atr, horizons, sl_mults, tp_mults, max_holds, cost_frac
    )

    return {
        "features": feats,
        "atr": atr,
        "has_volume": bool(has_volume),
        "ret_long": ret_long,
        "ret_short": ret_short,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "cost_frac": cost_frac,
    }


@njit(cache=True, fastmath=False, nogil=True)
def evaluate_rule_mask_nb(features: np.ndarray, params: np.ndarray, ops: np.ndarray, active: np.ndarray) -> np.ndarray:
    n = features.shape[1]
    mask = np.ones(n, dtype=np.bool_)
    for t in range(n):
        ok = True
        for i in range(5):
            if active[i]:
                val = features[i, t]
                thr = params[i]
                if ops[i] >= 0:
                    if val < thr:
                        ok = False
                        break
                else:
                    if val > thr:
                        ok = False
                        break
        mask[t] = ok
    return mask


def evaluate_rule_mask(features: np.ndarray, params: np.ndarray, ops: np.ndarray, active: np.ndarray) -> np.ndarray:
    """
    Evalúa una regla de <=5 parámetros sobre features[5, N] con Numba nogil=True.
    ops[i]: +1 (>= threshold), -1 (<= threshold)
    active[i]: 1 si parámetro i activo, 0 si inactivo
    """
    return evaluate_rule_mask_nb(features, params, ops, active)
