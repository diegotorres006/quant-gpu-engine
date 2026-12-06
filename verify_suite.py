"""Suite de verificación rigurosa: causalidad, no-leakage, rechazo de ruido y recuperación de edge."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester import compute_chronological_splits, loop3_rigorous_backtest
from config import EngineConfig
from data_manager import AssetSpec
from features import compute_features_and_outcomes, evaluate_rule_mask, simulate_non_overlapping_trades_nb
from gpu_engine import CudaQuantAccelerator


def test_causality_and_no_overlap() -> None:
    rng = np.random.default_rng(42)
    n = 600
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n)))
    open_ = close * (1.0 + rng.normal(0.0, 0.004, n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, n))
    vol = rng.uniform(1e5, 5e5, n)

    b1 = compute_features_and_outcomes(open_, high, low, close, vol, cost_bps=5.0)
    # Alterar el futuro desde t=350 en adelante
    open2, high2, low2, close2, vol2 = open_.copy(), high.copy(), low.copy(), close.copy(), vol.copy()
    close2[350:] *= 4.5
    open2[350:] *= 4.5
    high2[350:] *= 4.5
    low2[350:] *= 4.5
    vol2[350:] *= 10.0
    b2 = compute_features_and_outcomes(open2, high2, low2, close2, vol2, cost_bps=5.0)

    assert np.allclose(b1["features"][:, :350], b2["features"][:, :350], atol=1e-7), "Leakage futuro detectado!"

    # Verificar que no hay solapamiento en simulador y que entrada es t+1
    mask = b1["features"][2] >= 0.55
    rets, entries, exits, holds = simulate_non_overlapping_trades_nb(
        mask, 60, 580, b1["open"], b1["high"], b1["low"], b1["close"], b1["atr"],
        1, 1, 10, 1.5, 2.5, b1["cost_frac"]
    )
    assert len(rets) > 10
    for k in range(len(entries)):
        assert mask[entries[k] - 1], "Entrada no coincide con señal[t] -> Open[t+1]"
        assert exits[k] >= entries[k]
        if k > 0:
            assert entries[k] > exits[k - 1], f"Solapamiento detectado en trade {k}"
    print("[PASS] Causalidad estricta y simulador cero-solapamiento")


def test_random_walk_rejection() -> None:
    rng = np.random.default_rng(777)
    n = 3000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.012, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.012, n))
    vol = rng.lognormal(12.0, 0.4, n)
    dates = pd.bdate_range("2012-01-01", periods=n)
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})

    cfg = EngineConfig()
    cfg.l3_require_multitf_check = False
    bundle = compute_features_and_outcomes(open_, high, low, close, vol, cost_bps=6.0)
    splits = compute_chronological_splits(n, cfg)
    gpu = CudaQuantAccelerator(use_gpu=True)

    cands = gpu.loop1_discover_edge(bundle, splits["is_start"], splits["is_end"], cfg, seed=12345)
    passed_any = False
    spec = AssetSpec(symbol="SYNTH_RW", yf_symbol="SYNTH_RW", asset_class="EQUITY_US", cost_bps=6.0)
    for c in cands:
        opt = gpu.loop2_optimize_plateau(bundle, c, splits["is_start"], splits["is_end"], cfg)
        if opt is not None:
            ok, _ = loop3_rigorous_backtest(spec, df, bundle, opt, splits, cfg, gpu)
            if ok:
                passed_any = True
    assert not passed_any, "Falso positivo en Random Walk puro!"
    print(f"[PASS] Rechazo de Random Walk puro (L1 cands={len(cands)}, L3 passed=False)")


def test_planted_edge_recovery() -> None:
    rng = np.random.default_rng(2026)
    n = 3500
    rets = rng.normal(0.0001, 0.010, n)
    vol = rng.lognormal(12.0, 0.25, n)
    # Inyectar un edge causal real cuando hay clímax de volumen + cierre fuerte:
    # Al cierre de t (cada ~18 barras), alto volumen + vela alcista -> t+1..t+3 suben +0.85%/día
    open_ = np.zeros(n)
    high = np.zeros(n)
    low = np.zeros(n)
    close = np.zeros(n)
    open_[0] = 100.0
    close[0] = 100.0
    high[0] = 101.0
    low[0] = 99.0

    planted_t = set(range(80, n - 20, 19))
    for t in range(1, n):
        open_[t] = close[t - 1]
        if (t - 1) in planted_t or (t - 2) in planted_t or (t - 3) in planted_t:
            r = rng.normal(0.009, 0.005)
        else:
            r = rets[t]
        close[t] = open_[t] * (1.0 + r)
        if t in planted_t:
            vol[t] = vol[max(0, t - 20):t].mean() * 2.4
            low[t] = min(open_[t], close[t]) * 0.985
            high[t] = max(open_[t], close[t]) * 1.001
            close[t] = low[t] + (high[t] - low[t]) * 0.88
        else:
            high[t] = max(open_[t], close[t]) * (1.0 + rng.uniform(0.001, 0.007))
            low[t] = min(open_[t], close[t]) * (1.0 - rng.uniform(0.001, 0.007))

    dates = pd.bdate_range("2010-01-01", periods=n)
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})

    cfg = EngineConfig()
    cfg.l3_require_multitf_check = False  # sintético solo D1
    bundle = compute_features_and_outcomes(open_, high, low, close, vol, cost_bps=5.0)
    splits = compute_chronological_splits(n, cfg)
    gpu = CudaQuantAccelerator(use_gpu=True)

    cands = gpu.loop1_discover_edge(bundle, splits["is_start"], splits["is_end"], cfg, seed=99)
    assert len(cands) > 0, "No encontró el edge inyectado en Bucle 1"
    spec = AssetSpec(symbol="SYNTH_EDGE", yf_symbol="SYNTH_EDGE", asset_class="EQUITY_US", cost_bps=5.0)
    recovered = False
    for c in cands:
        opt = gpu.loop2_optimize_plateau(bundle, c, splits["is_start"], splits["is_end"], cfg)
        if opt is None:
            continue
        ok, dossier = loop3_rigorous_backtest(spec, df, bundle, opt, splits, cfg, gpu)
        if ok:
            recovered = True
            print(
                f"[PASS] Edge inyectado recuperado y validado en Bucle 3: "
                f"PF_OOS={dossier['oos_combined']['pf']:.2f}, "
                f"Sharpe={dossier['oos_equity']['daily_sharpe']:.2f}, "
                f"MC={dossier['oos_monte_carlo']['mc_prob_profit']*100:.1f}%, "
                f"Rule={dossier['strategy']['description']}"
            )
            break
    assert recovered, "El edge inyectado no superó Bucle 2 + Bucle 3"


def test_v3_anti_snooping_controls() -> None:
    import pandas as pd
    from anti_snooping_stats import (
        benjamini_hochberg_fdr,
        compute_4block_splits,
        compute_deflated_sharpe_ratio,
    )
    from pepperstone_catalog import build_pepperstone_universe

    # 1. Todos los activos pertenecen al CSV oficial de Pepperstone
    pep_df = pd.read_csv(r"C:\cTraderLogs\pepperstone_todos_simbolos_full.csv")
    pep_set = set(pep_df["SIMBOLO"].astype(str))
    univ = build_pepperstone_universe(include_intl=False)
    assert len(univ) > 750
    for asset in univ:
        assert asset.mt5_symbol in pep_set, f"Símbolo fuera de Pepperstone: {asset.mt5_symbol}"

    # 2. Splits de 4 bloques strictly disjoint con purga >= 15 barras
    dates = pd.bdate_range("2010-01-01", periods=3200)
    sp = compute_4block_splits(pd.Series(dates), warmup_bars=60, purge_bars=15, vault_start_date="2023-10-01")
    assert sp is not None
    assert sp["is_end"] + 15 <= sp["val_start"]
    assert sp["val_end"] + 15 <= sp["test_start"]
    assert sp["test_end"] + 15 <= sp["vault_start"]
    assert sp["vault_start"] < sp["vault_end"]

    # 3. DSR penaliza por mayor número de pruebas M_eff y BH-FDR controla falsos positivos
    rng = np.random.default_rng(101)
    sample_r = rng.normal(0.008, 0.025, 45)
    d_low = compute_deflated_sharpe_ratio(sample_r, effective_trials=10)["dsr"]
    d_high = compute_deflated_sharpe_ratio(sample_r, effective_trials=500)["dsr"]
    assert d_low > d_high, "DSR debe bajar al aumentar pruebas múltiples M_eff"

    q_vals, passed = benjamini_hochberg_fdr([0.0001, 0.002, 0.40, 0.90], alpha=0.05)
    assert q_vals[0] <= q_vals[1] <= q_vals[2] <= q_vals[3]
    assert passed[0] and not passed[2]
    print(f"[PASS] V3 Pepperstone Universe ({len(univ)} activos), 4-Block Purge & DSR/BH-FDR")


if __name__ == "__main__":
    test_causality_and_no_overlap()
    test_random_walk_rejection()
    test_planted_edge_recovery()
    test_v3_anti_snooping_controls()
    print("TODAS LAS PRUEBAS DE VERIFICACION PASARON OK.")
