"""Preparación ligera de activos en memoria compartida con Numba nogil=True (32 hilos)."""
from __future__ import annotations

from typing import Optional, Tuple

from data_manager import AssetSpec, load_asset_daily, passes_liquidity_filter
from features import compute_features_and_outcomes


def prepare_asset_bundle(
    spec: AssetSpec,
    force_refresh: bool,
    min_daily_bars: int,
    min_crypto_bars: int,
    min_dollar_volume_usd: float,
    warmup_bars: int,
    purge_bars: int,
    is_fraction: float,
) -> Optional[Tuple]:
    """
    Carga datos diarios, aplica filtro de liquidez e historial mínimo,
    calcula las 5 features causales y precalcula retornos netos (Numba nogil=True).
    """
    try:
        df = load_asset_daily(spec, force_refresh=force_refresh)
        if not passes_liquidity_filter(
            df, spec, min_daily_bars, min_crypto_bars, min_dollar_volume_usd
        ):
            return None

        bundle = compute_features_and_outcomes(
            df["open"].values,
            df["high"].values,
            df["low"].values,
            df["close"].values,
            df["volume"].values,
            cost_bps=spec.cost_bps,
        )
        req_bars = min_crypto_bars if spec.asset_class == "CRYPTO" else min_daily_bars
        usable = len(df) - warmup_bars - 16
        if usable < req_bars - warmup_bars:
            return None

        is_len = int(usable * is_fraction)
        oos1_len = int(usable * 0.225)
        is_start = warmup_bars
        is_end = is_start + is_len
        oos1_start = is_end + int(purge_bars)
        oos1_end = oos1_start + oos1_len
        oos2_start = oos1_end + int(purge_bars)
        oos2_end = len(df) - 2
        if (oos1_end - oos1_start) < 200 or (oos2_end - oos2_start) < 200:
            return None

        splits = {
            "is_start": is_start,
            "is_end": is_end,
            "oos1_start": oos1_start,
            "oos1_end": oos1_end,
            "oos2_start": oos2_start,
            "oos2_end": oos2_end,
        }
        return (spec, df, bundle, splits)
    except Exception:
        return None
