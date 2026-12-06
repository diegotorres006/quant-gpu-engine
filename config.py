"""Configuración central V2.0 del Motor Cuantitativo GPU + 32 Hilos (Anti-Overfitting)."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List


BASE_DIR = Path(r"C:\cTraderLogs\PROYECTO_QUANT_GPU_ENGINE")
EXISTING_STOCK_CACHE = Path(r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\cache")

GLOBAL_DATA_CACHE = BASE_DIR / "data_cache"
DISCOVERIES_DIR = BASE_DIR / "discoveries"
LOGS_DIR = BASE_DIR / "logs"
STATE_FILE = BASE_DIR / "engine_state.json"
TELEMETRY_FILE = BASE_DIR / "telemetry.json"
USER_CONFIG_FILE = BASE_DIR / "config.json"
STOP_FLAG_FILE = BASE_DIR / "STOP.flag"
PAUSE_FLAG_FILE = BASE_DIR / "PAUSE.flag"


# Los 5 parámetros causales (máximo 5, adimensionales, válidos multi-activo)
FEATURE_NAMES: List[str] = [
    "vol_rel",     # P1: Volumen relativo respecto a SMA(20)[t-1]
    "range_atr",   # P2: Rango de movimiento (High-Low) / ATR14[t-1]
    "close_pos",   # P3: Posición del cierre en el rango (C-L)/(H-L) [IBS]
    "ext_z",       # P4: Extensión 5D normalizada por volatilidad (C[t]-C[t-5])/(ATR14[t-1]*sqrt(5))
    "trend_dist",  # P5: Régimen de tendencia (C[t]-EMA50[t])/ATR14[t-1]
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "vol_rel": "Volumen Relativo (V[t] / SMA20_V[t-1])",
    "range_atr": "Rango Normalizado ((H-L) / ATR14[t-1])",
    "close_pos": "Posición Cierre en Rango ((C-L)/(H-L))",
    "ext_z": "Extensión 5D en ATRs",
    "trend_dist": "Distancia a EMA50 en ATRs",
}


# Costes realistas ida+vuelta en basis points (bps = 0.01%) por clase de activo
ASSET_CLASS_COST_BPS: Dict[str, float] = {
    "MT5_FOREX": 2.2,
    "MT5_METAL": 4.5,
    "MT5_COMMODITY": 7.0,
    "MT5_INDEX": 2.8,
    "MT5_CRYPTO": 15.0,
    "FOREX_FUTURES": 2.5,
    "FOREX_MAJOR": 2.5,
    "FOREX_CROSS": 4.5,
    "INDEX_FUTURES": 3.0,
    "INDEX_ETF": 4.0,
    "INDEX": 4.0,
    "EQUITY_US": 6.0,
    "COMMODITY": 8.0,
    "CRYPTO": 16.0,
}


# Universo global multi-activo (con volumen real en CME Futures FX/Índices, Crypto, Commodities, ETFs)
GLOBAL_MULTI_ASSET_UNIVERSE: Dict[str, List[str]] = {
    "FOREX_FUTURES": [
        "6E=F", "6B=F", "6J=F", "6A=F", "6C=F", "6S=F",
        "FXE", "FXY", "FXB", "UUP",
    ],
    "FOREX_MAJOR": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
        "USDCAD=X", "USDCHF=X", "NZDUSD=X",
    ],
    "FOREX_CROSS": [
        "EURJPY=X", "GBPJPY=X", "EURGBP=X", "AUDJPY=X",
        "EURAUD=X", "EURCAD=X", "GBPAUD=X", "CADJPY=X",
        "CHFJPY=X", "NZDJPY=X", "EURCHF=X",
    ],
    "CRYPTO": [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
        "ADA-USD", "DOGE-USD", "AVAX-USD", "LINK-USD", "LTC-USD",
        "BCH-USD", "ATOM-USD",
    ],
    "COMMODITY": [
        "GC=F", "SI=F", "HG=F", "PL=F", "PA=F",
        "CL=F", "BZ=F", "NG=F", "RB=F", "HO=F",
        "ZC=F", "ZW=F", "ZS=F", "KC=F", "SB=F", "CC=F", "CT=F",
    ],
    "INDEX_FUTURES": [
        "ES=F", "NQ=F", "YM=F", "RTY=F", "ZB=F", "ZN=F",
    ],
    "INDEX_ETF": [
        "SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "SHY", "HYG", "LQD", "TIP",
        "GLD", "SLV", "USO", "UNG", "EFA", "EEM", "FXI", "EWJ", "EWZ",
        "XLF", "XLE", "XLK", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "SMH",
        "GDX", "GDXJ", "OIH", "KRE", "SOXX", "ACWI", "CIBR", "DVY", "ICLN",
    ],
    "INDEX": [
        "^GSPC", "^NDX", "^DJI", "^RUT", "^FTSE", "^GDAXI", "^N225",
    ],
}


@dataclass
class EngineConfig:
    # Paralelismo CPU (32 hilos con Numba nogil=True) + GPU RTX 5060
    cpu_workers: int = 32
    use_gpu: bool = True
    gpu_batch_hypotheses: int = 16384
    gpu_perm_runs_is: int = 4000
    gpu_perm_runs_oos: int = 4000
    gpu_mc_runs_oos: int = 10000
    dashboard_port: int = 8765

    # Filtros de historia y liquidez real
    min_daily_bars: int = 2000           # ~8 años mínimo (evita IPOs recientes o bonos cortos)
    min_crypto_bars: int = 1500          # Cripto tiene historia más corta (~6 años)
    min_dollar_volume_usd: float = 5_000_000.0  # >= $5M/día volumen mediano para EQUITY_US
    warmup_bars: int = 60
    purge_bars: int = 15
    is_fraction: float = 0.55
    oos1_fraction: float = 0.225
    oos2_fraction: float = 0.225

    # Bucle 1: Descubrimiento estadístico estricto en IS (corrección multiplicidad)
    l1_min_trades_is: int = 50
    l1_min_pf_is: float = 1.45
    l1_min_tstat_is: float = 3.20
    l1_min_winrate_is: float = 0.35
    l1_max_perm_p_is: float = 0.0025
    l1_hypotheses_per_asset: int = 65536  # 65,536 x 16 = 1,048,576 evaluaciones/activo

    # Bucle 2: Optimización robusta por meseta + Walk-Forward en IS
    l2_min_plateau_ratio: float = 0.65
    l2_min_wf_folds_pass: int = 2
    l2_min_wf_pf: float = 1.25

    # Bucle 3: Backtesting riguroso OOS + Benchmark Alpha + Multi-TF + Stress
    l3_min_trades_oos: int = 32
    l3_min_trades_each_oos: int = 12
    l3_min_pf_oos1: float = 1.20
    l3_min_pf_oos2: float = 1.20
    l3_min_pf_oos_total: float = 1.35
    l3_min_sharpe_oos: float = 0.80
    l3_min_tstat_oos: float = 2.30
    l3_max_dd_oos_pct: float = 30.0
    l3_min_subperiods_pass: int = 3       # >= 3 de 4 subperiodos OOS positivos
    l3_min_pf_2x_cost: float = 1.15
    l3_min_mc_prob_profit: float = 0.95
    l3_max_perm_p_oos: float = 0.012
    l3_require_beat_bh_long: bool = True  # LONG debe superar Sharpe B&H o lograr Sharpe >= 1.05 con <=20% exposición
    l3_require_multitf_check: bool = True

    # Notificaciones
    enable_windows_toast: bool = True
    enable_sound_alert: bool = False
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Comportamiento del bucle infinito
    refresh_data_on_cycle: bool = True
    sleep_between_cycles_sec: float = 1.5


def load_config(profile: str = "default") -> EngineConfig:
    cfg = EngineConfig()
    if USER_CONFIG_FILE.exists():
        try:
            raw = json.loads(USER_CONFIG_FILE.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        except Exception:
            pass
    else:
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        USER_CONFIG_FILE.write_text(
            json.dumps(asdict(cfg), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if profile == "macro":
        cfg.min_daily_bars = 1500
        cfg.l1_min_trades_is = 45
        cfg.l1_min_pf_is = 1.24
        cfg.l1_min_tstat_is = 2.65
        cfg.l1_min_winrate_is = 0.34
        cfg.l1_max_perm_p_is = 0.005
        cfg.l2_min_plateau_ratio = 0.60
        cfg.l2_min_wf_pf = 1.15
        cfg.l3_min_trades_oos = 28
        cfg.l3_min_trades_each_oos = 10
        cfg.l3_min_pf_oos1 = 1.12
        cfg.l3_min_pf_oos2 = 1.12
        cfg.l3_min_pf_oos_total = 1.20
        cfg.l3_min_sharpe_oos = 0.55
        cfg.l3_min_tstat_oos = 2.00
        cfg.l3_min_pf_2x_cost = 1.08
        cfg.l3_min_mc_prob_profit = 0.92
        cfg.l3_max_perm_p_oos = 0.015
    return cfg
