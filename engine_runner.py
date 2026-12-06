"""Orquestador V2.0: 32 Hilos Numba nogil=True + RTX 5060 CUDA + Caché RAM + Bucle 3 Asíncrono."""
from __future__ import annotations

import datetime
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from backtester import loop3_rigorous_backtest
from config import (
    BASE_DIR,
    DISCOVERIES_DIR,
    LOGS_DIR,
    PAUSE_FLAG_FILE,
    STOP_FLAG_FILE,
    TELEMETRY_FILE,
    load_config,
)
from dashboard import start_dashboard_background
from data_manager import AssetSpec, build_asset_catalog, build_macro_catalog, prefetch_global_assets
from features import compute_features_and_outcomes, evaluate_rule_mask, simulate_non_overlapping_trades_nb
from gpu_engine import CudaQuantAccelerator, RuleCandidate
from mt5_prefetch import prefetch_mt5_macro
from notifier import emit_discovery_notification
from worker_prep import prepare_asset_bundle


def _warmup_numba_cache() -> None:
    """Precompila funciones Numba antes de lanzar los 32 hilos."""
    d_n = 120
    arr = np.linspace(100.0, 110.0, d_n, dtype=np.float64)
    vol = np.full(d_n, 1000.0, dtype=np.float64)
    bundle = compute_features_and_outcomes(arr, arr + 1.0, arr - 1.0, arr + 0.2, vol, cost_bps=5.0)
    mask = evaluate_rule_mask(
        bundle["features"],
        np.zeros(5, dtype=np.float32),
        np.ones(5, dtype=np.int8),
        np.array([1, 0, 0, 0, 0], dtype=np.int8),
    )
    simulate_non_overlapping_trades_nb(
        mask, 60, 115, bundle["open"], bundle["high"], bundle["low"], bundle["close"],
        bundle["atr"], 1, 1, 5, 1.5, 2.5, 0.0005
    )


def _load_existing_discovery_keys() -> Set[str]:
    keys: Set[str] = set()
    if DISCOVERIES_DIR.exists():
        for p in DISCOVERIES_DIR.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                st = d["strategy"]
                keys.add(f"{d['symbol']}|{st['direction']}")
            except Exception:
                pass
    return keys


def _write_telemetry(payload: Dict) -> None:
    try:
        tmp = TELEMETRY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(TELEMETRY_FILE)
    except Exception:
        pass


def _log_line(log_path: Path, msg: str, log_lock: threading.Lock) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with log_lock:
        print(line, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def run_engine(
    max_cycles: Optional[int] = None,
    max_assets_per_cycle: Optional[int] = None,
    no_dashboard: bool = False,
    universe: str = "all",
    profile: str = "default",
) -> None:
    cfg = load_config(profile=profile)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    DISCOVERIES_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FLAG_FILE.unlink(missing_ok=True)

    log_path = LOGS_DIR / f"engine_{datetime.datetime.now().strftime('%Y%m%d')}.log"
    log_lock = threading.Lock()
    state_lock = threading.Lock()

    if not no_dashboard:
        start_dashboard_background(port=cfg.dashboard_port)
        _log_line(log_path, f"Dashboard en vivo disponible en http://127.0.0.1:{cfg.dashboard_port}", log_lock)

    _warmup_numba_cache()

    gpu_acc = CudaQuantAccelerator(use_gpu=cfg.use_gpu)
    _log_line(
        log_path,
        f"Motor V2.0 ({universe.upper()}/{profile.upper()}) | GPU: {gpu_acc.device_name} (CUDA={gpu_acc.use_gpu}) | "
        f"Hilos CPU nogil: {cfg.cpu_workers}/{os.cpu_count()} | "
        f"Filtros: PF_IS>={cfg.l1_min_pf_is}, t_IS>={cfg.l1_min_tstat_is}, p_IS<={cfg.l1_max_perm_p_is}, "
        f"OOS_Sharpe>={cfg.l3_min_sharpe_oos}, p_OOS<={cfg.l3_max_perm_p_oos}",
        log_lock,
    )

    if universe == "macro":
        _log_line(log_path, "Sincronizando datos D1 reales de Pepperstone MT5...", log_lock)
        n_mt5 = prefetch_mt5_macro(force=False)
        _log_line(log_path, f"Símbolos Pepperstone MT5 listos: {n_mt5}", log_lock)
        catalog = build_macro_catalog()
    else:
        catalog = build_asset_catalog()

    _log_line(
        log_path,
        f"Catálogo ({universe}): {len(catalog)} símbolos cargados.",
        log_lock,
    )

    _log_line(log_path, "Verificando/precargando activos globales en paralelo...", log_lock)
    n_prefetched = prefetch_global_assets(catalog, max_workers=min(16, cfg.cpu_workers))
    if n_prefetched > 0:
        _log_line(log_path, f"Activos globales descargados a caché local: {n_prefetched}", log_lock)

    known_keys = _load_existing_discovery_keys()

    stats = {
        "cycle": 0,
        "assets_scanned": 0,
        "loop1_hits": 0,
        "loop2_hits": 0,
        "loop3_discoveries": len(known_keys),
        "hypotheses_total": 0,
        "hypotheses_per_sec": 0,
        "current_asset": "-",
        "stage": "Inicializando",
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _write_telemetry(stats)

    # Caché en RAM de activos ya preparados para evitar relectura CSV en cada ciclo (~2 GB máx)
    prepared_cache: Dict[str, Tuple] = {}
    t0_global = time.perf_counter()
    cycle = 0

    def run_l3_task(spec: AssetSpec, df_d1, bundle: Dict, opt_cand: RuleCandidate, splits: Dict[str, int], d_key: str) -> None:
        with state_lock:
            if d_key in known_keys:
                return
        passed, result = loop3_rigorous_backtest(
            spec, df_d1, bundle, opt_cand, splits, cfg, gpu_acc
        )
        if passed:
            with state_lock:
                if d_key in known_keys:
                    return
                known_keys.add(d_key)
                stats["loop3_discoveries"] += 1
            info = emit_discovery_notification(result, cfg)
            _log_line(
                log_path,
                f"  *** [B3 ÉLITE OOS!] {spec.symbol} ({spec.asset_class}) | Score={result['quality_score']:.1f} *** "
                f"PF_OOS={result['oos_combined']['pf']:.2f} (OOS1={result['oos1']['pf']:.2f}, OOS2={result['oos2']['pf']:.2f}) | "
                f"Sharpe={result['oos_equity']['daily_sharpe']:.2f} vs B&H={result['oos_equity']['bh_sharpe']:.2f} | "
                f"MC={result['oos_monte_carlo']['mc_prob_profit']*100:.1f}% | p_OOS={result['p_perm_oos']:.4f} | "
                f"Dossier: {info['html_path']}",
                log_lock,
            )
        else:
            _log_line(
                log_path,
                f"  [B3 REJECT] {spec.symbol}: {result.get('reject_reason', 'OOS gate')}",
                log_lock,
            )

    with ThreadPoolExecutor(max_workers=cfg.cpu_workers) as cpu_pool, ThreadPoolExecutor(max_workers=8) as l3_pool:
        l3_futures: Set[Future] = set()

        while True:
            if STOP_FLAG_FILE.exists():
                _log_line(log_path, "STOP.flag detectado. Cerrando motor limpiamente...", log_lock)
                break
            if max_cycles is not None and cycle >= max_cycles:
                break

            cycle += 1
            with state_lock:
                stats["cycle"] = cycle
            cycle_catalog = catalog[:max_assets_per_cycle] if max_assets_per_cycle else catalog
            force_refresh = (cycle > 1 and cfg.refresh_data_on_cycle and (cycle % 5 == 0))
            _log_line(log_path, f"=== INICIANDO CICLO {cycle} ({len(cycle_catalog)} activos | modo={(cycle % 4)}) ===", log_lock)

            # En ciclo 1 o cuando toca refresco, preparamos en paralelo usando los 32 hilos Numba nogil
            pending_prep = {}
            ready_items: List[Tuple] = []

            for a_idx, spec in enumerate(cycle_catalog):
                need_prep = (spec.symbol not in prepared_cache) or (force_refresh and spec.asset_class != "EQUITY_US")
                if not need_prep:
                    cached = prepared_cache.get(spec.symbol)
                    if cached is not None:
                        ready_items.append((a_idx, cached))
                else:
                    fut = cpu_pool.submit(
                        prepare_asset_bundle,
                        spec,
                        force_refresh and (spec.asset_class != "EQUITY_US"),
                        cfg.min_daily_bars,
                        cfg.min_crypto_bars,
                        cfg.min_dollar_volume_usd,
                        cfg.warmup_bars,
                        cfg.purge_bars,
                        cfg.is_fraction,
                    )
                    pending_prep[fut] = (a_idx, spec)

            # Combinar iteración: primero los ya cacheados, luego conforme terminen los 32 hilos
            def process_prepared(a_idx: int, prepared: Optional[Tuple]) -> None:
                if prepared is None:
                    return
                spec, df_d1, bundle, splits = prepared
                prepared_cache[spec.symbol] = prepared

                while PAUSE_FLAG_FILE.exists() and not STOP_FLAG_FILE.exists():
                    with state_lock:
                        stats["stage"] = "PAUSADO"
                        _write_telemetry(stats)
                    time.sleep(0.8)

                if STOP_FLAG_FILE.exists():
                    return

                with state_lock:
                    stats["assets_scanned"] += 1
                    stats["current_asset"] = f"{spec.symbol} ({spec.asset_class})"
                    stats["stage"] = "Bucle 1: Descubrimiento GPU (IS)"

                seed = (cycle * 1_000_003 + a_idx * 7919) & 0x7FFFFFFF
                try:
                    l1_cands = gpu_acc.loop1_discover_edge(
                        bundle, splits["is_start"], splits["is_end"], cfg,
                        seed=seed, cycle=cycle, cpu_pool=cpu_pool,
                    )
                except Exception as ex:
                    _log_line(log_path, f"Error Bucle 1 en {spec.symbol}: {ex}", log_lock)
                    l1_cands = []

                elapsed = max(time.perf_counter() - t0_global, 0.1)
                with state_lock:
                    stats["hypotheses_total"] = gpu_acc.total_hypotheses_evaluated
                    stats["hypotheses_per_sec"] = int(gpu_acc.total_hypotheses_evaluated / elapsed)

                if l1_cands:
                    with state_lock:
                        stats["loop1_hits"] += 1
                    _log_line(
                        log_path,
                        f"[B1 HIT] {spec.symbol} ({spec.asset_class}): {len(l1_cands)} | "
                        f"PF_IS={l1_cands[0].is_metrics['pf']:.2f}, t={l1_cands[0].is_metrics['t_stat']:.2f}, p_perm={l1_cands[0].p_perm_is:.4f}",
                        log_lock,
                    )

                    b2_seen_this_asset: Set[Tuple] = set()
                    for cand in l1_cands[:3]:
                        if STOP_FLAG_FILE.exists():
                            break
                        with state_lock:
                            stats["stage"] = f"Bucle 2: Meseta GPU ({spec.symbol})"
                            _write_telemetry(stats)

                        opt_cand = gpu_acc.loop2_optimize_plateau(
                            bundle, cand, splits["is_start"], splits["is_end"], cfg
                        )
                        elapsed = max(time.perf_counter() - t0_global, 0.1)
                        with state_lock:
                            stats["hypotheses_total"] = gpu_acc.total_hypotheses_evaluated
                            stats["hypotheses_per_sec"] = int(gpu_acc.total_hypotheses_evaluated / elapsed)

                        if opt_cand is None:
                            continue

                        # Deduplicar convergencia idéntica en Bucle 2 antes de enviar a Bucle 3
                        b2_sig = (
                            opt_cand.direction,
                            opt_cand.profile_id,
                            tuple(round(float(p), 2) if a else 0.0 for p, a in zip(opt_cand.params, opt_cand.active)),
                        )
                        if b2_sig in b2_seen_this_asset:
                            continue
                        b2_seen_this_asset.add(b2_sig)

                        dir_str = "LONG" if opt_cand.direction == 1 else "SHORT"
                        d_key = f"{spec.symbol}|{dir_str}"
                        with state_lock:
                            if d_key in known_keys:
                                continue
                            stats["loop2_hits"] += 1

                        _log_line(
                            log_path,
                            f"  [B2 OPT] {spec.symbol}: {opt_cand.describe()} | "
                            f"Plateau={opt_cand.plateau_ratio*100:.0f}% | WF={opt_cand.wf_folds_passed}/3 (PF={opt_cand.wf_pf:.2f})",
                            log_lock,
                        )

                        # Limpiar futuros L3 completados y limitar cola para no acumular memoria
                        done_l3 = {f for f in l3_futures if f.done()}
                        l3_futures.difference_update(done_l3)
                        if len(l3_futures) >= 16:
                            done_wait, _ = wait(l3_futures, return_when=FIRST_COMPLETED)
                            l3_futures.difference_update(done_wait)

                        l3_fut = l3_pool.submit(run_l3_task, spec, df_d1, bundle, opt_cand, splits, d_key)
                        l3_futures.add(l3_fut)

                if stats["assets_scanned"] % 10 == 0 or l1_cands:
                    with state_lock:
                        _write_telemetry(stats)

            # 1. Procesar los que ya estaban en caché RAM
            for a_idx, cached in ready_items:
                if STOP_FLAG_FILE.exists():
                    break
                process_prepared(a_idx, cached)

            # 2. Ir procesando en tiempo real conforme los 32 hilos preparan activos nuevos
            while pending_prep and not STOP_FLAG_FILE.exists():
                done, _ = wait(pending_prep.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    a_idx, spec = pending_prep.pop(fut)
                    try:
                        res = fut.result()
                    except Exception:
                        res = None
                    if res is None:
                        prepared_cache[spec.symbol] = None  # recordar que no cumple liquidez/longitud
                    else:
                        process_prepared(a_idx, res)

            if STOP_FLAG_FILE.exists():
                break
            time.sleep(cfg.sleep_between_cycles_sec)

        # Esperar verificaciones Bucle 3 pendientes al cerrar
        if l3_futures:
            wait(l3_futures)

    with state_lock:
        stats["stage"] = "DETENIDO"
        _write_telemetry(stats)
    _log_line(
        log_path,
        f"Motor finalizado. Activos={stats['assets_scanned']}, Hipótesis={stats['hypotheses_total']:,}, Descubrimientos={stats['loop3_discoveries']}",
        log_lock,
    )
