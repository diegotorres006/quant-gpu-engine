"""FASE 2: Simulador Unificado Macro/FX/Commodities/Crypto + Cartera Maestra Pepperstone (OOS 2017-2026)."""
from __future__ import annotations

import datetime
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from portfolio_sim import (
    BASE_DIR,
    PortfolioStrategy,
    compute_benchmark_and_regime_metrics,
    load_macro_series,
    load_pepperstone_strategies,
    load_strategy_market_data,
    simulate_portfolio_mode,
    strategy_to_dict,
)


def select_anti_snooping_core(macro_strats: List[PortfolioStrategy]) -> Tuple[List[PortfolioStrategy], List[str]]:
    """
    Filtra la cartera Macro contra dos sesgos clave:
      1) OOS Data Snooping tardío: descarta hallazgos con ciclo >= 205.
      2) Redundancia de subyacente: mantiene como máximo 1 estrategia por `proxy_group`
         (priorizando coherencia Multi-TF, muestra >= 40 y Quality Score).
    """
    early_mid = [s for s in macro_strats if s.cycle < 205]
    dropped_reasons: List[str] = [
        f"{s.symbol}->{s.mt5_symbol} ({s.exec_direction}) descartada por LATE ciclo {s.cycle}"
        for s in macro_strats if s.cycle >= 205
    ]

    grouped: Dict[str, List[PortfolioStrategy]] = defaultdict(list)
    for s in early_mid:
        grouped[s.proxy_group].append(s)

    core: List[PortfolioStrategy] = []
    for grp, candidates in grouped.items():
        candidates.sort(
            key=lambda s: (s.mtf_score, 1 if s.cycle <= 60 else 0, min(s.n_oos, 80), s.quality_score),
            reverse=True,
        )
        winner = candidates[0]
        core.append(winner)
        for loser in candidates[1:]:
            dropped_reasons.append(
                f"{loser.symbol}->{loser.mt5_symbol} redundante en grupo {grp} (elegida {winner.symbol}->{winner.mt5_symbol})"
            )

    core.sort(key=lambda s: s.quality_score, reverse=True)
    return core, dropped_reasons


def summarize_by_asset_class(trades: List[Dict]) -> Dict[str, Dict]:
    """Desglosa PnL, trades, WR y PF por clase de activo."""
    buckets: Dict[str, List[float]] = defaultdict(list)
    for t in trades:
        buckets[t["asset_class"]].append(float(t["pnl_usd"]))
    out: Dict[str, Dict] = {}
    for aclass, pnls in sorted(buckets.items()):
        arr = np.array(pnls, dtype=np.float64)
        gw = float(arr[arr > 0].sum())
        gl = float(-arr[arr < 0].sum())
        out[aclass] = {
            "trades": int(len(arr)),
            "win_rate_pct": round(float((arr > 0).mean() * 100.0), 1),
            "pf": round(gw / gl if gl > 1e-9 else 9.99, 2),
            "pnl_usd": round(float(arr.sum()), 2),
        }
    return out


def main() -> None:
    macro_strats, unmapped = load_pepperstone_strategies(exclude_classes=("EQUITY_US",))
    eq_strats, _ = load_pepperstone_strategies(include_classes=("EQUITY_US",))
    core_macro, dropped_core = select_anti_snooping_core(macro_strats)
    core_uids = {s.uid for s in core_macro}

    diversifiers = [
        s for s in core_macro
        if s.asset_class in ("COMMODITY", "FOREX_CROSS", "FOREX_FUTURES", "CRYPTO")
        or s.mt5_symbol in ("XAUUSD", "XAGUSD", "IEF.US")
    ]
    master_core = eq_strats + core_macro

    print("=" * 98)
    print(f"FASE 2 MACRO/FX/COMMOD/CRYPTO: {len(macro_strats)} en Pepperstone | {len(unmapped)} sin CFD 1:1 -> {unmapped}")
    print(f"Core Anti-Snooping (ciclo < 205, sin duplicados de índice): {len(core_macro)} | Solo Diversificadores (sin Equities): {len(diversifiers)}")
    print(f"Cartera Maestra Combinada (Equities F1={len(eq_strats)} + Macro Core={len(core_macro)}): {len(master_core)}")
    print("=" * 98)

    all_needed = {s.uid: s for s in (macro_strats + eq_strats)}.values()
    asset_data = load_strategy_market_data(list(all_needed))

    df_spy, df_vix, df_qqq = load_macro_series()
    df_spy = df_spy.copy()
    df_spy["sma200"] = df_spy["close"].rolling(200).mean()
    df_spy["above200"] = (df_spy["close"] > df_spy["sma200"]).fillna(True)
    df_spy["ret20"] = df_spy["close"].pct_change(20).fillna(0.0)

    vix_map = dict(zip(df_vix["date"], df_vix["close"]))
    vix_aligned = np.array([vix_map.get(d, 20.0) for d in df_spy["date"]], dtype=np.float64)
    macro_dates = df_spy["date"].values
    spy_above = df_spy["above200"].values
    spy_ret20 = df_spy["ret20"].values

    # Benchmark QQQ 2017-2026
    q_oos = df_qqq[df_qqq["date"] >= pd.Timestamp("2017-01-03")].reset_index(drop=True)
    q_rets = q_oos["close"].pct_change().dropna().values
    q_years = max((q_oos["date"].iloc[-1] - q_oos["date"].iloc[0]).days / 365.25, 0.5)
    q_sh = float((q_rets.mean() / q_rets.std(ddof=1)) * np.sqrt(len(q_rets) / q_years))
    q_peak = np.maximum.accumulate(q_oos["close"].values)
    q_dd = float(((q_peak - q_oos["close"].values) / q_peak).max() * 100.0)
    q_cagr = float(((q_oos["close"].iloc[-1] / q_oos["close"].iloc[0]) ** (1.0 / q_years) - 1.0) * 100.0)
    b22 = (q_oos["date"] >= pd.Timestamp("2022-01-03")) & (q_oos["date"] <= pd.Timestamp("2022-12-30"))
    c20 = (q_oos["date"] >= pd.Timestamp("2020-02-19")) & (q_oos["date"] <= pd.Timestamp("2020-03-23"))
    q_22 = float((q_oos.loc[b22, "close"].iloc[-1] / q_oos.loc[b22, "close"].iloc[0] - 1.0) * 100.0)
    q_20 = float((q_oos.loc[c20, "close"].iloc[-1] / q_oos.loc[c20, "close"].iloc[0] - 1.0) * 100.0)

    experiments = [
        ("MACRO_ALL_A_ORIG", macro_strats, "A_ORIG", 1.8, True, 1.0),
        ("MACRO_ALL_B_HYB_V4", macro_strats, "B_HYBRID_V4", 1.8, True, 1.0),
        ("MACRO_ALL_D_MACROFILT", macro_strats, "D_ORIG_MACRO", 1.8, True, 1.0),
        ("MACRO_CORE_A_ORIG", core_macro, "A_ORIG", 1.8, True, 1.0),
        ("MACRO_CORE_1X_CASH", core_macro, "A_ORIG", 1.0, True, 1.0),
        ("MACRO_CORE_2X_COST", core_macro, "A_ORIG", 1.8, True, 2.0),
        ("MACRO_CORE_D_MACROFILT", core_macro, "D_ORIG_MACRO", 1.8, True, 1.0),
        ("PURE_DIVERSIFIERS", diversifiers, "A_ORIG", 1.8, True, 1.0),
        ("FASE1_EQUITIES_22", eq_strats, "A_ORIG", 1.8, False, 1.0),
        ("MASTER_GLOBAL_A_ORIG", master_core, "A_ORIG", 1.8, True, 1.0),
        ("MASTER_GLOBAL_1X_CASH", master_core, "A_ORIG", 1.0, True, 1.0),
        ("MASTER_GLOBAL_2X_COST", master_core, "A_ORIG", 1.8, True, 2.0),
        ("MASTER_GLOBAL_D_FILT", master_core, "D_ORIG_MACRO", 1.8, True, 1.0),
    ]

    results: Dict[str, Dict] = {}
    print("\n--- RESULTADOS OOS UNIFICADOS (Cuenta inicial $10,000 | 2017-01 -> 2026-11) ---")
    for label, s_list, mode, max_lev, union_cal, cost_m in experiments:
        res = simulate_portfolio_mode(
            s_list, asset_data, macro_dates, spy_above, spy_ret20, vix_aligned,
            mode=mode, max_leverage=max_lev, use_union_calendar=union_cal, cost_multiplier=cost_m,
            max_open_positions=14 if len(s_list) > 35 else 12,
        )
        reg = compute_benchmark_and_regime_metrics(res, df_qqq)
        res.update(reg)
        res["by_class"] = summarize_by_asset_class(res["closed_trades"])
        res["n_strats"] = len(s_list)
        results[label] = res
        print(
            f"[{label:22s}] ({len(s_list):2d}) Eq=${res['final_equity']:>9,.0f} | "
            f"CAGR={res['cagr_pct']:5.2f}% | MaxDD={res['max_dd_pct']:5.2f}% | "
            f"Sh={res['sharpe']:.3f} | Calmar={res['calmar']:5.2f} | "
            f"Tr={res['n_trades']:4d} WR={res['win_rate_pct']:4.1f}% PF={res['pf']:.2f} | "
            f"CorrQQQ={res['corr_qqq']:+.3f} | 2022={res['ret_2022_bear_pct']:+5.1f}% | Covid={res['ret_2020_covid_pct']:+5.1f}%"
        )

    print(
        f"[{'BENCHMARK QQQ B&H':22s}] ( -)              - | CAGR={q_cagr:5.2f}% | MaxDD={q_dd:5.2f}% | "
        f"Sh={q_sh:.3f} |             |                               | "
        f"CorrQQQ=+1.000 | 2022={q_22:+5.1f}% | Covid={q_20:+5.1f}%"
    )

    print("\n--- DESGLOSE POR CLASE (MACRO_CORE_A_ORIG) ---")
    for k, v in results["MACRO_CORE_A_ORIG"]["by_class"].items():
        print(f"  {k:15s}: Trades={v['trades']:3d} | WR={v['win_rate_pct']:4.1f}% | PF={v['pf']:.2f} | PnL=${v['pnl_usd']:+,.2f}")

    print("\n--- DESGLOSE POR CLASE (MASTER_GLOBAL_A_ORIG) ---")
    for k, v in results["MASTER_GLOBAL_A_ORIG"]["by_class"].items():
        print(f"  {k:15s}: Trades={v['trades']:3d} | WR={v['win_rate_pct']:4.1f}% | PF={v['pf']:.2f} | PnL=${v['pnl_usd']:+,.2f}")

    # Guardar JSON de Fase 2 Macro + Master para scanner y auditoría
    out_json = BASE_DIR / "portfolio_macro_pepperstone.json"
    summary = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "macro_pepperstone_count": len(macro_strats),
        "macro_core_count": len(core_macro),
        "master_global_count": len(master_core),
        "unmapped_non_pepperstone": unmapped,
        "dropped_core_reasons": dropped_core,
        "benchmark_qqq": {
            "cagr_pct": round(q_cagr, 2),
            "max_dd_pct": round(q_dd, 2),
            "sharpe": round(q_sh, 3),
            "ret_2022_bear_pct": round(q_22, 2),
            "ret_2020_covid_pct": round(q_20, 2),
        },
        "experiments": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("daily_rets", "closed_trades", "equity_curve", "dates")}
            for k, v in results.items()
        },
        "strategies": [strategy_to_dict(s, core_selected=(s.uid in core_uids)) for s in macro_strats],
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generar HTML comparativo
    chart_keys = {
        "MASTER_GLOBAL_A_ORIG": "#00d4aa",
        "MACRO_CORE_A_ORIG": "#38bdf8",
        "MACRO_ALL_A_ORIG": "#a855f7",
        "FASE1_EQUITIES_22": "#f59e0b",
        "PURE_DIVERSIFIERS": "#f43f5e",
    }
    rows_html = ""
    for label, r in results.items():
        rows_html += (
            f"<tr><td><b>{label}</b></td><td>{r['n_strats']}</td><td>${r['final_equity']:,.0f}</td>"
            f"<td><b>{r['cagr_pct']:.2f}%</b></td><td>{r['max_dd_pct']:.2f}%</td>"
            f"<td><b>{r['sharpe']:.3f}</b></td><td>{r['calmar']:.2f}</td>"
            f"<td>{r['n_trades']} ({r['win_rate_pct']:.1f}%)</td><td>{r['pf']:.2f}</td>"
            f"<td>{r['corr_qqq']:+.3f}</td><td>{r['ret_2022_bear_pct']:+.1f}%</td><td>{r['ret_2020_covid_pct']:+.1f}%</td></tr>"
        )
    rows_html += (
        f"<tr style='background:#1a2234'><td><b>QQQ Buy & Hold</b></td><td>-</td><td>-</td>"
        f"<td>{q_cagr:.2f}%</td><td>{q_dd:.2f}%</td><td>{q_sh:.3f}</td><td>-</td>"
        f"<td>-</td><td>-</td><td>+1.000</td><td>{q_22:+.1f}%</td><td>{q_20:+.1f}%</td></tr>"
    )

    strat_rows = ""
    for s in macro_strats:
        badge = "<span style='color:#00d4aa;font-weight:700'>CORE</span>" if s.uid in core_uids else "<span style='color:#64748b'>EXTRA</span>"
        inv_tag = " <span style='color:#fb7185'>[INVERSA 6S=F]</span>" if s.inverse_mt5 else ""
        strat_rows += (
            f"<tr><td>{badge}</td><td><b>{s.mt5_symbol}</b>{inv_tag}</td><td>{s.symbol}</td>"
            f"<td>{s.asset_class}</td><td>{s.snooping_tier} (C{s.cycle})</td>"
            f"<td><b>{s.exec_direction}</b></td><td>{s.quality_score:.1f}</td>"
            f"<td>{s.pf_oos:.2f} (N={s.n_oos})</td><td>{s.mtf_score}/3</td>"
            f"<td><code>{s.rule_desc}</code></td></tr>"
        )

    series_js = json.dumps({k: results[k]["equity_curve"] for k in chart_keys})
    dates_js = json.dumps(results["MASTER_GLOBAL_A_ORIG"]["dates"])

    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Fase 2 Macro/FX + Master Portfolio Pepperstone (OOS 2017-2026)</title>
<style>
body{{background:#090d14;color:#e2e8f0;font-family:'Segoe UI',sans-serif;padding:24px;margin:0}}
.wrap{{max-width:1420px;margin:auto}} h1{{color:#00d4aa;margin-bottom:4px}}
table{{width:100%;border-collapse:collapse;background:#111827;margin:16px 0;border-radius:8px;overflow:hidden}}
th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left;font-size:12.5px}}
th{{background:#172133;color:#94a3b8}} canvas{{width:100%;height:360px;background:#0e1523;border:1px solid #22304a;border-radius:10px}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;color:#fbbf24}}
</style></head><body><div class="wrap">
<h1>Fase 2: Portafolio Macro/FX/Commodities/Crypto + Cartera Maestra Pepperstone (OOS 2017–2026)</h1>
<p style="color:#94a3b8">Estrategias Macro operables en Pepperstone: <b>{len(macro_strats)}/42</b> | Core Anti-Snooping (sin ciclos &gt;=205 ni duplicados de índice): <b>{len(core_macro)}</b> | Maestra Global (Equities F1 + Macro Core): <b>{len(master_core)}</b> | Excluidas sin CFD 1:1: {', '.join(unmapped)}</p>
<table><thead><tr><th>Experimento</th><th>#Est</th><th>Capital Final</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Calmar</th><th>Trades (WR)</th><th>PF</th><th>Corr QQQ</th><th>Bear 2022</th><th>Covid 2020</th></tr></thead><tbody>{rows_html}</tbody></table>
<canvas id="c" width="1360" height="360"></canvas>
<h3>Mapa Pepperstone MT5 de las {len(macro_strats)} Estrategias Macro/FX/Commodities/Crypto</h3>
<table><thead><tr><th>Tier</th><th>MT5 Ejecución</th><th>Señal</th><th>Clase</th><th>Ciclo</th><th>Acción MT5</th><th>Score</th><th>OOS</th><th>MTF</th><th>Regla Causal</th></tr></thead><tbody>{strat_rows}</tbody></table>
</div>
<script>
const S={series_js}, D={dates_js}, COL={json.dumps(chart_keys)};
const cv=document.getElementById('c'), ctx=cv.getContext('2d');
const all=Object.values(S).flat(); const mn=Math.min(...all)*0.97, mx=Math.max(...all)*1.03, pad=60;
ctx.strokeStyle='#1e293b'; for(let i=0;i<=4;i++){{const y=pad+(cv.height-2*pad)*i/4;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(cv.width-20,y);ctx.stroke();ctx.fillStyle='#94a3b8';ctx.fillText('$'+Math.round(mx-(mx-mn)*i/4).toLocaleString(),6,y+4);}}
for(const [k,arr] of Object.entries(S)){{ctx.strokeStyle=COL[k];ctx.lineWidth=2.2;ctx.beginPath();arr.forEach((v,i)=>{{const x=pad+(cv.width-pad-20)*i/(arr.length-1);const y=cv.height-pad-((v-mn)/(mx-mn))*(cv.height-2*pad);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}});ctx.stroke();}}
let lx=pad; for(const [k,col] of Object.entries(COL)){{ctx.fillStyle=col;ctx.fillRect(lx,12,14,10);ctx.fillStyle='#e2e8f0';ctx.fillText(k,lx+18,21);lx+=240;}}
ctx.fillStyle='#94a3b8'; ctx.fillText(D[0],pad,cv.height-10); ctx.fillText(D[D.length-1],cv.width-95,cv.height-10);
</script></body></html>"""
    out_html = BASE_DIR / "portfolio_macro_report.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"\nReporte HTML guardado en: {out_html}")
    print(f"Cartera Macro JSON guardada en: {out_json}")


if __name__ == "__main__":
    main()
