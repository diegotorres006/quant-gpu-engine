"""FASE 1: Simulador Unificado de Cartera Pepperstone (OOS) con Gestión Híbrida V4 y Escudo Macro VIX/SPY."""
from __future__ import annotations

import datetime
import json
from typing import Dict

import numpy as np
import pandas as pd

from portfolio_sim import (
    BASE_DIR,
    compute_benchmark_and_regime_metrics,
    load_macro_series,
    load_pepperstone_strategies,
    load_strategy_market_data,
    simulate_portfolio_mode,
    strategy_to_dict,
)


def main() -> None:
    all_strats, _ = load_pepperstone_strategies()
    # Fase 1 conserva las 24 estrategias originales previas al barrido Fase 2 Macro (cycle == 0)
    strats = [s for s in all_strats if s.cycle == 0]
    print(f"Estrategias OOS operables en Pepperstone (Fase 1): {len(strats)}")

    asset_data = load_strategy_market_data(strats)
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

    oos_mask = pd.to_datetime(macro_dates) >= pd.Timestamp("2017-01-03")
    q_oos = df_qqq[df_qqq["date"] >= pd.Timestamp("2017-01-03")].reset_index(drop=True)
    q_close = q_oos["close"].values
    q_ret = np.diff(q_close) / np.maximum(q_close[:-1], 1e-9)
    qqq_sh = float((q_ret.mean() / q_ret.std(ddof=1)) * np.sqrt(252.0))
    qqq_peak = np.maximum.accumulate(q_close)
    qqq_dd = float(((qqq_peak - q_close) / qqq_peak).max() * 100.0)
    qqq_cagr = float(((q_close[-1] / q_close[0]) ** (252.0 / len(q_close)) - 1.0) * 100.0)
    b22 = (q_oos["date"] >= pd.Timestamp("2022-01-03")) & (q_oos["date"] <= pd.Timestamp("2022-12-30"))
    c20 = (q_oos["date"] >= pd.Timestamp("2020-02-19")) & (q_oos["date"] <= pd.Timestamp("2020-03-23"))
    qqq_22 = float((q_oos.loc[b22, "close"].iloc[-1] / q_oos.loc[b22, "close"].iloc[0] - 1.0) * 100.0)
    qqq_20 = float((q_oos.loc[c20, "close"].iloc[-1] / q_oos.loc[c20, "close"].iloc[0] - 1.0) * 100.0)

    results: Dict[str, Dict] = {}
    for mode in ("A_ORIG", "B_HYBRID_V4", "C_HYBRID_MACRO", "D_ORIG_MACRO"):
        res = simulate_portfolio_mode(
            strats, asset_data, macro_dates, spy_above, spy_ret20, vix_aligned, mode=mode
        )
        res.update(compute_benchmark_and_regime_metrics(res, df_qqq))
        results[mode] = res
        print(
            f"[{mode:14s}] Eq=${res['final_equity']:,.0f} | CAGR={res['cagr_pct']:.2f}% | MaxDD={res['max_dd_pct']:.2f}% | "
            f"Sharpe={res['sharpe']:.3f} | Calmar={res['calmar']:.2f} | Trades={res['n_trades']} WR={res['win_rate_pct']:.1f}% PF={res['pf']:.2f} | "
            f"Corr_QQQ={res['corr_qqq']:.3f} | 2022_Bear={res['ret_2022_bear_pct']:+.1f}% | 2020_Covid={res['ret_2020_covid_pct']:+.1f}%"
        )

    print(f"[BENCHMARK QQQ ] CAGR={qqq_cagr:.2f}% | MaxDD={qqq_dd:.2f}% | Sharpe={qqq_sh:.3f} | 2022_Bear={qqq_22:+.1f}% | 2020_Covid={qqq_20:+.1f}%")

    summary_json = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "pepperstone_strategies_count": len(strats),
        "benchmark_qqq": {"cagr_pct": round(qqq_cagr, 2), "max_dd_pct": round(qqq_dd, 2), "sharpe": round(qqq_sh, 3), "ret_2022_bear_pct": round(qqq_22, 2), "ret_2020_covid_pct": round(qqq_20, 2)},
        "modes": {k: {mk: mv for mk, mv in v.items() if mk not in ("daily_rets", "closed_trades", "equity_curve", "dates")} for k, v in results.items()},
        "strategies": [strategy_to_dict(s, core_selected=True) for s in strats],
    }
    out_json = BASE_DIR / "portfolio_elite_pepperstone.json"
    out_json.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    rows_html = "".join(
        f"<tr><td><b>{m_name}</b></td><td>${r['final_equity']:,.0f}</td>"
        f"<td><b>{r['cagr_pct']:.2f}%</b></td><td>{r['max_dd_pct']:.2f}%</td>"
        f"<td><b>{r['sharpe']:.3f}</b></td><td>{r['calmar']:.2f}</td>"
        f"<td>{r['n_trades']} ({r['win_rate_pct']:.1f}%)</td><td>{r['pf']:.2f}</td>"
        f"<td>{r['corr_qqq']:.3f}</td><td>{r['ret_2022_bear_pct']:+.1f}%</td><td>{r['ret_2020_covid_pct']:+.1f}%</td></tr>"
        for m_name, r in results.items()
    ) + (
        f"<tr style='background:#1a2234'><td><b>QQQ Buy&Hold</b></td><td>-</td>"
        f"<td>{qqq_cagr:.2f}%</td><td>{qqq_dd:.2f}%</td><td>{qqq_sh:.3f}</td><td>-</td>"
        f"<td>-</td><td>-</td><td>1.000</td><td>{qqq_22:+.1f}%</td><td>{qqq_20:+.1f}%</td></tr>"
    )
    strat_rows = "".join(
        f"<tr><td><b>{s.mt5_symbol}</b></td><td>{s.symbol}</td><td>{s.asset_class}</td><td>{s.quality_score:.1f}</td><td>{'LONG' if s.direction==1 else 'SHORT'}</td><td><code>{s.rule_desc}</code></td></tr>"
        for s in strats
    )
    colors = {"A_ORIG": "#38bdf8", "B_HYBRID_V4": "#f59e0b", "C_HYBRID_MACRO": "#10b981", "D_ORIG_MACRO": "#a855f7"}
    series_js = json.dumps({k: results[k]["equity_curve"] for k in colors})
    dates_js = json.dumps(results["A_ORIG"]["dates"])

    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Portafolio Unificado Pepperstone OOS (2017-2026)</title>
<style>
body{{background:#090d14;color:#e2e8f0;font-family:'Segoe UI',sans-serif;padding:24px;margin:0}}
.wrap{{max-width:1300px;margin:auto}} h1{{color:#00d4aa;margin-bottom:4px}}
table{{width:100%;border-collapse:collapse;background:#111827;margin:16px 0;border-radius:8px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:13px}}
th{{background:#172133;color:#94a3b8}} canvas{{width:100%;height:340px;background:#0e1523;border:1px solid #22304a;border-radius:10px}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;color:#fbbf24}}
</style></head><body><div class="wrap">
<h1>Simulador de Cartera Unificada Pepperstone (OOS 2017–2026 | Cuenta $10,000)</h1>
<p style="color:#94a3b8">Comparativa de las {len(strats)} estrategias operables en Pepperstone bajo: Salida Original vs Gestión Híbrida V4 vs Escudo Macro (SPY SMA200 + RS + VIX).</p>
<table><thead><tr><th>Modo</th><th>Capital Final</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Calmar</th><th>Trades (WR)</th><th>PF</th><th>Corr QQQ</th><th>Bear 2022</th><th>Covid 2020</th></tr></thead><tbody>{rows_html}</tbody></table>
<canvas id="c" width="1260" height="340"></canvas>
<h3>Estrategias Pepperstone Activas en Cartera ({len(strats)})</h3>
<table><thead><tr><th>Símbolo MT5</th><th>Ticker</th><th>Clase</th><th>Score</th><th>Dir</th><th>Regla</th></tr></thead><tbody>{strat_rows}</tbody></table>
</div>
<script>
const S={series_js}, D={dates_js}, COL={json.dumps(colors)};
const cv=document.getElementById('c'), ctx=cv.getContext('2d');
const all=Object.values(S).flat(); const mn=Math.min(...all)*0.97, mx=Math.max(...all)*1.03, pad=55;
ctx.strokeStyle='#1e293b'; for(let i=0;i<=4;i++){{const y=pad+(cv.height-2*pad)*i/4;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(cv.width-20,y);ctx.stroke();ctx.fillStyle='#94a3b8';ctx.fillText('$'+Math.round(mx-(mx-mn)*i/4).toLocaleString(),6,y+4);}}
for(const [k,arr] of Object.entries(S)){{ctx.strokeStyle=COL[k];ctx.lineWidth=2.2;ctx.beginPath();arr.forEach((v,i)=>{{const x=pad+(cv.width-pad-20)*i/(arr.length-1);const y=cv.height-pad-((v-mn)/(mx-mn))*(cv.height-2*pad);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}});ctx.stroke();}}
let lx=pad; for(const [k,col] of Object.entries(COL)){{ctx.fillStyle=col;ctx.fillRect(lx,12,14,10);ctx.fillStyle='#e2e8f0';ctx.fillText(k,lx+18,21);lx+=160;}}
ctx.fillStyle='#94a3b8'; ctx.fillText(D[0],pad,cv.height-10); ctx.fillText(D[D.length-1],cv.width-95,cv.height-10);
</script></body></html>"""
    out_html = BASE_DIR / "portfolio_report.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Reporte guardado en: {out_html}")
    print(f"Cartera JSON guardada en: {out_json}")


if __name__ == "__main__":
    main()
