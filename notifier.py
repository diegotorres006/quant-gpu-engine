"""Sistema de notificaciones (Windows Toast + Sonido + Dossier HTML + Webhooks opcionales)."""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Dict
from urllib import request

from config import DISCOVERIES_DIR, EngineConfig


def _show_windows_toast(title: str, message: str) -> None:
    """Muestra notificación nativa de Windows 10/11 sin dependencias externas."""
    t_esc = title.replace("'", "''").replace('"', ' ')
    m_esc = message.replace("'", "''").replace('"', ' ')
    ps = f"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$template = @"
<toast>
  <visual>
    <binding template="ToastText02">
      <text id="1">{t_esc}</text>
      <text id="2">{m_esc}</text>
    </binding>
  </visual>
  <audio silent="true"/>
</toast>
"@
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($template)
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("Quant GPU Engine").Show($toast)
"""
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _send_webhooks(cfg: EngineConfig, summary_text: str) -> None:
    if cfg.discord_webhook_url:
        try:
            payload = json.dumps({"content": summary_text}).encode("utf-8")
            req = request.Request(
                cfg.discord_webhook_url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "QuantGPUEngine"},
            )
            request.urlopen(req, timeout=5)
        except Exception:
            pass

    if cfg.telegram_bot_token and cfg.telegram_chat_id:
        try:
            url = f"https://api.telegram.org/bot{cfg.telegram_bot_token}/sendMessage"
            payload = json.dumps({"chat_id": cfg.telegram_chat_id, "text": summary_text}).encode("utf-8")
            req = request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            request.urlopen(req, timeout=5)
        except Exception:
            pass


def _build_html_dossier(dossier: Dict) -> str:
    strat = dossier["strategy"]
    oos = dossier["oos_combined"]
    eq = dossier["oos_equity"]
    mc = dossier["oos_monte_carlo"]
    eq_vals = dossier.get("equity_curve_oos", [])
    eq_dates = dossier.get("equity_dates_oos", [])

    cond_rows = "".join(
        f"<tr><td>{c['feature']}</td><td><code>{c['op']}</code></td><td><b>{c['threshold']}</b></td></tr>"
        for c in strat["conditions"]
    )
    sub_rows = "".join(
        f"<tr><td>{s['period']}</td><td>{s['n']}</td><td>{s['win_rate']*100:.1f}%</td>"
        f"<td>{s['pf']:.2f}</td><td>{s['total_ret_pct']:.2f}%</td></tr>"
        for s in dossier["oos_subperiods"]
    )
    mtf_rows = ""
    for tf, info in dossier["multitf"].items():
        if info.get("available"):
            mtf_rows += (
                f"<tr><td><b>{tf}</b></td><td>{info.get('date_start','')} -> {info.get('date_end','')}</td>"
                f"<td>{info['n']}</td><td>{info['win_rate']*100:.1f}%</td>"
                f"<td>{info['pf']:.2f}</td><td>{info['total_ret_pct']:.2f}%</td></tr>"
            )
        else:
            mtf_rows += f"<tr><td><b>{tf}</b></td><td colspan='5'>No disponible / muestra insuficiente</td></tr>"

    reg_rows = "".join(
        f"<tr><td>{rname}</td><td>{rv['n']}</td><td>{rv['win_rate']*100:.1f}%</td>"
        f"<td>{rv['pf']:.2f}</td><td>{rv['mean_ret_pct']:.3f}%</td></tr>"
        for rname, rv in dossier["oos_regimes"].items()
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Dossier Estrategia OOS — {dossier['symbol']}</title>
<style>
  body {{ background:#0b0f17; color:#e2e8f0; font-family:'Segoe UI',system-ui,sans-serif; margin:0; padding:24px; }}
  .wrap {{ max-width:1180px; margin:auto; }}
  h1 {{ color:#00d4aa; margin-bottom:4px; }}
  .sub {{ color:#94a3b8; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px; }}
  .card {{ background:#131b2b; border:1px solid #22304a; border-radius:10px; padding:14px; }}
  .lbl {{ font-size:12px; color:#94a3b8; text-transform:uppercase; }}
  .val {{ font-size:22px; font-weight:700; color:#38bdf8; margin-top:4px; }}
  .ok {{ color:#10b981; }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:18px; background:#131b2b; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; font-size:14px; }}
  th {{ background:#182235; color:#94a3b8; font-weight:600; }}
  canvas {{ width:100%; height:280px; background:#0f1624; border:1px solid #22304a; border-radius:10px; margin-bottom:20px; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#fbbf24; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{dossier['symbol']} <span style="font-size:16px;color:#94a3b8;">({dossier['asset_class']})</span></h1>
  <div class="sub">Regla causal validada en Bucle 1 → Bucle 2 → Bucle 3 OOS & Multi-TF | Coste aplicado: {dossier['cost_bps']} bps/op | Rango completo: {dossier['date_range']}</div>
  <div class="card" style="margin-bottom:18px;">
    <div class="lbl">Definición Exacta (Ejecución Open[t+1])</div>
    <div style="font-size:16px;margin-top:6px;"><code>{strat['description']}</code></div>
  </div>
  <div class="grid">
    <div class="card"><div class="lbl">OOS Profit Factor</div><div class="val ok">{oos['pf']:.2f}</div></div>
    <div class="card"><div class="lbl">OOS Sharpe Diario</div><div class="val">{eq['daily_sharpe']:.2f} (B&amp;H: {eq['bh_sharpe']:.2f})</div></div>
    <div class="card"><div class="lbl">OOS Retorno / Max DD</div><div class="val">{eq['tot_ret_pct']:.1f}% / {eq['max_dd_pct']:.1f}%</div></div>
    <div class="card"><div class="lbl">Monte Carlo Prob &gt; 0</div><div class="val ok">{mc['mc_prob_profit']*100:.1f}% (p_perm={dossier['p_perm_oos']:.4f})</div></div>
    <div class="card"><div class="lbl">Trades OOS (OOS1 / OOS2)</div><div class="val">{oos['n']} ({dossier['oos1']['n']} / {dossier['oos2']['n']})</div></div>
    <div class="card"><div class="lbl">PF OOS1 / OOS2</div><div class="val">{dossier['oos1']['pf']:.2f} / {dossier['oos2']['pf']:.2f}</div></div>
    <div class="card"><div class="lbl">PF Stress Costes 2x</div><div class="val">{dossier['oos_2x_cost']['pf']:.2f}</div></div>
    <div class="card"><div class="lbl">Meseta Bucle 2 / WF</div><div class="val">{strat['plateau_ratio']*100:.0f}% / {strat['wf_folds_passed']}/3 folds</div></div>
  </div>
  <h3>Curva de Capital Out-of-Sample (OOS-1 + OOS-2)</h3>
  <canvas id="eqChart" width="1140" height="280"></canvas>
  <h3>Parámetros Causales ({strat['active_params_count']} / 5 máximo)</h3>
  <table><tr><th>Parámetro</th><th>Operador</th><th>Umbral</th></tr>{cond_rows}</table>
  <h3>Consistencia en Sub-Periodos Temporales OOS ({dossier['oos_subperiods_passed']}/4 positivos)</h3>
  <table><tr><th>Periodo</th><th>Trades</th><th>Win Rate</th><th>Profit Factor</th><th>Retorno Neto</th></tr>{sub_rows}</table>
  <h3>Verificación Multi-Temporalidad (Misma Regla)</h3>
  <table><tr><th>Temporalidad</th><th>Rango Evaluado</th><th>Trades</th><th>Win Rate</th><th>Profit Factor</th><th>Retorno Neto</th></tr>{mtf_rows}</table>
  <h3>Comportamiento por Régimen de Mercado (OOS)</h3>
  <table><tr><th>Régimen</th><th>Trades</th><th>Win Rate</th><th>Profit Factor</th><th>Expectativa / Trade</th></tr>{reg_rows}</table>
</div>
<script>
const vals = {json.dumps(eq_vals)};
const dates = {json.dumps(eq_dates)};
const c = document.getElementById('eqChart');
const ctx = c.getContext('2d');
if (vals.length > 1) {{
  const minV = Math.min(...vals, 1.0) * 0.98;
  const maxV = Math.max(...vals, 1.0) * 1.02;
  const pad = 34;
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i=0; i<=4; i++) {{
    const y = pad + (c.height - 2*pad) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(c.width - 15, y); ctx.stroke();
    const lbl = (maxV - (maxV - minV) * i / 4).toFixed(2) + 'x';
    ctx.fillStyle = '#94a3b8'; ctx.font = '12px Segoe UI'; ctx.fillText(lbl, 4, y + 4);
  }}
  ctx.strokeStyle = '#00d4aa'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i=0; i<vals.length; i++) {{
    const x = pad + (c.width - pad - 15) * i / (vals.length - 1);
    const y = c.height - pad - ((vals[i] - minV) / Math.max(maxV - minV, 1e-6)) * (c.height - 2*pad);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.fillText(dates[0] || '', pad, c.height - 10);
  ctx.fillText(dates[dates.length-1] || '', c.width - 95, c.height - 10);
}}
</script>
</body>
</html>"""


def emit_discovery_notification(dossier: Dict, cfg: EngineConfig) -> Dict[str, str]:
    """Guarda el dossier JSON/HTML y dispara la alerta de escritorio + sonido + webhook."""
    DISCOVERIES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_sym = dossier["symbol"].replace("=", "_").replace("^", "_").replace("/", "_")
    stem = f"{safe_sym}_{ts}"
    json_path = DISCOVERIES_DIR / f"{stem}.json"
    html_path = DISCOVERIES_DIR / f"{stem}.html"

    json_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(_build_html_dossier(dossier), encoding="utf-8")

    oos = dossier["oos_combined"]
    eq = dossier["oos_equity"]
    strat = dossier["strategy"]
    title = f"Estrategia OOS Validada: {dossier['symbol']} ({dossier['asset_class']})"
    msg = (
        f"PF OOS={oos['pf']:.2f} | Sharpe={eq['daily_sharpe']:.2f} | "
        f"Trades={oos['n']} | MC={dossier['oos_monte_carlo']['mc_prob_profit']*100:.0f}% | "
        f"{strat['description']}"
    )

    if cfg.enable_windows_toast:
        _show_windows_toast(title, msg[:220])
    _send_webhooks(cfg, f"**{title}**\n{msg}\nDossier: `{html_path}`")

    return {"json_path": str(json_path), "html_path": str(html_path), "filename": html_path.name}
