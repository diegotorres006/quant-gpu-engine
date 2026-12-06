"""Servidor Web FastAPI en vivo para monitorear CPU (32 hilos), GPU RTX 5060 y descubrimientos OOS."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Dict

import psutil
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from config import DISCOVERIES_DIR, PAUSE_FLAG_FILE, STOP_FLAG_FILE, TELEMETRY_FILE

_HW_CACHE: Dict = {
    "cpu_total_pct": 0.0,
    "cpu_cores_pct": [0.0] * (psutil.cpu_count() or 32),
    "cpu_threads": psutil.cpu_count() or 32,
    "ram_used_gb": 0.0,
    "ram_total_gb": 0.0,
    "ram_pct": 0.0,
    "gpu": {"available": False, "name": "N/A", "gpu_util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 0, "temp_c": 0, "power_w": 0},
}


def _hw_sampler_loop() -> None:
    while True:
        try:
            per_core = psutil.cpu_percent(interval=0.8, percpu=True)
            vm = psutil.virtual_memory()
            gpu = get_gpu_stats()
            _HW_CACHE.update({
                "cpu_total_pct": round(sum(per_core) / max(len(per_core), 1), 1),
                "cpu_cores_pct": per_core,
                "cpu_threads": len(per_core),
                "ram_used_gb": round(vm.used / (1024 ** 3), 2),
                "ram_total_gb": round(vm.total / (1024 ** 3), 2),
                "ram_pct": vm.percent,
                "gpu": gpu,
            })
        except Exception:
            time.sleep(0.8)


def get_gpu_stats() -> Dict:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        temp = pynvml.nvmlDeviceGetTemperature(h, 0)
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(h)
            power_w = round(power_mw / 1000.0, 1)
        except Exception:
            power_w = 0.0
        return {
            "available": True,
            "name": name,
            "gpu_util_pct": int(util.gpu),
            "mem_util_pct": int(util.memory),
            "vram_used_mb": round(mem.used / (1024 * 1024), 1),
            "vram_total_mb": round(mem.total / (1024 * 1024), 1),
            "temp_c": int(temp),
            "power_w": power_w,
        }
    except Exception:
        return {"available": False, "name": "N/A", "gpu_util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 0, "temp_c": 0, "power_w": 0}


def create_app() -> FastAPI:
    app = FastAPI(title="Quant GPU Engine Telemetry")

    @app.get("/api/status")
    def api_status():
        telem = {}
        if TELEMETRY_FILE.exists():
            try:
                telem = json.loads(TELEMETRY_FILE.read_text(encoding="utf-8"))
            except Exception:
                telem = {}

        discoveries = []
        if DISCOVERIES_DIR.exists():
            for p in sorted(DISCOVERIES_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:50]:
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    discoveries.append({
                        "symbol": d["symbol"],
                        "asset_class": d["asset_class"],
                        "quality_score": d.get("quality_score", 0.0),
                        "pf_oos": d["oos_combined"]["pf"],
                        "sharpe_oos": d["oos_equity"]["daily_sharpe"],
                        "bh_sharpe": d["oos_equity"]["bh_sharpe"],
                        "ret_oos": d["oos_equity"]["tot_ret_pct"],
                        "dd_oos": d["oos_equity"]["max_dd_pct"],
                        "n_oos": d["oos_combined"]["n"],
                        "mc_prob": d["oos_monte_carlo"]["mc_prob_profit"],
                        "rule": d["strategy"]["description"],
                        "html_file": p.with_suffix(".html").name,
                    })
                except Exception:
                    pass
            discoveries.sort(key=lambda x: x["quality_score"], reverse=True)

        return JSONResponse({
            "telemetry": telem,
            "hardware": dict(_HW_CACHE),
            "flags": {
                "paused": PAUSE_FLAG_FILE.exists(),
                "stopping": STOP_FLAG_FILE.exists(),
            },
            "discoveries": discoveries,
        })

    @app.post("/api/control/{action}")
    def api_control(action: str):
        if action == "pause":
            PAUSE_FLAG_FILE.write_text("paused", encoding="utf-8")
        elif action == "resume":
            PAUSE_FLAG_FILE.unlink(missing_ok=True)
        elif action == "stop":
            STOP_FLAG_FILE.write_text("stop", encoding="utf-8")
        return {"ok": True, "action": action}

    @app.get("/discoveries/{filename}", response_class=HTMLResponse)
    def view_dossier(filename: str):
        target = (DISCOVERIES_DIR / filename).resolve()
        if target.parent != DISCOVERIES_DIR.resolve() or not target.exists():
            return HTMLResponse("<h3>Archivo no encontrado</h3>", status_code=404)
        return HTMLResponse(target.read_text(encoding="utf-8"))

    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse("""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Motor Cuantitativo GPU + 32 Hilos</title>
<style>
  body { background:#090d14; color:#e2e8f0; font-family:'Segoe UI',system-ui,sans-serif; margin:0; padding:20px; }
  .wrap { max-width:1360px; margin:auto; }
  .top { display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; }
  h1 { margin:0; font-size:22px; color:#00d4aa; }
  .btns button { background:#1e293b; color:#e2e8f0; border:1px solid #334155; padding:8px 14px; border-radius:8px; cursor:pointer; margin-left:8px; font-weight:600; }
  .btns button:hover { background:#334155; }
  .btns .danger { border-color:#ef4444; color:#fca5a5; }
  .grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:16px; }
  .card { background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }
  .lbl { font-size:11px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.6px; }
  .val { font-size:22px; font-weight:700; color:#38bdf8; margin-top:4px; }
  .sub { font-size:12px; color:#94a3b8; margin-top:4px; }
  .cores { display:grid; grid-template-columns:repeat(16,1fr); gap:4px; margin-top:8px; }
  .core { background:#1e293b; height:26px; border-radius:4px; position:relative; overflow:hidden; font-size:9px; display:flex; align-items:center; justify-content:center; }
  .core-fill { position:absolute; bottom:0; left:0; right:0; background:linear-gradient(180deg,#00d4aa,#0284c7); opacity:0.65; }
  .core span { position:relative; z-index:2; color:#f8fafc; }
  table { width:100%; border-collapse:collapse; background:#111827; border-radius:10px; overflow:hidden; margin-top:12px; }
  th, td { padding:10px 12px; border-bottom:1px solid #1f2937; text-align:left; font-size:13px; }
  th { background:#162032; color:#94a3b8; }
  a { color:#00d4aa; text-decoration:none; font-weight:600; }
  .pill { display:inline-block; padding:2px 8px; border-radius:99px; font-size:11px; background:#065f46; color:#6ee7b7; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1>MOTOR CUANTITATIVO INFINITO (3 BUCLES) — RYZEN 9 + RTX 5060 CUDA</h1>
      <div class="sub" id="statusLine">Conectando...</div>
    </div>
    <div class="btns">
      <button onclick="ctrl('pause')">Pausar</button>
      <button onclick="ctrl('resume')">Reanudar</button>
      <button class="danger" onclick="ctrl('stop')">Detener Motor</button>
    </div>
  </div>
  <div class="grid">
    <div class="card"><div class="lbl">CPU Ryzen 9 8940HX (32 Hilos)</div><div class="val" id="cpuVal">--%</div><div class="sub" id="ramVal">RAM: --</div></div>
    <div class="card"><div class="lbl">GPU RTX 5060 CUDA</div><div class="val" id="gpuVal">--%</div><div class="sub" id="gpuSub">VRAM: -- | Temp: --</div></div>
    <div class="card"><div class="lbl">Embudo (B1 → B2 → B3 OOS)</div><div class="val" id="funnelVal">0 → 0 → 0</div><div class="sub" id="assetVal">Activos: 0 | Ciclo: 0</div></div>
    <div class="card"><div class="lbl">Hipótesis Evaluadas</div><div class="val" id="hypVal">0</div><div class="sub" id="rateVal">Velocidad: --</div></div>
  </div>
  <div class="card" style="margin-bottom:16px;">
    <div class="lbl">Carga en Tiempo Real por Núcleo Lógico (0..31)</div>
    <div class="cores" id="coresGrid"></div>
  </div>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <div class="lbl">Estrategias Élite Validadas en Bucle 3 (Ordenadas por Quality Score)</div>
      <select id="clsFilter" onchange="refresh()" style="background:#1e293b;color:#e2e8f0;border:1px solid #334155;padding:4px 10px;border-radius:6px;">
        <option value="ALL">Todas las Clases</option>
        <option value="MT5_FOREX">MT5_FOREX</option>
        <option value="MT5_METAL">MT5_METAL</option>
        <option value="MT5_COMMODITY">MT5_COMMODITY</option>
        <option value="MT5_INDEX">MT5_INDEX</option>
        <option value="MT5_CRYPTO">MT5_CRYPTO</option>
        <option value="FOREX_FUTURES">FOREX_FUTURES</option>
        <option value="FOREX_MAJOR">FOREX_MAJOR</option>
        <option value="FOREX_CROSS">FOREX_CROSS</option>
        <option value="CRYPTO">CRYPTO</option>
        <option value="COMMODITY">COMMODITY</option>
        <option value="INDEX_FUTURES">INDEX_FUTURES</option>
        <option value="INDEX_ETF">INDEX_ETF</option>
        <option value="INDEX">INDEX</option>
        <option value="EQUITY_US">EQUITY_US</option>
      </select>
    </div>
    <table>
      <thead><tr><th>Score</th><th>Activo</th><th>Clase</th><th>PF OOS</th><th>Sharpe (vs B&amp;H)</th><th>Ret / DD</th><th>Trades</th><th>MC Prob</th><th>Regla (&lt;=5 Params)</th><th>Dossier</th></tr></thead>
      <tbody id="discBody"></tbody>
    </table>
  </div>
</div>
<script>
async function ctrl(a) { await fetch('/api/control/' + a, {method:'POST'}); }
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const hw = d.hardware, t = d.telemetry || {};
    document.getElementById('cpuVal').textContent = hw.cpu_total_pct + '%';
    document.getElementById('ramVal').textContent = `RAM: ${hw.ram_used_gb} / ${hw.ram_total_gb} GB (${hw.ram_pct}%)`;
    const g = hw.gpu;
    document.getElementById('gpuVal').textContent = g.available ? (g.gpu_util_pct + '%') : 'CPU';
    document.getElementById('gpuSub').textContent = `VRAM: ${g.vram_used_mb}/${g.vram_total_mb} MB | ${g.temp_c}°C | ${g.power_w}W`;
    document.getElementById('funnelVal').textContent = `${t.loop1_hits||0} → ${t.loop2_hits||0} → ${t.loop3_discoveries||0}`;
    document.getElementById('assetVal').textContent = `Activos: ${t.assets_scanned||0} | Ciclo: ${t.cycle||0} | Actual: ${t.current_asset||'-'}`;
    const hyps = t.hypotheses_total || 0;
    document.getElementById('hypVal').textContent = (hyps / 1e6).toFixed(2) + ' M';
    document.getElementById('rateVal').textContent = `Velocidad: ${(t.hypotheses_per_sec||0).toLocaleString()} hyp/s | Estado: ${t.stage||'-'}`;
    document.getElementById('statusLine').textContent = d.flags.stopping ? 'DETENIENDO...' : (d.flags.paused ? 'PAUSADO' : `ACTIVO — ${t.current_asset || 'Iniciando'} (${t.stage || '...'})`);
    let cg = '';
    (hw.cpu_cores_pct || []).forEach((v, i) => {
      cg += `<div class="core"><div class="core-fill" style="height:${Math.min(100,v)}%"></div><span>${Math.round(v)}%</span></div>`;
    });
    document.getElementById('coresGrid').innerHTML = cg;
    const filt = document.getElementById('clsFilter').value;
    let tb = '';
    (d.discoveries || []).filter(x => filt === 'ALL' || x.asset_class === filt).forEach(x => {
      tb += `<tr><td><b>${(x.quality_score||0).toFixed(1)}</b></td><td><b>${x.symbol}</b></td><td><span class="pill">${x.asset_class}</span></td>` +
            `<td><b>${x.pf_oos.toFixed(2)}</b></td><td>${x.sharpe_oos.toFixed(2)} <span style="color:#64748b;font-size:11px;">(${(x.bh_sharpe||0).toFixed(2)})</span></td>` +
            `<td>${x.ret_oos.toFixed(1)}% / ${x.dd_oos.toFixed(1)}%</td><td>${x.n_oos}</td>` +
            `<td>${(x.mc_prob*100).toFixed(1)}%</td><td><code>${x.rule}</code></td>` +
            `<td><a href="/discoveries/${x.html_file}" target="_blank">Abrir</a></td></tr>`;
    });
    document.getElementById('discBody').innerHTML = tb || '<tr><td colspan="10" style="color:#64748b;">Buscando estrategias élite que superen las pruebas estrictas de Bucle 1 + Bucle 2 + Bucle 3...</td></tr>';
  } catch (e) {}
}
setInterval(refresh, 1000);
refresh();
</script>
</body>
</html>""")

    return app


def start_dashboard_background(port: int = 8765) -> threading.Thread:
    threading.Thread(target=_hw_sampler_loop, daemon=True).start()
    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return t
