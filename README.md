# Motor Cuantitativo GPU + 32 Hilos (V2.0 + Cartera Pepperstone + Modo Macro/FX)

Sistema autónomo de descubrimiento estadístico, optimización robusta por meseta, backtesting Out-of-Sample multi-régimen / multi-temporalidad y simulación de cartera unificada para Pepperstone.

## Hardware Aprovechado
- **CPU**: AMD Ryzen 9 8940HX (16 núcleos / 32 hilos lógicos) -> `ThreadPoolExecutor(32)` con Numba `@njit(nogil=True)` (~2.5 GB RAM total, cero procesos huérfanos).
- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, `sm_120`, PyTorch CUDA 12.8) -> Barrido masivo (`65,536 × 16 = 1,048,576` combinaciones/activo a ~5–7M hipótesis/seg), `4,000` permutaciones circulares en IS y OOS, optimización por meseta 5D y Monte Carlo `10,000` trayectorias OOS.

## Los 5 Parámetros Causales (D1, Entrada `Open[t+1]`)
1. `vol_rel`: Volumen relativo (`Volume[t] / SMA(Volume, 20)[t-1]`).
2. `range_atr`: Rango normalizado (`(High[t] - Low[t]) / ATR14[t-1]`).
3. `close_pos`: Posición del cierre en el rango / IBS (`(Close[t] - Low[t]) / (High[t] - Low[t])`).
4. `ext_z`: Extensión de retorno de 5 días en ATRs.
5. `trend_dist`: Distancia estructural a EMA50 en ATRs.

## Fase 1: Simulador de Cartera Pepperstone & Scanner Élite
- `portfolio_backtest_v4.py`: Cruza los hallazgos OOS con Pepperstone (`*.US`, `UK100`, `XAGUSD`) y compara Salida Original vs Gestión Híbrida V4 (`TP1 50% 2R + Break-Even + Runner EMA10`) vs Escudo Macro (`SPY SMA200 + RS + VIX`).
- `scanner_elite_pepperstone.py` / `EJECUTAR_SCANNER_ELITE.bat`: Scanner diario para detectar órdenes de la cartera élite para el `Open` de la próxima sesión.

## Fase 2: Modo Especializado Macro / Forex / Commodities / Índices / Crypto
- `INICIAR_MOTOR_MACRO_FX.bat` (`python main_engine.py --universe macro --profile macro`):
  - Integra pares reales de **Pepperstone MT5** (con *tick volume* real), **Futuros CME** (`6E=F`, `6B=F`, `6J=F`, `6A=F`, `6C=F`, `6S=F`, `ES=F`, `NQ=F`, `GC=F`, `SI=F`, `CL=F`, `NG=F`, `PL=F`), **Crypto** e **Índices/ETFs** con umbrales calibrados para FX/Macro (`PF_OOS >= 1.20`, `Sharpe >= 0.55`, `p_perm_oos <= 0.015`, `MC >= 92%`).

## Controles
- Monitor en vivo: `http://127.0.0.1:8765`
- Notificaciones silenciosas (Toast de Windows + dossiers HTML/JSON en `discoveries/`, sin pitido).
- Detener limpiamente: `DETENER_MOTOR.bat` o botón **Detener Motor** en el dashboard.
