@echo off
title Motor Cuantitativo GPU RTX 5060 + 32 Hilos
cd /d C:\cTraderLogs\PROYECTO_QUANT_GPU_ENGINE
echo Iniciando Dashboard en http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
C:\cTraderLogs\PROYECTO_QUANT_GPU_ENGINE\.venv\Scripts\python.exe -u main_engine.py
pause
