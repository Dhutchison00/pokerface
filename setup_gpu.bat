@echo off
rem GPU setup for an NVIDIA card, in two independent parts. Safe to run again at any time.
rem
rem 1. OCR: replaces the CPU onnxruntime with onnxruntime-gpu plus the CUDA 13 / cuDNN 9 runtime
rem    from pip (about 1.5 GB; no separate CUDA install needed). Needs an NVIDIA driver new enough
rem    for CUDA 13 (R580 or later). If anything fails, the CPU build is put back, so the HUD keeps
rem    working. Run this again after reinstalling requirements.txt.
rem    Undo: .venv\Scripts\python -m pip uninstall -y onnxruntime-gpu  then  pip install onnxruntime
rem
rem 2. GTOpen solver: installs the CUDA 12 runtime compiler (nvidia-cuda-nvrtc-cu12, about 180 MB)
rem    into the GTOpen checkout's own .cuda-nvrtc folder, where the HUD looks for it when it starts
rem    gto-server (preflop_hud\gtopen.py). It is kept out of .venv, which holds the CUDA 13 runtime
rem    for OCR. Only done when a GTOpen folder is configured ("gtopen_dir" in config.json or the
rem    HUD_GTOPEN_DIR environment variable) and skipped when the folder already has it. Building
rem    GTOpen itself (Rust, cargo) is not done here: see README.md.
rem    Undo: delete the .cuda-nvrtc folder in the GTOpen checkout.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run start.bat once first to create .venv.
  goto :eof
)
where nvidia-smi >nul 2>nul || (
  echo No NVIDIA driver found: OCR stays on the CPU.
  goto :eof
)
set PY=".venv\Scripts\python.exe"

echo Installing onnxruntime-gpu with CUDA and cuDNN...
%PY% -m pip uninstall -y onnxruntime >nul 2>nul
%PY% -m pip install "onnxruntime-gpu[cuda,cudnn]" || goto :ocr_fallback
%PY% -c "import onnxruntime as o; o.preload_dlls(); import sys; sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 1)" || goto :ocr_fallback
echo GPU OCR ready. The HUD prints "OCR device: cuda" when it starts.
goto :gtopen

:ocr_fallback
echo GPU setup failed: putting the CPU onnxruntime back.
%PY% -m pip uninstall -y onnxruntime-gpu >nul 2>nul
%PY% -m pip install --force-reinstall onnxruntime

:gtopen
rem the GTOpen folder, found the way the HUD finds it: HUD_GTOPEN_DIR first, then config.json
set "GT="
for /f "usebackq delims=" %%G in (`.venv\Scripts\python.exe -c "import json,os;p='config.json';print(os.environ.get('HUD_GTOPEN_DIR') or (json.load(open(p)).get('gtopen_dir') if os.path.exists(p) else '') or '')" 2^>nul`) do set "GT=%%G"
if not defined GT goto :gtopen_unset
if not exist "%GT%\" goto :gtopen_missing
if exist "%GT%\.cuda-nvrtc\nvidia\cuda_nvrtc\bin\" goto :gtopen_have

echo Installing the GTOpen solver's CUDA runtime into "%GT%\.cuda-nvrtc"...
%PY% -m pip install --target "%GT%\.cuda-nvrtc" nvidia-cuda-nvrtc-cu12 || goto :gtopen_failed
echo GTOpen CUDA runtime ready.
goto :gtopen_built

:gtopen_have
echo GTOpen CUDA runtime already installed in "%GT%\.cuda-nvrtc".

:gtopen_built
if not exist "%GT%\target\release\gto-server.exe" echo GTOpen is not built yet: run "cargo build --release -p server --features gpu" in "%GT%". See README.md.
goto :eof

:gtopen_unset
echo No GTOpen folder configured: skipping the solver's CUDA runtime.
echo Set "gtopen_dir" in config.json or HUD_GTOPEN_DIR, then run this again.
goto :eof

:gtopen_missing
echo GTOpen folder "%GT%" does not exist: skipping the solver's CUDA runtime.
goto :eof

:gtopen_failed
echo Installing the GTOpen CUDA runtime failed: GTOpen's GPU solves may not run. The rest of the HUD is unaffected.
