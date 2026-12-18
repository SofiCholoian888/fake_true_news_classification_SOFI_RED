@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title News - local demo
set "PYTHONUTF8=1"
set "UV_NATIVE_TLS=1"
set "UV=.local-tools\uv-0.8.22.data\scripts\uv.exe"
set "PY=.local-venv\Scripts\python.exe"
if exist "%PY%" if exist ".local-venv\ready" goto start

echo [1/3] Preparing Python 3.12 for Windows x64...
if not exist "%UV%" (
    if not exist ".local-tools" mkdir ".local-tools"
    powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $zip='.local-tools\uv.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://files.pythonhosted.org/packages/38/82/94f08992eeb193dc3d5baac437d1867cd37f040f34c7b1a4b1bde2bc4b4b/uv-0.8.22-py3-none-win_amd64.whl' -OutFile $zip; if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne 'cda349c9ea53644d8d9ceae30db71616b733eb5330375ab4259765aef494b74e') {throw 'Checksum error'}; Expand-Archive -LiteralPath $zip -DestinationPath '.local-tools' -Force"
    if errorlevel 1 goto failed
)
if not exist "%PY%" (
    "%UV%" venv --python 3.12 .local-venv
    if errorlevel 1 goto failed
)
echo [2/3] Installing packages. Please wait...
"%UV%" pip install --python "%PY%" -r requirements-local.txt
if errorlevel 1 goto failed
echo ok> ".local-venv\ready"

:start
echo [3/3] Starting News. Keep this window open.
"%PY%" -m news.local
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Startup failed. See WINDOWS.md for help.
pause
exit /b 1
