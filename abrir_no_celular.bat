@echo off
rem Opens the app here AND for phones on the same Wi-Fi. Phones need the key in the QR code.
rem The first time, Windows asks whether Python may use the network: allow PRIVATE networks only.
rem Close this window to stop.
cd /d "%~dp0"
chcp 65001 >nul
uv run python familias.py serve --lan
pause
