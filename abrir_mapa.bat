@echo off
rem Opens the Sound Families app on this computer only. Close this window to stop.
rem For phones on the same Wi-Fi use abrir_no_celular.bat instead.
cd /d "%~dp0"
uv run python familias.py serve
pause
