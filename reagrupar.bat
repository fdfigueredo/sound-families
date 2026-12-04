@echo off
rem Rebuild the families from scratch (use after adding a lot of new music, or when the update
rem reports many songs with no clear family). Family names carry over to the most similar new
rem groups; any brand-new group gets a suggested name to review in names.json.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
set TRANSFORMERS_VERBOSITY=error
echo As familias serao recalculadas do zero. Faixas podem mudar de familia.
choice /m "Continuar"
if errorlevel 2 exit /b
uv run python familias.py update
uv run python familias.py cluster
echo.
echo Pronto. Recarregue o app no navegador (F5).
pause
