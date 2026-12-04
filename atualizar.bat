@echo off
rem After importing new music into rekordbox: analyse the new files and place them in the
rem existing families. Reads rekordbox only; never writes to it. Then reload the app.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
set TRANSFORMERS_VERBOSITY=error
uv run python familias.py update
rem Style, voice and language of the new songs (about 40 s per song); the Estilos tab picks them up.
uv run python escuta.py
echo.
echo Pronto. Recarregue o app no navegador (F5).
pause
