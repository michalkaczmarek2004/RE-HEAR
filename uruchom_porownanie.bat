@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist results mkdir results
echo Porownanie diaryzacji (pyannote vs Nemotron) i calego przeplywu na 6 klipach.
echo Wysyla zapytania do API ASR - moze potrwac 15-30 minut. Nie przerywaj.
echo Log: results\porownanie_log.txt
"%PY%" -u tests\benchmark.py > results\porownanie_log.txt 2>&1
echo Kod wyjscia: %errorlevel% >> results\porownanie_log.txt
echo Gotowe. Wyniki: results\porownanie.md
pause
