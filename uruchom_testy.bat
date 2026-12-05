@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Najpierw uruchom run.bat, zeby utworzyc srodowisko.
    pause
    exit /b 1
)
if not exist results mkdir results
echo Test: nowy algorytm na 6 klipach + porownanie z ground_truth.json
echo Pierwszy raz pobiera modele i wysyla zapytania do ASR - moze potrwac kilkanascie minut.
echo Log: results\test_log.txt
"%PY%" -u tests\compare_gt.py > results\test_log.txt 2>&1
echo Kod wyjscia: %errorlevel% >> results\test_log.txt
echo Gotowe. Raport: results\compare_gt.md
pause
