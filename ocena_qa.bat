@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
echo Ocena odpowiedzi LLM na pytania wzorcowe (data\questions_gt.json).
echo Uzywa zapisanych transkrypcji - najpierw otworz raz strona.bat albo run.bat.
echo.
"%PY%" -u tests\ocena_qa.py %*
echo.
echo Raport: results\ocena_qa\raport.md
pause
