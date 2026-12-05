@echo off
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"

if not exist "%PY%" (
    python -c "import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))" >nul 2>&1
    if errorlevel 1 (
        echo Potrzebny jest Python 3.10 - 3.13 dodany do PATH: https://www.python.org/downloads/
        goto error
    )
    echo Tworze srodowisko .venv ...
    python -m venv .venv
    if errorlevel 1 goto error
    set "PY=.venv\Scripts\python.exe"
)

"%PY%" -c "import sys; from importlib.util import find_spec as f; sys.exit(not all(map(f, 'streamlit speechbrain torch torchaudio openai rapidfuzz jiwer soundfile sklearn pyannote.audio'.split())))" >nul 2>&1
if errorlevel 1 (
    echo Instaluje biblioteki, to moze potrwac kilka minut ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)

echo Uruchamiam aplikacje. Zatrzymanie: Ctrl+C
"%PY%" -m streamlit run src\ui.py
if errorlevel 1 goto error
exit /b 0

:error
echo.
echo Cos poszlo nie tak - sprawdz komunikat powyzej.
pause
exit /b 1
