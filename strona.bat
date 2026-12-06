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

"%PY%" -c "import sys; from importlib.util import find_spec as f; sys.exit(not all(map(f, 'streamlit speechbrain torch torchaudio openai rapidfuzz jiwer soundfile sklearn pyannote.audio psutil'.split())))" >nul 2>&1
if errorlevel 1 (
    echo Instaluje biblioteki, to moze potrwac kilka minut ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)

call :nemotron

echo Uruchamiam strone RE:HEAR: http://127.0.0.1:8765   Zatrzymanie: Ctrl+C
"%PY%" -m web.server
if errorlevel 1 goto error
exit /b 0

rem ---- Nemotron-3-Diarization: model i osobne srodowisko .venv-nemotron, jednorazowo ----
rem Gdy cos sie nie uda, aplikacja dziala z pyannote i pokazuje ostrzezenie.
:nemotron
if /i "%REHEAR_DIARIZER%"=="pyannote" exit /b 0
set "NPY=.venv-nemotron\Scripts\python.exe"
if not exist "models\nemotron-3-diarization\model.safetensors" (
    echo Pobieram model Nemotron-3-Diarization - jednorazowo, ok. 400 MB ...
    "%PY%" src\download_models.py --nemotron-only
)
if not exist "%NPY%" (
    echo Tworze srodowisko .venv-nemotron - jednorazowo, kilka minut ...
    python -m venv .venv-nemotron
)
if not exist "%NPY%" goto nemotron_fail
"%NPY%" -c "from transformers import Nemotron3DiarizationForAudioFrameClassification; import soundfile, torch" >nul 2>&1
if not errorlevel 1 goto nemotron_ok
echo Instaluje biblioteki dla Nemotron ...
"%NPY%" -m pip install -q --upgrade pip
"%NPY%" -m pip install -q torch soundfile numpy psutil "https://github.com/huggingface/transformers/archive/08641c5b43aff7e606734299c606e3a62171bc5f.zip"
"%NPY%" -c "from transformers import Nemotron3DiarizationForAudioFrameClassification; import soundfile, torch" >nul 2>&1
if errorlevel 1 goto nemotron_fail
:nemotron_ok
if not exist "models\nemotron-3-diarization\model.safetensors" goto nemotron_fail
echo Diaryzacja: Nemotron-3-Diarization - lokalnie
exit /b 0
:nemotron_fail
echo UWAGA: Nemotron niedostepny - aplikacja uzyje pyannote. Szczegoly w panelu Diagnostyka.
exit /b 0

:error
echo.
echo Cos poszlo nie tak - sprawdz komunikat powyzej.
pause
exit /b 1
