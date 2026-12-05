@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Najpierw uruchom run.bat, zeby utworzyc srodowisko.
    goto end
)
if not exist results mkdir results

echo === Modele: SepFormer 3 glosy + Nemotron-3-Diarization
"%PY%" -m pip install -q psutil
"%PY%" src\download_models.py
if errorlevel 1 echo UWAGA: nie wszystkie modele sie pobraly - szczegoly powyzej.

echo === Osobne srodowisko .venv-nemotron (transformers z obsluga Nemotron)
if not exist ".venv-nemotron\Scripts\python.exe" (
    python -m venv .venv-nemotron
    if errorlevel 1 goto end
)
set "NPY=.venv-nemotron\Scripts\python.exe"
"%NPY%" -m pip install -q --upgrade pip
"%NPY%" -m pip install -q torch soundfile numpy psutil
"%NPY%" -m pip install -q "https://github.com/huggingface/transformers/archive/08641c5b43aff7e606734299c606e3a62171bc5f.zip"
if errorlevel 1 (
    echo BLAD instalacji transformers w .venv-nemotron
    goto end
)
"%NPY%" -c "import transformers; from transformers import Nemotron3DiarizationForAudioFrameClassification; print('transformers', transformers.__version__, 'OK')"
echo Gotowe. Teraz uruchom uruchom_porownanie.bat
:end
pause
