# RE-HEAR

Prototyp na hackathon RE:ENGINEER 2026: transkrypcja nagran wieloosobowych, rozpoznawanie
mowcow, pytania i raport z odsluchem zrodlowych fragmentow.

## Struktura
    src/              kod (config, asr, diarize, merge, qa, ui, evaluate)
    data/             publiczne dane testowe (patrz data/README.md)
    requirements.txt

## Szybki start (Windows)
1. Zainstaluj Pythona 3.10-3.13 (zaznacz "Add python.exe to PATH").
2. Sklonuj repozytorium lub pobierz ZIP i rozpakuj.
3. Kliknij dwukrotnie `run.bat`.

Pierwsze uruchomienie instaluje biblioteki, a pierwsze "Przetworz" pobiera model ECAPA
(potrzebny internet). Dane testowe sa w `data/`.

## Uruchomienie (PowerShell, w katalogu repozytorium)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/asr.py          # test API
    python src/evaluate.py     # ocena (pierwsze uruchomienie pobiera model ECAPA)
    streamlit run src/ui.py

Adresy API sa tymczasowe i ustawia sie je w src/config.py.

## Ograniczenia
- jeden mowca na segment ASR; nakladajaca sie mowa nie jest rozdzielana
- czasy pochodza z segmentow ASR i sa przyblizone
- liczba mowcow zalezy od SPEAKER_THRESHOLD i MIN_SPEAKER_SEC (src/config.py); osoby mowiace
  lacznie ponizej 3 s sa dolaczane do innego mowcy (oznaczone jako niepewne)
- brak treningu i dostrajania wag
- strojenie progu na 6 publicznych klipach moze zawyzac wynik
