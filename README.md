# RE-HEAR

Prototyp na hackathon RE:ENGINEER 2026: transkrypcja nagran wieloosobowych, rozpoznawanie
mowcow, pytania i raport z odsluchem zrodlowych fragmentow.

## Struktura
    src/              kod (config, asr, diarize, merge, qa, ui, evaluate)
    data/             dane lokalne (poza repozytorium, patrz data/README.md)
    requirements.txt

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
- liczba mowcow zalezy od SPEAKER_THRESHOLD (src/config.py)
- brak treningu i dostrajania wag
- strojenie progu na 6 publicznych klipach moze zawyzac wynik
