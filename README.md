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

## Lepsze rozpoznawanie mowcow (pyannote, opcjonalne)
Jednorazowo: kliknij `pobierz_pyannote.bat`, zaakceptuj warunki modelu
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
na Hugging Face i wklej token. Model trafia do `models/pyannote-community-1` (poza repozytorium),
token nie jest zapisywany i mozna go potem usunac. Dalej program dziala lokalnie, offline
i z wylaczona telemetria. Bez pobranego modelu uzywany jest ECAPA.

Model: pyannote speaker-diarization-community-1 (pyannoteAI / pyannote.audio), licencja CC BY 4.0.

## Uruchomienie (PowerShell, w katalogu repozytorium)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/asr.py          # test API
    python src/evaluate.py     # ocena (pierwsze uruchomienie pobiera model ECAPA)
    streamlit run src/ui.py

Adresy API sa tymczasowe i ustawia sie je w src/config.py.

## Jak dziala (algorytm v2, src/pipeline.py)
1. pyannote: kto mowi kiedy, w tym fragmenty z kilkoma glosami naraz.
2. ECAPA: profil glosu kazdej osoby z fragmentow, w ktorych mowi sama.
3. SepFormer (speechbrain/sepformer-whamr16k): fragmenty z dwoma glosami naraz sa rozdzielane
   na dwie sciezki, ECAPA przypisuje je do profili. 3+ glosy naraz: fragment nierozwiazany.
4. ASR kazdego fragmentu i sciezki + wyrownanie slow (wav2vec2) -> czas kazdego slowa.
5. Slowa na wspolnej osi czasu z mowca; rownoczesne wypowiedzi zachowane (znak "⟂"),
   niepewne przypisania oznaczone "⚠️".

Modele SepFormer i wav2vec2 pobieraja sie same przy pierwszym uzyciu (bez tokenu, potrzebny
internet). Gdy nowy algorytm sie nie powiedzie (np. API ASR niedostepne), aplikacja pokazuje
wynik prostszej metody i ostrzezenie. Po starcie wszystkie nagrania z `data/audio` sa
przetwarzane w tle; wyniki zapisuja sie w `cache/`.

Ocena: `python tests/compare_gt.py` -> `results/compare_gt.md`.

## Ograniczenia
- pyannote pomija osoby mowiace tylko krotkie wtracenia (np. "hmm") i laczy podobne glosy:
  w klipach 2 i 4 wykrywa 2 osoby zamiast 4
- separacja nie odzyskuje wszystkich wypowiedzi; model jest dwuglosowy
- gdy pyannote polaczy dwie osoby w jedna, separacja tego nie naprawi
- wyrownanie slow dziala dla angielskiego; dla innych jezykow czas jest szacowany
- wiele zapytan do wspolnego API ASR (kilkadziesiat na klip przy duzym nakladaniu)
- czasy pochodza z segmentow ASR i sa przyblizone
- liczba mowcow zalezy od SPEAKER_THRESHOLD i MIN_SPEAKER_SEC (src/config.py); osoby mowiace
  lacznie ponizej 3 s sa dolaczane do innego mowcy (oznaczone jako niepewne)
- brak treningu i dostrajania wag
- strojenie progu na 6 publicznych klipach moze zawyzac wynik
