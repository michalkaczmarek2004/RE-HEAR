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

## Jak dziala (algorytm v2.1, src/pipeline.py)
1. Diaryzacja: Nemotron-3-Diarization (do 8 mowcow, wiele glosow naraz) - `run.bat` przy pierwszym
   uruchomieniu sam pobiera model (~400 MB) i tworzy srodowisko `.venv-nemotron`; dziala lokalnie na CPU.
   Prog aktywnosci 0.25 z konfiguracji modelu. Gdy Nemotron niedostepny: pyannote Community-1
   (maks. 2 glosy naraz) i ostrzezenie. Wybor: `set REHEAR_DIARIZER=pyannote` przed `run.bat`.
2. ECAPA: profil glosu kazdej osoby z fragmentow, w ktorych mowi sama.
3. Separacja: 2 glosy - SepFormer WHAMR 16 kHz, 3 glosy - SepFormer WSJ0-3Mix (8 kHz).
   4+ glosow naraz: fragment jawnie oznaczony jako nierozwiazany (brak sprawdzonego modelu).
   Sciezki przypisywane do profili przez wszystkie permutacje; za malo dowodow -> mowca "?".
   Sciezki zachowuja wzgledna glosnosc (cicha sciezka nie jest podglasniana).
4. ASR fragmentow i sciezek + wyrownanie slow (wav2vec2); czas "wyrownany" lub "szacowany".
5. Wspolna os czasu, rownoczesne wypowiedzi zachowane. Przeciek miedzy sciezkami i typowe
   halucynacje ASR na cichych sciezkach sa usuwane i pokazane w "Diagnostyka" (nic nie znika po cichu).

Diagnostyka w aplikacji i w wynikach (`cache/*.v2.1.*.json`, pole `stages`): nazwy i wersje modeli,
parametry, bledy etapow, ostrzezenia (np. limit glosow naraz diaryzatora, osoby bez profilu glosu).

## Testy i porownanie
- `python tests/test_pipeline_units.py` - testy wykrytych bledow (bez modeli i bez API),
- `pobierz_modele.bat`, potem `uruchom_porownanie.bat` -> `results/porownanie.md`
  (pyannote vs Nemotron, wersja prosta vs v2.1, wyniki dla 1 / 2 / 3+ glosow naraz),
- `python tests/diagnose_v2.py`, `python tests/compare_gt.py`, `python tests/experiment_denoise.py`.
Ground truth sluzy tylko do oceny.

Licencje modeli: pyannote Community-1 CC BY 4.0, SepFormer (SpeechBrain) Apache-2.0,
Nemotron-3-Diarization OpenMDW-1.1, ECAPA (SpeechBrain) Apache-2.0. Wszystkie bez treningu.
Uwaga: Nemotron byl trenowany m.in. na AMI (czesci train/dev); nasze klipy sa z czesci testowej AMI.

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
