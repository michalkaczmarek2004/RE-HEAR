# RE-HEAR

Prototyp na hackathon RE:ENGINEER 2026: transkrypcja nagran wieloosobowych, rozpoznawanie
mowcow, pytania i raport z odsluchem zrodlowych fragmentow.

## Struktura
    src/              analiza dzwieku (pipeline, diarize, separate, align, asr, merge, qa) + ui.py (Streamlit)
    web/              strona WWW (server.py, static/index.html; qa.py i models.py z folderu website)
    tests/            testy jednostkowe i porownania z ground truth
    data/             publiczne dane testowe (patrz data/README.md)
    run.bat           aplikacja Streamlit
    strona.bat        strona WWW: http://127.0.0.1:8765
    ocena_qa.bat      ocena odpowiedzi LLM na pytania wzorcowe (data/questions_gt.json)
    pobierz_pyannote.bat, uruchom_porownanie.bat - jednorazowe pobranie pyannote, porownanie wariantow
    requirements.txt

## Szybki start (Windows)
1. Zainstaluj Pythona 3.10-3.13 (zaznacz "Add python.exe to PATH").
2. Sklonuj repozytorium lub pobierz ZIP i rozpakuj.
3. Kliknij dwukrotnie `strona.bat` (strona WWW) albo `run.bat` (aplikacja Streamlit).

Pierwsze uruchomienie instaluje biblioteki i pobiera modele, w tym Nemotron (~400 MB, potrzebny
internet). Dane testowe sa w `data/`. Zapisane wyniki sa w `cache/`; gdy kod lub ustawienia sie
zmienia, nagrania sa przeliczane (strona pokazuje w tym czasie poprzedni wynik).

## Strona WWW (`strona.bat`)
Lista nagran z mozliwoscia dodania wlasnego pliku WAV (do 120 s), odtwarzacz, os czasu mowcow
(klikniecie odtwarza fragment, niepewne fragmenty sa zakreskowane), transkrypcja z wyszukiwarka
i filtrem mowcow, pytania do nagrania (LLM odpowiada tylko z transkrypcji i wskazuje fragmenty
zrodlowe), wyszukiwarka cytatow ("Kto to powiedzial?") i diagnostyka modeli.
Zadane pytania zapisuja sie w `results/qa/`.

## Zapasowe rozpoznawanie mowcow (pyannote, opcjonalne)
Jednorazowo: kliknij `pobierz_pyannote.bat`, zaakceptuj warunki modelu
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
na Hugging Face i wklej token. Model trafia do `models/pyannote-community-1` (poza repozytorium),
token nie jest zapisywany i mozna go potem usunac. Dalej program dziala lokalnie, offline
i z wylaczona telemetria. Domyslnie dziala Nemotron; pyannote jest uzywany, gdy Nemotron
nie jest dostepny, a bez obu modeli - sam ECAPA.

Model: pyannote speaker-diarization-community-1 (pyannoteAI / pyannote.audio), licencja CC BY 4.0.

## Uruchomienie (PowerShell, w katalogu repozytorium)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/asr.py          # test API
    python -m web.server       # strona WWW
    streamlit run src/ui.py    # aplikacja Streamlit

Adresy API sa tymczasowe i ustawia sie je w src/config.py.

## Jak dziala (algorytm v2.3, src/pipeline.py)
Domyslnie dziala tryb stabilny (`REHEAR_EXPERIMENTAL_ROUTING=0`). Zachowuje przetwarzanie
sygnalu z v2.2, a poprawia rozdzielenie nieustalonych strumieni, cache, diagnostyke i cytaty.
Nowe heurystyki akustyczne nie poprawily ogolnego wyniku na szesciu klipach, dlatego nie
sa domyslnie wlaczone. Testuje sie je przez `REHEAR_EXPERIMENTAL_ROUTING=1`.
1. Diaryzacja: Nemotron-3-Diarization (do 8 mowcow, wiele glosow naraz) - `run.bat` przy pierwszym
   uruchomieniu sam pobiera model (~400 MB) i tworzy srodowisko `.venv-nemotron`; dziala lokalnie na CPU.
   Prog aktywnosci 0.25 z konfiguracji modelu. Gdy Nemotron niedostepny: pyannote Community-1
   (maks. 2 glosy naraz) i ostrzezenie. Wybor: `set REHEAR_DIARIZER=pyannote` przed `run.bat`.
2. ECAPA: profile glosu na podstawie diaryzacji. W trybie eksperymentalnym, gdy brakuje jednego profilu, mozliwe jest jego
   wstepne odzyskanie z co najmniej dwoch rozlacznych, zgodnych fragmentow po separacji,
   z rozpoznanymi partnerami i kontrola przecieku. To agregacja cech podczas inferencji,
   nie uczenie wag. Takie przypisania pozostaja oznaczone jako niepewne.
3. Separacja: 2 glosy - SepFormer WHAMR 16 kHz, 3 glosy - SepFormer WSJ0-3Mix (8 kHz).
   4+ glosow naraz: fragment jawnie oznaczony jako nierozwiazany (brak sprawdzonego modelu).
   Sciezki przypisywane do profili przez wszystkie permutacje; za malo dowodow -> mowca "?".
   Sciezki zachowuja wzgledna glosnosc (cicha sciezka nie jest podglasniana).
4. ASR fragmentow i sciezek + wyrownanie slow (wav2vec2); czas "wyrownany" lub "szacowany".
5. Wspolna os czasu zachowuje rownoczesne wypowiedzi, rowniez nakladanie ponizej 0.3 s.
   Tak krotkie nakladanie pozostaje w diagnostyce; ASR dostaje otaczajaca wypowiedz,
   a przypisanie slow w tym miejscu jest oznaczane jako niepewne. Tryb eksperymentalny
   dodatkowo wyklucza takie probki z profili solo i pozostawia mowce jako nieustalonego.
   Nieustalone sciezki maja oddzielne etykiety `? [U1]`, `? [U2]`; nie oznaczaja nowych,
   potwierdzonych osob i nie sa laczone w jedno zdanie. Domyslny filtr przeciekow i typowych
   halucynacji zachowuje zachowanie v2.2. Usuniete kandydaty sa dostepne w `dropped`,
   z jawnym opisem, ze decyzja byla heurystyka. Tryb eksperymentalny zachowuje cichy tekst
   i usuwa duplikat dopiero przy zgodnym tekscie oraz korelacji obu sygnalow >= 0.9.
6. Cache ASR zalezy od rzeczywistych bajtow WAV wysylanych do serwera i ustawien ASR.
   Cache wyniku zalezy od kodu, ustawien i diaryzacji. Niekompletne wyniki nie sa zapamietywane
   jako gotowe. Wyszukiwanie cytatow korzysta z czasow slow i oddzielnych strumieni glosu.

Diagnostyka w aplikacji i w wynikach (`cache/*.v2.3.*.json`, pole `stages`): nazwy i wersje modeli,
parametry, bledy etapow, ostrzezenia (np. limit glosow naraz diaryzatora, osoby bez profilu glosu).

## Testy i porownanie
- `python tests/test_pipeline_units.py` - testy wykrytych bledow (bez modeli i bez API),
- `python -u tests/verify_v23.py` - pelny przeplyw na szesciu klipach przez ASR organizatora;
  zapis wynikow i porownania z v2.2 do `results/verification_v23.json`. WER w porzadku czasu
  slow ma ograniczenia dla mowy rownoczesnej; trzeba sprawdzac tez przypisanie i odsluch.
- `uruchom_porownanie.bat` -> `results/porownanie.md`
  (pyannote vs Nemotron, wersja prosta vs v2.1, wyniki dla 1 / 2 / 3+ glosow naraz),
- `ocena_qa.bat` (lub `python tests/ocena_qa.py`) -> `results/ocena_qa/raport.md` i `wyniki.json`:
  zadaje pytania z `data/questions_gt.json` (bez odpowiedzi wzorcowych) tak jak strona (`web`),
  aplikacja Streamlit (`ui`) i wyszukiwarka cytatow bez LLM (`cytat`), potem porownuje mowce
  i przedzial czasu z wzorcem (trafienie: IoU >= 0.5). Etykiety S1, S2... sa dopasowywane do
  wzorcowych A, B... po wspolnym czasie mowy - tylko na potrzeby oceny. Dla kazdego pytania raport
  pokazuje tez, czy cytat jest w transkrypcji i czy transkrypcja ma tam wlasciwa osobe, co oddziela
  bledy LLM od bledow ASR i diaryzacji. Wymaga zapisanych wynikow (najpierw `strona.bat` lub `run.bat`).
  Opcje: `--tryb web cytat`, `--llm-url ...`, `--model ...`, `--przelicz`.
- `python tests/diagnose_v2.py`, `python tests/compare_gt.py`.
Ground truth sluzy tylko do oceny.

Licencje modeli: pyannote Community-1 CC BY 4.0, SepFormer (SpeechBrain) Apache-2.0,
Nemotron-3-Diarization OpenMDW-1.1, ECAPA (SpeechBrain) Apache-2.0. Wszystkie bez treningu.
Uwaga: Nemotron byl trenowany m.in. na AMI (czesci train/dev); nasze klipy sa z czesci testowej AMI.

## Ograniczenia
- pyannote pomija osoby mowiace tylko krotkie wtracenia (np. "hmm") i laczy podobne glosy:
  w klipach 2 i 4 wykrywa 2 osoby zamiast 4
- separacja nie odzyskuje wszystkich wypowiedzi; dostepne modele obsluguja 2 i 3 zrodla,
  a 4 glosy mowiace jednoczesnie pozostaja nierozwiazane
- gdy pyannote polaczy dwie osoby w jedna, separacja tego nie naprawi
- wyrownanie slow dziala dla angielskiego; dla innych jezykow czas jest szacowany
- wiele zapytan do wspolnego API ASR (kilkadziesiat na klip przy duzym nakladaniu)
- czasy slow pochodza z forced alignment; awaryjnie sa szacowane i oznaczane jako niepewne
- w zapasowym trybie ECAPA liczba mowcow zalezy od SPEAKER_THRESHOLD i MIN_SPEAKER_SEC; osoby mowiace
  lacznie ponizej 3 s sa dolaczane do innego mowcy (oznaczone jako niepewne)
- brak treningu i dostrajania wag
- strojenie progu na 6 publicznych klipach moze zawyzac wynik

## Dlaczego bez odszumiania
Odszumianie (noisereduce) zostalo sprawdzone eksperymentalnie i nie poprawilo wynikow, wiec jest
domyslnie wylaczone (`REHEAR_DENOISE`). Klipy to czyste nagrania AMI bez dodanego szumu
(`artificial_noise_global_snr_db: null`), a glowne bledy wynikaly z mowy nakladajacej sie i mylenia
mowcow - na to dziala separacja, nie odszumianie (drugi glos to mowa, nie szum). Odszumianie
znieksztalca tez barwe glosu, na ktorej opieraja sie profile ECAPA. Prog Nemotrona 0.25 nie jest
filtrem dzwieku: to granica prawdopodobienstwa, od ktorej uznajemy, ze dana osoba mowi w ramce,
wzieta z konfiguracji modelu, a nie dobrana pod wyniki.

Opcjonalnie `REHEAR_HIGHPASS_HZ=80` wlacza filtr dolnych zaklocen przed diaryzacja i separacja.
Domyslnie filtr i odszumianie sa wylaczone: poprawa energii szumu nie gwarantuje poprawy ASR
ani zachowania cichego rozmowcy. Filtr nie nadpisuje oryginalnego nagrania. Po zmianie kodu
lub zmiennych srodowiskowych zatrzymaj aplikacje i uruchom ponownie `run.bat`.
Progi podobienstwa ECAPA sa heurystykami, nie skalibrowanym prawdopodobienstwem identyfikacji.
Ocena jednoznacznosci przypisania dotyczy kazdej sciezki osobno: niejasna para glosow
nie odbiera etykiety trzeciemu, wyraznie rozpoznanemu rozmowcy (tryb eksperymentalny).
