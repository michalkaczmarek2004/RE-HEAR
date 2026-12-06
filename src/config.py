import hashlib
import json
import os
import warnings

# pyannote probuje zaladowac torchcodec (dekodowanie plikow audio). Nie jest uzywany - nagranie
# przekazujemy z pamieci - a na Windows bez FFmpeg / przy innej wersji torch zglasza
# "WinError 127". Ostrzezenie jest niegrozne, wiec je wyciszamy.
warnings.filterwarnings("ignore", message=r"(?s).*torchcodec")
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # katalog repozytorium


def find_data():
    """REHEAR_DATA, potem data/ w repo, potem folder REHEAR obok lub wyzej."""
    if os.getenv("REHEAR_DATA"):
        return Path(os.environ["REHEAR_DATA"])
    candidates = [ROOT / "data"] + [p / "REHEAR" for p in ROOT.parents]
    return next((c for c in candidates if (c / "inputs.json").exists()), ROOT / "data")


DATA = find_data()
CACHE = ROOT / "cache"


def file_key(path):
    """Krotki skrot zawartosci pliku - klucz pamieci podrecznej."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]

# Adresy tuneli sa tymczasowe - w razie zmiany popraw tylko tutaj
ASR_URL = "https://para-manga-tapes-graphical.trycloudflare.com/asr/transcribe"
LLM_URL = "https://shower-disco-fraction-hunting.trycloudflare.com/v1"
LLM_MODEL = "gpt-oss-local"

# pyannote (opcjonalny): po jednorazowym pobraniu (pobierz_pyannote.bat) dziala lokalnie,
# bez tokenu. Gdy folderu brak, uzywany jest model ECAPA.
PYANNOTE_REPO = "pyannote/speaker-diarization-community-1"
PYANNOTE_DIR = ROOT / "models" / "pyannote-community-1"

# Diaryzacja: "auto" = Nemotron-3-Diarization, gdy pobrany (run.bat / strona.bat pobieraja go same), inaczej pyannote.
# Nemotron dziala w osobnym srodowisku .venv-nemotron (wymaga nowszych bibliotek niz pyannote).
DIARIZER = os.getenv("REHEAR_DIARIZER", "auto")      # auto | pyannote | nemotron
NEMOTRON_REPO = "nvidia/Nemotron-3-Diarization"
NEMOTRON_DIR = ROOT / "models" / "nemotron-3-diarization"
NEMOTRON_THRESHOLD = None   # None = prog z konfiguracji modelu (prediction_score_threshold, 0.25)
NEMOTRON_VENV = ROOT / ".venv-nemotron"

# Separacja przed ASR (gotowe modele SepFormer, bez treningu):
# 2 glosy - WHAMR 16 kHz (szum + poglos), 3 glosy - WSJ0-3Mix (8 kHz).
# 4+ glosow naraz: brak sprawdzonego gotowego modelu -> fragment "nierozwiazany".
SEPARATORS = {
    2: {"repo": "speechbrain/sepformer-whamr16k", "dir": ROOT / "models" / "sepformer-whamr16k", "sr": 16000},
    3: {"repo": "speechbrain/sepformer-wsj03mix", "dir": ROOT / "models" / "sepformer-wsj03mix", "sr": 8000},
}
SEPARATION_REPO = SEPARATORS[2]["repo"]
SEPARATION_DIR = SEPARATORS[2]["dir"]
ALIGN_DIR = ROOT / "models" / "wav2vec2-align"
PIPELINE_VERSION = "v2.3"   # oddzielne strumienie, cache sygnalu, profile po separacji
ASR_CACHE_TAG = "v2.0"      # klucz zapamietanych odpowiedzi ASR fragmentow (nie zmieniac bez potrzeby)
ASR_PARALLEL = 2            # jednoczesne zapytania do wspolnego API ASR

# Przypisanie i filtrowanie (wartosci dobrane na wynikach, opis w README):
MIN_MARGIN = 0.10   # min. roznica podobienstwa ECAPA, ponizej: "mowca nieustalony"
LEAK_LEVEL = 0.30   # sciezka ciszej niz 30% najglosniejszej w fragmencie = mozliwy przeciek
DENOISE = os.getenv("REHEAR_DENOISE", "none")         # none | mix | tracks (eksperymentalne)
HIGHPASS_HZ = float(os.getenv("REHEAR_HIGHPASS_HZ", "0"))  # 0 = oryginal; np. 80 do porownania
MIN_VOICE_SIM = 0.25  # ponizej: nieustalony; 0.25-0.45: przypisanie wstepne, nie prawdopodobienstwo
EXPERIMENTAL_ROUTING = os.getenv("REHEAR_EXPERIMENTAL_ROUTING", "0") == "1"

# Zapasowy ECAPA (gdy brak pyannote): im mniejszy prog, tym wiecej wykrytych mowcow
SPEAKER_THRESHOLD = 0.70
# Grupa glosu z mniejsza laczna iloscia mowy nie jest liczona jako osobny mowca
MIN_SPEAKER_SEC = 3.0


def pipeline_signature():
    """Code and effective settings invalidate disk/UI caches together."""
    settings = {"version": PIPELINE_VERSION, "diarizer": DIARIZER, "threshold": NEMOTRON_THRESHOLD,
                "denoise": DENOISE, "highpass": HIGHPASS_HZ, "margin": MIN_MARGIN,
                "voice_similarity": MIN_VOICE_SIM, "leak": LEAK_LEVEL, "asr": ASR_URL,
                "experimental_routing": EXPERIMENTAL_ROUTING}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in sorted((ROOT / "src").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))  # niezalezne od koncow linii (Windows/Git)
    return digest.hexdigest()[:16]
