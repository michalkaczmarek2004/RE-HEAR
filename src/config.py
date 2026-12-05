import hashlib
import os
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

# Nowy algorytm (pyannote + ECAPA + SepFormer + ASR fragmentow + wyrownanie slow).
# Modele SepFormer i wav2vec2 pobieraja sie same przy pierwszym uzyciu (bez tokenu).
SEPARATION_REPO = "speechbrain/sepformer-whamr16k"
SEPARATION_DIR = ROOT / "models" / "sepformer-whamr16k"
ALIGN_DIR = ROOT / "models" / "wav2vec2-align"
PIPELINE_VERSION = "v2.0"   # zmiana wersji = ponowne przeliczenie wynikow
ASR_PARALLEL = 2            # jednoczesne zapytania do wspolnego API ASR

# Zapasowy ECAPA (gdy brak pyannote): im mniejszy prog, tym wiecej wykrytych mowcow
SPEAKER_THRESHOLD = 0.70
# Grupa glosu z mniejsza laczna iloscia mowy nie jest liczona jako osobny mowca
MIN_SPEAKER_SEC = 3.0
