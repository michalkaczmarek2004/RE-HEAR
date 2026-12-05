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

# Adresy tuneli sa tymczasowe - w razie zmiany popraw tylko tutaj
ASR_URL = "https://para-manga-tapes-graphical.trycloudflare.com/asr/transcribe"
LLM_URL = "https://shower-disco-fraction-hunting.trycloudflare.com/v1"
LLM_MODEL = "gpt-oss-local"

# Im mniejszy prog, tym wiecej wykrytych mowcow
SPEAKER_THRESHOLD = 0.70
# Grupa glosu z mniejsza laczna iloscia mowy nie jest liczona jako osobny mowca
MIN_SPEAKER_SEC = 3.0
