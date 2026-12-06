"""Jednorazowe pobranie modelu pyannote do models/. Token nie jest nigdzie zapisywany."""
import os
import sys
from getpass import getpass

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

from config import PYANNOTE_DIR, PYANNOTE_REPO

print(f"Model: {PYANNOTE_REPO}")
print(f"1. Zaakceptuj warunki: https://huggingface.co/{PYANNOTE_REPO}")
print("2. Utworz token (Read): https://huggingface.co/settings/tokens")
token = os.getenv("HF_TOKEN") or getpass("3. Wklej token (nie bedzie widoczny) i Enter: ").strip()
if not token:
    sys.exit("Brak tokenu.")

try:
    snapshot_download(PYANNOTE_REPO, local_dir=PYANNOTE_DIR, token=token)
except GatedRepoError:
    sys.exit("Brak dostepu: najpierw zaakceptuj warunki modelu na Hugging Face tym samym kontem.")
except HfHubHTTPError as e:
    sys.exit(f"Blad pobierania: {e}")
finally:
    del token

if not (PYANNOTE_DIR / "config.yaml").exists():
    sys.exit("Pobrano niekompletny model - sprobuj ponownie.")
print(f"Gotowe: {PYANNOTE_DIR}")
print("Token nie zostal zapisany. Mozesz go teraz usunac na https://huggingface.co/settings/tokens")
