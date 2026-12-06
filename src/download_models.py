"""Jednorazowe pobranie modeli do porownania (bez treningu, bez tokenu jesli repo nie jest bramkowane):
- SepFormer WSJ0-3Mix (separacja 3 glosow, Apache-2.0),
- NVIDIA Nemotron-3-Diarization (OpenMDW-1.1) - tylko pliki dla transformers (bez .nemo/GGUF).
Token (jesli bedzie potrzebny) nie jest zapisywany."""
import sys
from getpass import getpass

sys.path.insert(0, __file__.rsplit("src", 1)[0] + "src")
from config import NEMOTRON_DIR, NEMOTRON_REPO  # noqa: E402

ok = True
if "--nemotron-only" not in sys.argv:
    print("1/2 SepFormer WSJ0-3Mix (separacja 3 glosow)...")
    try:
        import separate
        separate._model(3)
        print("    gotowe")
    except Exception as e:
        ok = False
        print(f"    BLAD: {e}")

print(f"2/2 {NEMOTRON_REPO} ...")
from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError  # noqa: E402

patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.md"]
try:
    snapshot_download(NEMOTRON_REPO, local_dir=NEMOTRON_DIR, allow_patterns=patterns)
    print("    gotowe")
except (GatedRepoError, HfHubHTTPError) as e:
    print(f"    Repozytorium wymaga zalogowania ({type(e).__name__}).")
    print(f"    Zaakceptuj warunki: https://huggingface.co/{NEMOTRON_REPO} i utworz token (Read).")
    token = getpass("    Wklej token (Enter = pomin): ").strip()
    if token:
        try:
            snapshot_download(NEMOTRON_REPO, local_dir=NEMOTRON_DIR, allow_patterns=patterns, token=token)
            print("    gotowe (token nie zostal zapisany)")
        except Exception as e2:
            ok = False
            print(f"    BLAD: {e2}")
    else:
        ok = False
    del token
sys.exit(0 if ok else 1)
