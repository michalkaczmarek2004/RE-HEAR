"""Separacja dwoch glosow gotowym modelem SepFormer (WHAMR, 16 kHz, bez treningu)."""
import threading
from functools import lru_cache

import numpy as np

from config import SEPARATION_DIR, SEPARATION_REPO

FILES = ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt", "masknet.ckpt")
_lock = threading.Lock()


_failed = []


def _model():
    """Model albo wyjatek - nieudane ladowanie zapamietane (bez ponawiania pobierania)."""
    if _failed:
        raise RuntimeError(f"model separacji niedostepny: {_failed[0]}")
    try:
        return _load()
    except Exception as e:
        _failed.append(f"{type(e).__name__}: {e}"[:200])
        raise


@lru_cache(maxsize=1)
def _load():
    from speechbrain.inference.separation import SepformerSeparation
    from speechbrain.utils.fetching import LocalStrategy
    local = all((SEPARATION_DIR / f).exists() for f in FILES)
    kwargs = {"source": SEPARATION_DIR.as_posix() if local else SEPARATION_REPO}
    if local and "pretrained_path" in (SEPARATION_DIR / "hyperparams.yaml").read_text(encoding="utf-8"):
        kwargs["overrides"] = {"pretrained_path": SEPARATION_DIR.as_posix()}
    return SepformerSeparation.from_hparams(savedir=str(SEPARATION_DIR),
                                            local_strategy=LocalStrategy.COPY, **kwargs)


def separate(audio):
    """Zwraca dwie sciezki (2, n) o glosnosci wyrownanej do wejscia."""
    import torch
    with _lock:
        model = _model()
        with torch.inference_mode():
            est = model.separate_batch(torch.from_numpy(audio).unsqueeze(0))[0].T.numpy()
    est = est[:, :len(audio)]
    if est.shape[1] < len(audio):
        est = np.pad(est, ((0, 0), (0, len(audio) - est.shape[1])))
    ref = np.sqrt(np.mean(audio ** 2)) + 1e-9
    return np.stack([t / (np.sqrt(np.mean(t ** 2)) + 1e-9) * ref for t in est]).astype(np.float32)
