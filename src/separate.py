"""Separacja glosow gotowymi modelami SepFormer (bez treningu).
2 glosy: sepformer-whamr16k (16 kHz, szum i poglos), 3 glosy: sepformer-wsj03mix (8 kHz).
Sciezki zachowuja WZGLEDNA glosnosc (jeden wspolny wspolczynnik) - cicha sciezka zostaje cicha,
wiec przeciek i szum nie sa podglasniane do poziomu mowy."""
import threading

import numpy as np

from config import SEPARATORS

SR = 16000
FILES = ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt", "masknet.ckpt")
_lock = threading.Lock()
_models, _failed = {}, {}


def info(n):
    s = SEPARATORS.get(n)
    return None if s is None else {"model": s["repo"], "sample_rate": s["sr"], "voices": n}


def available(n):
    """Model dla n glosow istnieje w konfiguracji i nie zawiodl w tej sesji (pobiera sie przy 1. uzyciu)."""
    return n in SEPARATORS and n not in _failed


def _model(n):
    if n in _failed:
        raise RuntimeError(_failed[n])
    if n not in _models:
        s = SEPARATORS.get(n)
        if s is None:
            raise RuntimeError(f"brak modelu separacji dla {n} glosow")
        try:
            from speechbrain.inference.separation import SepformerSeparation
            from speechbrain.utils.fetching import LocalStrategy
            local = all((s["dir"] / f).exists() for f in FILES)
            kwargs = {"source": s["dir"].as_posix() if local else s["repo"]}
            if local and "pretrained_path" in (s["dir"] / "hyperparams.yaml").read_text(encoding="utf-8"):
                kwargs["overrides"] = {"pretrained_path": s["dir"].as_posix()}
            _models[n] = SepformerSeparation.from_hparams(savedir=str(s["dir"]),
                                                          local_strategy=LocalStrategy.COPY, **kwargs)
        except Exception as e:  # zapamietane - bez ponawiania pobierania przy kazdym fragmencie
            _failed[n] = f"{s['repo']}: {type(e).__name__}: {e}"[:300]
            raise RuntimeError(_failed[n]) from e
    return _models[n]


def separate(audio, n=2):
    """Zwraca (sciezki [n, len], poziomy wzgledne 0-1). Wejscie i wyjscie 16 kHz."""
    import torch
    import torchaudio.functional as F
    sr = SEPARATORS[n]["sr"]
    x = torch.from_numpy(audio)
    if sr != SR:
        x = F.resample(x, SR, sr)
    with _lock:
        model = _model(n)
        with torch.inference_mode():
            est = model.separate_batch(x.unsqueeze(0))[0].T
    if sr != SR:
        est = F.resample(est, sr, SR)
    est = est.numpy()[:, :len(audio)]
    if est.shape[1] < len(audio):
        est = np.pad(est, ((0, 0), (0, len(audio) - est.shape[1])))
    rms = np.sqrt(np.mean(est ** 2, axis=1)) + 1e-9
    gain = (np.sqrt(np.mean(audio ** 2)) + 1e-9) / rms.max()   # wspolny dla wszystkich sciezek
    return (est * gain).astype(np.float32), (rms / rms.max()).round(3)
