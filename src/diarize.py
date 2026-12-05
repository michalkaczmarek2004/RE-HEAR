"""Prosta diaryzacja: gotowy model ECAPA (bez treningu) + klasteryzacja segmentow ASR.
Ograniczenie: jeden mowca na segment, nakladajaca sie mowa nie jest rozdzielana."""
import threading
from functools import lru_cache

import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering

from config import MIN_SPEAKER_SEC, ROOT, SPEAKER_THRESHOLD


MODEL_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
               "classifier.ckpt", "label_encoder.ckpt")
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    folder = ROOT / "models" / "ecapa"
    kwargs = {"source": "speechbrain/spkrec-ecapa-voxceleb"}
    if all((folder / f).exists() for f in MODEL_FILES):  # juz pobrany: bez zapytan do sieci
        kwargs = {"source": folder.as_posix(), "overrides": {"pretrained_path": folder.as_posix()}}
    return EncoderClassifier.from_hparams(
        savedir=str(folder),
        local_strategy=LocalStrategy.COPY,  # Windows: bez symlinkow
        **kwargs,
    )


def model():
    with _lock:
        return _load_model()


def embed(audio):
    import torch
    e = model().encode_batch(torch.from_numpy(audio).unsqueeze(0)).squeeze().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def merge_small(embs, labels, durations):
    """Dolacza male grupy do najblizszego glownego mowcy. Zwraca (etykiety, czy_przeniesiony)."""
    total = {c: durations[labels == c].sum() for c in set(labels)}
    big = [c for c in total if total[c] >= MIN_SPEAKER_SEC] or [max(total, key=total.get)]
    centers = np.array([(embs[labels == c] * durations[labels == c, None]).sum(0) for c in big])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9
    moved = [c not in big for c in labels]
    new = [big[int(np.argmax(centers @ e))] if m else c for e, c, m in zip(embs, labels, moved)]
    return new, moved


def assign_speakers(path, segments, n_speakers=None):
    """Zwraca liste (mowca, krotki_segment) w kolejnosci segmentow."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError("Oczekiwany WAV 16 kHz")

    embs, short = [], []
    for s in segments:
        a, b = int(s["start"] * sr), min(int(s["end"] * sr), len(audio))
        clip = audio[a:b]
        short.append(len(clip) < sr)  # < 1 s: slaby embedding
        if len(clip) < sr // 2:
            clip = np.pad(clip, (0, sr // 2 - len(clip)))
        embs.append(embed(clip))
    if not embs:
        return []
    if len(embs) == 1:
        return [("S1", short[0])]

    if n_speakers:
        cl = AgglomerativeClustering(n_clusters=min(n_speakers, len(embs)),
                                     metric="cosine", linkage="average")
    else:
        cl = AgglomerativeClustering(n_clusters=None, distance_threshold=SPEAKER_THRESHOLD,
                                     metric="cosine", linkage="average")
    embs = np.array(embs)
    labels = cl.fit_predict(embs)
    if not n_speakers:  # liczba podana recznie ma pierwszenstwo
        durations = np.array([s["end"] - s["start"] for s in segments])
        labels, moved = merge_small(embs, labels, durations)
        short = [a or b for a, b in zip(short, moved)]
    names = {}
    for lab in labels:
        names.setdefault(lab, f"S{len(names) + 1}")
    return [(names[lab], sh) for lab, sh in zip(labels, short)]
