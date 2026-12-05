"""Prosta diaryzacja: gotowy model ECAPA (bez treningu) + klasteryzacja segmentow ASR.
Ograniczenie: jeden mowca na segment, nakladajaca sie mowa nie jest rozdzielana."""
from functools import lru_cache

import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering

from config import ROOT, SPEAKER_THRESHOLD


@lru_cache(maxsize=1)
def model():
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ROOT / "models" / "ecapa"),
        local_strategy=LocalStrategy.COPY,  # Windows: bez symlinkow
    )


def embed(audio):
    import torch
    e = model().encode_batch(torch.from_numpy(audio).unsqueeze(0)).squeeze().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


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
    labels = cl.fit_predict(np.array(embs))
    names = {}
    for lab in labels:
        names.setdefault(lab, f"S{len(names) + 1}")
    return [(names[lab], sh) for lab, sh in zip(labels, short)]
