"""Diaryzacja gotowymi modelami (bez treningu).
- Nemotron-3-Diarization (do 8 mowcow, wiele glosow naraz) - gdy pobrany, w osobnym srodowisku,
- pyannote Community-1 (punkt odniesienia; maks. 2 glosy naraz),
- zapasowo ECAPA + klasteryzacja segmentow ASR (jeden mowca na segment)."""
import json
import os
import subprocess
import sys
import threading
import warnings
from functools import lru_cache

import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering

from config import (CACHE, DIARIZER, MIN_SPEAKER_SEC, NEMOTRON_DIR, NEMOTRON_THRESHOLD, NEMOTRON_VENV,
                    PYANNOTE_DIR, ROOT, SPEAKER_THRESHOLD, file_key)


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


def pyannote_available():
    return (PYANNOTE_DIR / "config.yaml").exists()


_pyannote_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_pyannote():
    os.environ["HF_HUB_OFFLINE"] = "1"  # tylko pliki lokalne, bez tokenu
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"  # bez telemetrii
    warnings.filterwarnings("ignore", message=r"(?s).*torchcodec")
    from pyannote.audio import Pipeline
    return Pipeline.from_pretrained(PYANNOTE_DIR)


def pyannote_turns(path):
    """Tury mowcow z pyannote, zapamietane na dysku.
    Zwraca {"exclusive": [[start, end, mowca]], "full": [...], "sec": czas}.
    exclusive: bez nakladania (do przypisania slow), full: z nakladajaca sie mowa."""
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{path.stem}.{file_key(path)}.pyannote.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))

    import time
    import torch
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
    start = time.time()
    with _pyannote_lock:
        result = _load_pyannote()({"waveform": waveform, "sample_rate": sr})

    def turns(annotation):
        return [[round(t.start, 3), round(t.end, 3), spk]
                for t, _, spk in annotation.itertracks(yield_label=True)]

    data = {"exclusive": turns(result.exclusive_speaker_diarization),
            "full": turns(result.speaker_diarization), "sec": round(time.time() - start, 1)}
    out.write_text(json.dumps(data), encoding="utf-8")
    return data


def nemotron_python():
    for p in (NEMOTRON_VENV / "Scripts" / "python.exe", NEMOTRON_VENV / "bin" / "python"):
        if p.exists():
            return p
    return None


def nemotron_available():
    return (NEMOTRON_DIR / "config.json").exists() and nemotron_python() is not None


def nemotron_threshold():
    """Prog aktywnosci mowcy: z konfiguracji lub z pliku konfiguracyjnego modelu (nie dobierany pod dane)."""
    if NEMOTRON_THRESHOLD is not None:
        return float(NEMOTRON_THRESHOLD)
    try:
        cfg = json.loads((NEMOTRON_DIR / "config.json").read_text(encoding="utf-8"))
        return float(cfg["streaming_config"]["prediction_score_threshold"])
    except (OSError, KeyError, ValueError):
        return 0.25


def nemotron_turns(path):
    """Tury z Nemotron-3-Diarization (osobny proces w .venv-nemotron), zapamietane na dysku."""
    CACHE.mkdir(exist_ok=True)
    th = nemotron_threshold()
    out = CACHE / f"{path.stem}.{file_key(path)}.nemotron-t{th:g}.json"
    if not out.exists():
        script = ROOT / "src" / "diar_nemotron.py"
        r = subprocess.run([str(nemotron_python()), str(script), str(path), str(out), str(NEMOTRON_DIR),
                            str(th)], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"Nemotron nie zadzialal: {(r.stderr or r.stdout)[-500:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def diarization(path):
    """Wybiera diaryzator wg DIARIZER. Zwraca tury z opisem modelu; bledy zapisuje jawnie.
    Gdy wybrany model zawiedzie, uzywa pyannote i odnotowuje to w "errors" (bez ukrywania)."""
    errors = []
    order = {"auto": ["nemotron", "pyannote"], "nemotron": ["nemotron", "pyannote"],
             "pyannote": ["pyannote"]}.get(DIARIZER, ["pyannote"])
    for name in order:
        try:
            if name == "nemotron":
                if not nemotron_available():
                    if DIARIZER == "nemotron":
                        errors.append("Nemotron niedostepny (brak modelu lub .venv-nemotron - uruchom run.bat albo strona.bat)")
                    continue
                d = nemotron_turns(path)
                return {"full": [tuple(t) for t in d["full"]], "model": d["model"], "sec": d.get("sec"),
                        "max_simultaneous_supported": 8, "params": {"threshold": d.get("threshold")},
                        "versions": {"transformers": d.get("transformers"), "torch": d.get("torch")},
                        "errors": errors}
            if name == "pyannote" and pyannote_available():
                d = pyannote_turns(path)
                from importlib.metadata import version
                return {"full": [tuple(t) for t in d["full"]], "model": "pyannote/speaker-diarization-community-1",
                        "sec": d.get("sec"), "max_simultaneous_supported": 2,
                        "params": {"clustering.threshold": 0.6, "Fa": 0.07, "Fb": 0.8},
                        "versions": {"pyannote.audio": version("pyannote.audio")}, "errors": errors}
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
    raise RuntimeError("Zaden diaryzator nie zadzialal: " + " | ".join(errors or ["brak modeli"]))


def assign_speakers(path, segments):
    """Zwraca liste (mowca, powod_niepewnosci) w kolejnosci segmentow; pusty powod = pewny."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError("Oczekiwany WAV 16 kHz")
    if not segments:
        return []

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
        return [("S1", "bardzo krotki fragment" if short[0] else "")]

    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=SPEAKER_THRESHOLD,
                                 metric="cosine", linkage="average")
    embs = np.array(embs)
    labels = cl.fit_predict(embs)
    durations = np.array([s["end"] - s["start"] for s in segments])
    labels, moved = merge_small(embs, labels, durations)
    names = {}
    for lab in labels:
        names.setdefault(lab, f"S{len(names) + 1}")
    reasons = ["; ".join(r for r, on in (("bardzo krotki fragment", sh),
                                         ("niepewny mowca (mala grupa glosu)", mv)) if on)
               for sh, mv in zip(short, moved)]
    return [(names[lab], r) for lab, r in zip(labels, reasons)]
