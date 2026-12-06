"""Wyrownanie slow do nagrania (forced alignment) gotowym modelem wav2vec2 (angielski).
Gdy model niedostepny lub slowo nie da sie wyrownac - czas szacowany z dlugosci slow."""
import re
import threading
from functools import lru_cache

from config import ALIGN_DIR

_lock = threading.Lock()
SR = 16000


_failed = []


def _model():
    """Model albo wyjatek - nieudane ladowanie zapamietane (bez ponawiania pobierania)."""
    if _failed:
        raise RuntimeError(f"model wyrownania niedostepny: {_failed[0]}")
    try:
        return _load()
    except Exception as e:
        _failed.append(f"{type(e).__name__}: {e}"[:200])
        raise


@lru_cache(maxsize=1)
def _load():
    import torchaudio
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    model = bundle.get_model(dl_kwargs={"model_dir": str(ALIGN_DIR)}).eval()
    return model, {c: i for i, c in enumerate(bundle.get_labels())}


def estimate(words, start, end):
    """Czas slow proporcjonalnie do liczby liter (zapasowo)."""
    weights = [len(w) + 1 for w in words]
    step = (end - start) / max(sum(weights), 1)
    out, t = [], start
    for w in weights:
        out.append((t, t + w * step, None))
        t += w * step
    return out


def align(audio, words):
    """Zwraca [(start, end, pewnosc 0-1 lub None)] dla kazdego slowa, czasy wzgledem audio."""
    if not words:
        return []
    duration = len(audio) / SR
    try:
        import torch
        import torchaudio.functional as F
        with _lock:
            model, vocab = _model()
            with torch.inference_mode():
                emission, _ = model(torch.from_numpy(audio).unsqueeze(0))
        clean = ["".join(c for c in re.sub(r"[^A-Z']", "", w.upper()) if c in vocab) for w in words]
        idx = [i for i, c in enumerate(clean) if c]
        tokens = [vocab[c] for i in idx for c in clean[i]]
        frames = emission.shape[1]
        repeats = sum(a == b for a, b in zip(tokens, tokens[1:]))
        if not tokens or frames < len(tokens) + repeats:
            return estimate(words, 0.0, duration)
        log_probs = torch.log_softmax(emission, dim=-1)
        ali, scores = F.forced_align(log_probs, torch.tensor([tokens], dtype=torch.int32), blank=0)
        spans = F.merge_tokens(ali[0], scores[0].exp())
    except Exception:
        return estimate(words, 0.0, duration)

    sec = duration / frames
    result = [None] * len(words)
    pos = 0
    for i in idx:
        n = len(clean[i])
        part = spans[pos:pos + n]
        pos += n
        score = sum(s.score * (s.end - s.start) for s in part) / max(sum(s.end - s.start for s in part), 1)
        result[i] = (part[0].start * sec, part[-1].end * sec, float(score))
    # slowa bez liter (np. "12.50") - czas miedzy sasiadami
    for i, r in enumerate(result):
        if r is None:
            prev = next((result[j][1] for j in range(i - 1, -1, -1) if result[j]), 0.0)
            nxt = next((result[j][0] for j in range(i + 1, len(words)) if result[j]), duration)
            result[i] = (prev, max(prev, nxt), None)
    return result
