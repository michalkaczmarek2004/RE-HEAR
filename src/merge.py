"""Laczy transkrypcje ASR z mowcami. Z pyannote kazde slowo trafia do osoby,
ktora mowi w tej chwili, wiec jeden segment ASR moze zostac podzielony miedzy mowcow."""
import time

import soundfile as sf

from asr import transcribe
from diarize import assign_speakers, pyannote_available, pyannote_turns

MAX_GAP = 1.0     # przerwa (s), po ktorej zaczyna sie nowa wypowiedz tego samego mowcy
MIN_PIECE = 0.8   # krotsze wypowiedzi sa oznaczane jako niepewne


def asr_segments(res, duration):
    segs = []
    for s in res.get("segments", []):
        start, end = max(0.0, s["start"]), min(duration, s["end"])
        if end > start and s["text"].strip():
            segs.append({"start": start, "end": end, "text": s["text"].strip()})
    return segs


def estimate_words(segs):
    """Czas kazdego slowa szacowany proporcjonalnie do dlugosci (ASR daje tylko segmenty)."""
    words = []
    for i, s in enumerate(segs):
        tokens = s["text"].split()
        weights = [len(t) + 1 for t in tokens]
        step = (s["end"] - s["start"]) / sum(weights)
        t = s["start"]
        for tok, w in zip(tokens, weights):
            words.append({"text": tok, "start": t, "end": t + w * step, "seg": i})
            t += w * step
    return words


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def split_by_turns(segs, turns):
    exclusive, full = turns["exclusive"], turns["full"]
    if not exclusive:
        return [dict(s, speaker="?", uncertain=True, reason="brak wykrytej mowy") for s in segs]

    pieces = []
    for w in estimate_words(segs):
        mid = (w["start"] + w["end"]) / 2
        turn = next((t for t in exclusive if t[0] <= mid < t[1]), None)
        guessed = turn is None
        if guessed:  # slowo poza wykryta mowa: najblizsza tura
            turn = min(exclusive, key=lambda t: min(abs(t[0] - mid), abs(t[1] - mid)))
        last = pieces[-1] if pieces else None
        # nowa wypowiedz: inny mowca, nowy segment ASR (zdanie) albo dluga przerwa
        if (last and last["speaker"] == turn[2] and last["seg"] == w["seg"]
                and w["start"] - last["end"] <= MAX_GAP):
            last["words"].append(w["text"])
            last["end"] = w["end"]
            last["turn_end"] = turn[1]
            last["guessed"] += guessed
        else:
            pieces.append({"speaker": turn[2], "words": [w["text"]], "start": w["start"],
                           "end": w["end"], "turn_start": turn[0], "turn_end": turn[1],
                           "guessed": int(guessed), "seg": w["seg"]})

    out = []
    for p in pieces:
        # granice dociagniete do tury pyannote (dokladniejsze niz szacunek slow)
        start = max(p["start"], p["turn_start"]) if p["turn_start"] < p["end"] else p["start"]
        end = min(p["end"], p["turn_end"]) if p["turn_end"] > start else p["end"]
        length = max(end - start, 1e-3)
        others = sum(overlap(start, end, a, b) for a, b, spk in full if spk != p["speaker"])
        reasons = []
        if others > 0.3 * length:
            reasons.append("nakladajaca sie mowa")
        if p["guessed"] > len(p["words"]) / 2:
            reasons.append("brak wykrytej mowy w tym miejscu")
        if length < MIN_PIECE:
            reasons.append("bardzo krotki fragment")
        out.append({"start": round(start, 2), "end": round(end, 2), "speaker": p["speaker"],
                    "text": " ".join(p["words"]), "uncertain": bool(reasons),
                    "reason": "; ".join(reasons)})
    return out


def rename(segments, turns):
    """S1, S2... w kolejnosci pierwszej wypowiedzi; mowcy bez rozpoznanego tekstu tez sa liczeni."""
    order = sorted(turns, key=lambda t: t[0])
    names = {}
    for spk in [t[2] for t in order] + [s["speaker"] for s in segments]:
        names.setdefault(spk, f"S{len(names) + 1}")
    for s in segments:
        s["speaker"] = names[s["speaker"]]
    return names


def speaker_summary(segments, turns, names):
    talk = {}
    for a, b, spk in turns:
        talk[names[spk]] = talk.get(names[spk], 0) + b - a
    summary = []
    for name in names.values():
        own = [s for s in segments if s["speaker"] == name]
        summary.append({"speaker": name, "talk_sec": round(talk.get(name, 0), 1),
                        "utterances": len(own), "words": sum(len(s["text"].split()) for s in own)})
    return summary


def process(path):
    """Nowy algorytm (pipeline.py), a gdy sie nie uda - prostszy podzial calego nagrania."""
    from diarize import nemotron_available
    if pyannote_available() or nemotron_available():
        try:
            from pipeline import process_v2
            return process_v2(path)
        except Exception as e:  # np. API ASR lub model niedostepny
            res = process_simple(path)
            res["mode"] = f"prosty (nowy algorytm nieudany: {type(e).__name__}: {e})"
            return res
    return process_simple(path)


def process_simple(path):
    t0 = time.time()
    res = transcribe(path)
    duration = sf.info(str(path)).duration
    segs = asr_segments(res, duration)

    if pyannote_available():
        turns = pyannote_turns(path)
        segments = split_by_turns(segs, turns)
        names = rename(segments, turns["full"])
        speakers = speaker_summary(segments, turns["full"], names)
        diarizer, diar_sec = "pyannote", turns.get("sec")
    else:
        t1 = time.time()
        segments = [dict(s, start=round(s["start"], 2), end=round(s["end"], 2)) for s in segs]
        for seg, (speaker, reason) in zip(segments, assign_speakers(path, segments)):
            seg.update(speaker=speaker, uncertain=bool(reason), reason=reason)
        spans = [[s["start"], s["end"], s["speaker"]] for s in segments]
        names = {s: s for s in dict.fromkeys(s["speaker"] for s in segments)}
        speakers = speaker_summary(segments, spans, names)
        diarizer, diar_sec = "ECAPA", round(time.time() - t1, 1)

    return {"segments": segments, "speakers": speakers, "duration": duration,
            "diarizer": diarizer, "mode": "prosty", "asr_sec": res.get("processing_sec"),
            "diarization_sec": diar_sec, "total_sec": round(time.time() - t0, 1)}
