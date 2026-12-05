"""Nowy algorytm rozdzielania i przypisywania wypowiedzi (v2).

1. pyannote: kto mowi kiedy, w tym fragmenty z kilkoma glosami naraz.
2. ECAPA: profil glosu kazdej osoby z fragmentow, gdzie mowi sama.
3. SepFormer: fragmenty z dwoma glosami rozdzielane na dwie sciezki; ECAPA przypisuje
   sciezki do profili. Fragmenty z 3+ glosami naraz sa oznaczane jako nierozwiazane.
4. ASR kazdego fragmentu / sciezki + wyrownanie slow (wav2vec2) -> czas kazdego slowa.
5. Slowa na wspolnej osi czasu z mowca; rownoczesne wypowiedzi zachowane, niepewne oznaczone.
Wszystko gotowymi modelami, bez treningu."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

import align
import asr
import diarize
import separate
from config import ASR_PARALLEL, CACHE, PIPELINE_VERSION, file_key

SR = 16000
FPS = 100            # ramki 10 ms przy wyznaczaniu fragmentow
MIN_OVERLAP = 0.3    # krotsze nakladanie traktujemy jak mowe jednej osoby
MERGE_GAP = 0.5      # laczenie fragmentow tej samej osoby / pary
PAD = 0.5            # kontekst dla ASR wokol fragmentu (s)
SEP_PAD = 1.0        # kontekst dla separacji (s)
UTT_GAP = 1.0        # przerwa rozpoczynajaca nowa wypowiedz
MIN_MARGIN = 0.10    # minimalna roznica podobienstwa ECAPA przy przypisaniu sciezek
MIN_ALIGN = 0.30     # ponizej: slowo niepewne (mozliwa halucynacja ASR)
PROFILE_CHUNK = 3.0


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError("Oczekiwany WAV 16 kHz")
    return audio.mean(axis=1)


# ---------- 1. fragmenty wedlug liczby aktywnych mowcow ----------

def make_units(turns, duration):
    speakers = sorted({t[2] for t in turns})
    n = int(np.ceil(duration * FPS))
    act = np.zeros((len(speakers), n), bool)
    for a, b, s in turns:
        act[speakers.index(s), int(a * FPS):int(np.ceil(b * FPS))] = True
    units = []
    for f in range(n):
        key = tuple(speakers[i] for i in np.flatnonzero(act[:, f]))
        if units and units[-1]["speakers"] == key and units[-1]["end"] == f:
            units[-1]["end"] = f + 1
        else:
            units.append({"speakers": key, "start": f, "end": f + 1})
    units = [u for u in units if u["speakers"]]
    # bardzo krotkie nakladanie -> mowa osoby, ktora mowila wczesniej (lub dluzej)
    for i, u in enumerate(units):
        if len(u["speakers"]) > 1 and (u["end"] - u["start"]) / FPS < MIN_OVERLAP:
            prev = units[i - 1]["speakers"] if i else ()
            keep = [s for s in u["speakers"] if s in prev]
            u["speakers"] = (keep[0] if keep else u["speakers"][0],)
    merged = []
    for u in units:
        last = merged[-1] if merged else None
        if last and last["speakers"] == u["speakers"] and (u["start"] - last["end"]) / FPS <= MERGE_GAP:
            last["end"] = u["end"]
        else:
            merged.append(dict(u))
    for u in merged:
        u["start"], u["end"] = u["start"] / FPS, min(u["end"] / FPS, duration)
        u["kind"] = {1: "solo", 2: "pair"}.get(len(u["speakers"]), "unresolved")
    return merged


# ---------- 2. profile glosu ----------

def build_profiles(audio, units):
    parts = {}
    for u in units:
        if u["kind"] != "solo":
            continue
        t = u["start"]
        while u["end"] - t >= 0.5:
            e = min(t + PROFILE_CHUNK, u["end"])
            if u["end"] - e < 0.5:
                e = u["end"]
            parts.setdefault(u["speakers"][0], []).append(
                (diarize.embed(audio[int(t * SR):int(e * SR)]), e - t))
            t = e
    profiles = {}
    for spk, items in parts.items():
        v = sum(e * w for e, w in items)
        profiles[spk] = {"vec": v / (np.linalg.norm(v) + 1e-9), "sec": sum(w for _, w in items)}
    return profiles


# ---------- 3. separacja i przypisanie sciezek ----------

def assign_tracks(embs, pair, profiles):
    """Zwraca (mowcy dla sciezek 0 i 1, margines pewnosci lub None, powod)."""
    have = [s for s in pair if s in profiles]
    sim = np.array([[float(e @ profiles[s]["vec"]) if s in profiles else np.nan for s in pair] for e in embs])
    if len(have) == 2:
        straight, swapped = sim[0, 0] + sim[1, 1], sim[0, 1] + sim[1, 0]
        order = list(pair) if straight >= swapped else [pair[1], pair[0]]
        margin = abs(straight - swapped) / 2
        return order, margin, "" if margin >= MIN_MARGIN else "slabo rozroznialne glosy po separacji"
    if len(have) == 1:
        j = pair.index(have[0])
        best = int(np.argmax(sim[:, j]))
        order = [None, None]
        order[best], order[1 - best] = have[0], [s for s in pair if s != have[0]][0]
        return order, abs(sim[0, j] - sim[1, j]), "jedna osoba bez profilu glosu"
    return list(pair), None, "brak profili glosu obu osob"


def separate_units(audio, units, profiles):
    duration = len(audio) / SR
    jobs = []
    for u in units:
        if u["kind"] != "pair":
            continue
        a, b = max(0.0, u["start"] - SEP_PAD), min(duration, u["end"] + SEP_PAD)
        try:
            tracks = separate.separate(audio[int(a * SR):int(b * SR)])
        except Exception as e:  # brak modelu separacji: fragment nierozwiazany
            u["kind"], u["note"] = "unresolved", f"separacja niedostepna ({type(e).__name__})"
            continue
        c0, c1 = int((u["start"] - a) * SR), int((u["end"] - a) * SR)
        embs = [diarize.embed(t[c0:c1]) for t in tracks]
        order, margin, reason = assign_tracks(embs, u["speakers"], profiles)
        u["margin"] = None if margin is None else round(margin, 3)
        for k, (track, spk) in enumerate(zip(tracks, order)):
            jobs.append({"audio": track, "offset": a, "core": (u["start"], u["end"]), "speaker": spk,
                         "source": "separated", "reason": reason, "unit": u, "track": k})
    return jobs


# ---------- 4. ASR + wyrownanie ----------

def mixture_jobs(audio, units):
    duration = len(audio) / SR
    jobs = []
    for u in units:
        if u["kind"] == "pair":
            continue
        a, b = max(0.0, u["start"] - PAD), min(duration, u["end"] + PAD)
        unresolved = u["kind"] == "unresolved"
        reason = u.get("note") or (f"nierozwiazane: {len(u['speakers'])} osoby naraz" if unresolved else "")
        jobs.append({"audio": audio[int(a * SR):int(b * SR)], "offset": a, "core": (u["start"], u["end"]),
                     "speaker": "?" if unresolved else u["speakers"][0],
                     "source": "unresolved" if unresolved else "solo", "reason": reason, "unit": u, "track": 0})
    return jobs


def run_job(job, fkey):
    desc = f"{fkey}|{PIPELINE_VERSION}|{job['core'][0]:.2f}|{job['core'][1]:.2f}|{job['source']}|{job['track']}"
    res = asr.transcribe_audio(job["audio"], SR, hashlib.sha256(desc.encode()).hexdigest()[:16])
    tokens = [t for s in res.get("segments", []) or [{"text": res.get("text", "")}] for t in s["text"].split()]
    times = align.align(job["audio"], tokens)
    words = []
    for tok, (s, e, score) in zip(tokens, times):
        s, e = s + job["offset"], e + job["offset"]
        mid = (s + e) / 2
        if not job["core"][0] <= mid < job["core"][1]:
            continue  # slowo z kontekstu - nalezy do sasiedniego fragmentu
        reasons = [job["reason"]] if job["reason"] else []
        if score is not None and score < MIN_ALIGN:
            reasons.append("slabe dopasowanie slowa do nagrania")
        if score is None:
            reasons.append("czas slowa szacowany")
        words.append({"text": tok, "start": round(s, 2), "end": round(e, 2), "speaker": job["speaker"],
                      "source": job["source"], "score": None if score is None else round(score, 2),
                      "reasons": reasons})
    return words


# ---------- 5. wspolna os czasu ----------

STRONG = ("nierozwiazane", "slabo rozroznialne", "bez profilu", "brak profili", "slabe dopasowanie")


def utterances(words):
    by_speaker = {}
    for w in sorted(words, key=lambda w: w["start"]):
        by_speaker.setdefault(w["speaker"], []).append(w)
    utts = []
    for spk, ws in by_speaker.items():
        cur = None
        for w in ws:
            if cur and w["start"] - cur["end"] <= UTT_GAP:
                cur["words"].append(w)
                cur["end"] = max(cur["end"], w["end"])
            else:
                cur = {"speaker": spk, "start": w["start"], "end": w["end"], "words": [w]}
                utts.append(cur)
    utts.sort(key=lambda u: (u["start"], u["speaker"]))
    for u in utts:
        others = [v["speaker"] for v in utts if v is not u and v["speaker"] != u["speaker"]
                  and min(u["end"], v["end"]) - max(u["start"], v["start"]) > 0.2]
        reasons = {}
        for w in u["words"]:
            for r in w["reasons"]:
                reasons[r] = reasons.get(r, 0) + 1
        n = len(u["words"])
        flagged = [r for r, c in reasons.items() if any(k in r for k in STRONG) and (c >= n / 2 or "nierozwiazane" in r)]
        if u["end"] - u["start"] < 0.5 and n <= 2:
            flagged.append("bardzo krotki fragment")
        u.update(text=" ".join(w["text"] for w in u["words"]), start=round(u["start"], 2),
                 end=round(u["end"], 2), overlap_with=sorted(set(others)),
                 separated=any(w["source"] == "separated" for w in u["words"]),
                 uncertain=bool(flagged), reason="; ".join(flagged))
    return utts


def rename(utts, turns, profiles):
    names = {}
    for spk in [t[2] for t in sorted(turns)] + [u["speaker"] for u in utts]:
        if spk != "?":
            names.setdefault(spk, f"S{len(names) + 1}")
    names["?"] = "?"
    for u in utts:
        u["speaker"] = names[u["speaker"]]
        u["overlap_with"] = [names[s] for s in u["overlap_with"]]
        for w in u["words"]:
            w["speaker"] = names[w["speaker"]]
    return names


def process_v2(path):
    fkey = file_key(path)
    out = CACHE / f"{path.stem}.{fkey}.{PIPELINE_VERSION}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))

    t0 = time.time()
    audio = load_audio(path)
    duration = len(audio) / SR
    timing = {}

    turns = diarize.pyannote_turns(path)
    full = [tuple(t) for t in turns["full"]]
    timing["mowcy_pyannote"] = turns.get("sec")
    units = make_units(full, duration)

    t = time.time()
    profiles = build_profiles(audio, units)
    timing["profile_ecapa"] = round(time.time() - t, 1)

    t = time.time()
    jobs = separate_units(audio, units, profiles)
    timing["separacja"] = round(time.time() - t, 1)
    jobs += mixture_jobs(audio, units)

    t = time.time()
    with ThreadPoolExecutor(ASR_PARALLEL) as pool:
        words = [w for ws in pool.map(lambda j: run_job(j, fkey), jobs) for w in ws]
    timing["asr_i_wyrownanie"] = round(time.time() - t, 1)

    utts = utterances(words)
    names = rename(utts, full, profiles)
    talk = {}
    for a, b, s in full:
        talk[names[s]] = talk.get(names[s], 0) + b - a
    speakers = []
    for spk, name in names.items():
        if spk == "?":
            continue
        own = [u for u in utts if u["speaker"] == name]
        speakers.append({"speaker": name, "talk_sec": round(talk.get(name, 0), 1),
                         "utterances": len(own), "words": sum(len(u["words"]) for u in own),
                         "profile_sec": round(profiles.get(spk, {}).get("sec", 0), 1)})
    kinds = {}
    for u in units:
        kinds[u["kind"]] = round(kinds.get(u["kind"], 0) + u["end"] - u["start"], 1)
    result = {"segments": utts, "speakers": speakers, "duration": duration, "diarizer": "pyannote",
              "mode": "v2: separacja + wyrownanie", "unit_seconds": kinds,
              "units": [{k: (list(v) if k == "speakers" else v) for k, v in u.items()} for u in units],
              "asr_requests": len(jobs), "timing": timing,
              "asr_sec": timing["asr_i_wyrownanie"], "diarization_sec": turns.get("sec"),
              "total_sec": round(time.time() - t0, 1)}
    out.write_text(json.dumps(result, ensure_ascii=False, default=float), encoding="utf-8")
    return result
