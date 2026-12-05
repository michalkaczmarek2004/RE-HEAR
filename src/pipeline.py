"""Rozdzielanie i przypisywanie wypowiedzi (v2.3).

1. Diaryzacja (Nemotron-3-Diarization lub pyannote Community-1): kto mowi kiedy, z nakladaniem.
2. ECAPA: profile glosu z fragmentow, w ktorych mowi tylko jedna osoba.
3. Separacja: 2 glosy naraz - SepFormer WHAMR (16 kHz), 3 glosy - SepFormer WSJ0-3Mix (8 kHz).
   4+ glosow naraz albo brak modelu: fragment "nierozwiazany" (jawnie oznaczony).
   Sciezki przypisywane do profili ECAPA (wszystkie permutacje); za malo dowodow -> "?".
4. ASR kazdego fragmentu / sciezki + wyrownanie slow (wav2vec2). Czasy wzgledem calego nagrania;
   slowa z kontekstu wycinka trafiaja do sasiedniego fragmentu (bez duplikatow).
5. Osobne nieustalone strumienie. Przeciek usuwany tylko z dowodem podobienstwa sygnalow;
   podejrzenia oparte tylko na tekscie/glosnosci sa oznaczane jako niepewne.
Gotowe modele, bez treningu. Ground truth nie jest tu uzywany."""
import hashlib
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import soundfile as sf
from rapidfuzz import fuzz

import align
import asr
import diarize
import separate
from profile_recovery import recover_profiles
from config import (ASR_CACHE_TAG, ASR_PARALLEL, ASR_URL, CACHE, DENOISE, LEAK_LEVEL, MIN_MARGIN,
                    PIPELINE_VERSION, HIGHPASS_HZ, MIN_VOICE_SIM, file_key, pipeline_signature,
                    EXPERIMENTAL_ROUTING)

SR = 16000
FPS = 100            # ramki 10 ms przy wyznaczaniu fragmentow
MIN_OVERLAP = 0.3    # krotsze nakladanie tez zachowane; oznaczenie diagnostyczne
MERGE_GAP = 0.5      # laczenie fragmentow tej samej osoby / grupy
PAD = 0.5            # kontekst dla ASR wokol fragmentu (s)
SEP_PAD = 1.0        # kontekst dla separacji (s)
UTT_GAP = 1.0        # przerwa rozpoczynajaca nowa wypowiedz
MIN_ALIGN = 0.30     # ponizej: slowo niepewne (slabe dopasowanie do nagrania)
PROFILE_CHUNK = 3.0
HALLUCINATIONS = {"thank you", "thanks", "thank", "you", "bye", "thank you for watching",
                  "thanks for watching", "thank you very much"}
UNKNOWN = "?"


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError("Oczekiwany WAV 16 kHz")
    return audio.mean(axis=1)


def norm(text):
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c in " '").split())


def denoise(audio):
    """Lagodne odszumianie (eksperymentalne, domyslnie wylaczone): bramkowanie widmowe noisereduce."""
    import noisereduce as nr
    return nr.reduce_noise(y=audio, sr=SR, stationary=False, prop_decrease=0.6).astype(np.float32)


def prepare_audio(audio):
    """Optional rumble filter; originals are never overwritten."""
    if not HIGHPASS_HZ:
        return audio
    if not 0 < HIGHPASS_HZ < SR / 2:
        raise ValueError("REHEAR_HIGHPASS_HZ musi byc w zakresie (0, 8000)")
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, HIGHPASS_HZ, fs=SR, btype="highpass", output="sos"), audio).astype(np.float32)


# ---------- 1. fragmenty wedlug liczby rownoczesnych glosow ----------

def make_units(turns, duration, legacy=False):
    speakers = sorted({t[2] for t in turns})
    n = int(np.ceil(duration * FPS))
    act = np.zeros((len(speakers), n), bool)
    for a, b, s in turns:
        act[speakers.index(s), max(0, int(a * FPS)):max(0, min(n, int(np.ceil(b * FPS))))] = True
    units = []
    for f in range(n):
        key = tuple(speakers[i] for i in np.flatnonzero(act[:, f]))
        if units and units[-1]["speakers"] == key and units[-1]["end"] == f:
            units[-1]["end"] = f + 1
        else:
            units.append({"speakers": key, "start": f, "end": f + 1})
    units = [u for u in units if u["speakers"]]
    for i, u in enumerate(units):
        if len(u["speakers"]) > 1 and (u["end"] - u["start"]) / FPS < MIN_OVERLAP:
            u["short_overlap_with"] = list(u["speakers"])
            if legacy:
                prev = units[i - 1]["speakers"] if i else ()
                keep = [s for s in u["speakers"] if s in prev] or [u["speakers"][0]]
                u["short_overlap_with"] = [s for s in u["speakers"] if s != keep[0]]
                u["speakers"] = (keep[0],)
    merged = []
    for u in units:
        last = merged[-1] if merged else None
        if last and last["speakers"] == u["speakers"] and (u["start"] - last["end"]) / FPS <= MERGE_GAP:
            last["end"] = u["end"]
            last.setdefault("short_overlap_with", []).extend(u.get("short_overlap_with", []))
        else:
            merged.append(dict(u))
    for u in merged:
        u["start"], u["end"] = u["start"] / FPS, min(u["end"] / FPS, duration)
        u["voices"] = len(u["speakers"])
        if u["voices"] == 1:
            u["kind"] = "solo"
        elif u["voices"] <= 3 and u["end"] - u["start"] < MIN_OVERLAP:
            u["kind"] = "short_overlap"
        elif separate.info(u["voices"]):
            u["kind"] = "sep"
        else:
            u["kind"] = "unresolved"
            u["note"] = f"nierozwiazane: {u['voices']} glosy naraz (brak modelu separacji dla tylu glosow)"
        u["short_overlap_with"] = sorted(set(u.get("short_overlap_with", [])))
    return merged


def processing_units(units):
    """Keep exact activity separately; don't send phoneme-size clips to a separator.

    ASR gets surrounding speech. Words located inside these short overlaps remain
    unidentified, rather than silently attributed to the dominant speaker.
    """
    out = []
    for original in units:
        u = dict(original)
        if u["kind"] == "short_overlap":
            previous = out[-1]["speakers"] if out else ()
            candidates = [s for s in u["speakers"] if s in previous] or list(u["speakers"])
            u.update(kind="solo", speakers=(candidates[0],), voices=1)
        prev = out[-1] if out else None
        if (prev and prev["speakers"] == u["speakers"] and prev["kind"] == u["kind"]
                and u["start"] - prev["end"] <= MERGE_GAP):
            prev["end"] = u["end"]
        else:
            out.append(u)
    return out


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
        profiles[spk] = {"vec": v / (np.linalg.norm(v) + 1e-9), "sec": sum(w for _, w in items),
                         "source": "solo"}
    return profiles


# ---------- 3. separacja i przypisanie sciezek ----------

def assign_tracks(embs, speakers, profiles, min_margin=MIN_MARGIN, min_similarity=MIN_VOICE_SIM,
                  strict=True):
    """Dopasowanie sciezek do osob przez wszystkie permutacje (kolejnosc sciezek w kazdym
    wycinku jest dowolna). Zwraca (mowca lub "?" dla kazdej sciezki, margines, powody)."""
    n = len(embs)
    known = [s for s in speakers if s in profiles]
    reasons = [""] * n
    if not known:
        return [UNKNOWN] * n, None, ["nieustalony: brak czystego przykladu glosu tych osob"] * n
    sim = np.array([[float(e @ profiles[s]["vec"]) for s in known] for e in embs])
    scored = []
    for perm in itertools.permutations(range(n), min(n, len(known))):   # perm[j] = sciezka osoby j
        scored.append((sum(sim[perm[j], j] for j in range(len(perm))), perm))
    scored.sort(key=lambda x: -x[0])
    best = scored[0][1]
    margin = (scored[0][0] - scored[1][0]) / len(best) if len(scored) > 1 else None
    out = [UNKNOWN] * n
    for j, i in enumerate(best):
        out[i] = known[j]
    missing = [s for s in speakers if s not in profiles]
    for i in range(n):
        if out[i] == UNKNOWN:
            cand = f" (kandydat: {missing[0]})" if len(missing) == 1 else ""
            reasons[i] = "nieustalony: brak czystego przykladu glosu" + cand
        elif ((scored[0][0] - max((score for score, perm in scored
                                  if perm[known.index(out[i])] != i), default=-float("inf"))) < min_margin
              if strict else margin is not None and margin < min_margin):
            # An ambiguous B/C pair must not discard a clearly identified A.
            reasons[i] = f"nieustalony: glosy po separacji slabo rozroznialne (kandydat: {out[i]})"
            out[i] = UNKNOWN
        elif strict and float(embs[i] @ profiles[out[i]]["vec"]) < min_similarity:
            reasons[i] = f"nieustalony: niskie podobienstwo do profilu (kandydat: {out[i]})"
            out[i] = UNKNOWN
        elif profiles[out[i]].get("source") == "separated_consensus":
            reasons[i] = "profil z separacji: przypisanie wstepne, wymaga odsluchu"
        elif float(embs[i] @ profiles[out[i]]["vec"]) < 0.45:
            reasons[i] = "slabe podobienstwo do profilu: przypisanie wstepne, wymaga odsluchu"
    return out, margin, reasons


def context_bounds(u, units, duration, pad):
    """Limit simultaneous voices in padding to the separator's capacity.

    A different solo speaker in context is not another simultaneous source;
    alignment and core filtering remove their words from this job's output.
    """
    a, b = max(0.0, u["start"] - pad), min(duration, u["end"] + pad)
    for other in units:
        if len(other["speakers"]) <= len(u["speakers"]):
            continue
        if other["end"] <= u["start"]:
            a = max(a, other["end"])
        elif other["start"] >= u["end"]:
            b = min(b, other["start"])
    return a, b


def separate_units(audio, units, profiles, log):
    duration = len(audio) / SR
    jobs = []
    records = []
    for u in units:
        if u["kind"] != "sep":
            continue
        a, b = (context_bounds(u, units, duration, SEP_PAD) if EXPERIMENTAL_ROUTING else
                (max(0.0, u["start"] - SEP_PAD), min(duration, u["end"] + SEP_PAD)))
        piece = audio[int(a * SR):int(b * SR)]
        if DENOISE == "mix":
            piece = denoise(piece)
        try:
            tracks, _ = separate.separate(piece, u["voices"])
        except Exception as e:
            u["kind"], u["note"] = "unresolved", f"separacja nieudana: {e}"[:300]
            log["separation"]["errors"].append(u["note"])
            continue
        if DENOISE == "tracks":
            tracks = np.stack([denoise(t) for t in tracks])
        c0, c1 = int((u["start"] - a) * SR), int((u["end"] - a) * SR)
        core = tracks[:, c0:c1]
        rms = np.sqrt(np.mean(core ** 2, axis=1)) + 1e-9
        levels = (rms / rms.max()).round(3)
        # A few phonemes cannot provide a reliable speaker embedding.
        embs = [diarize.embed(t) if not EXPERIMENTAL_ROUTING or len(t) >= SR * 0.5
                else np.zeros(192) for t in core]
        order, margin, reasons = assign_tracks(embs, u["speakers"], profiles, strict=EXPERIMENTAL_ROUTING)
        records.append(dict(u, embs=embs, assigned=order, levels=levels, jobs=[]))
        u["margin"] = None if margin is None else round(margin, 3)
        u["levels"] = levels.tolist()
        u["assigned"] = order
        source = "separated" if u["voices"] == 2 else f"separated{u['voices']}"
        for k, (track, spk) in enumerate(zip(tracks, order)):
            job = {"audio": track, "offset": a, "core": (u["start"], u["end"]), "speaker": spk,
                         "source": source, "reason": reasons[k], "unit": u, "track": k,
                         "level": float(levels[k]), "peer_audio": tracks}
            jobs.append(job)
            records[-1]["jobs"].append(job)
        log["separation"]["units"][u["voices"]] = log["separation"]["units"].get(u["voices"], 0) + 1
    # One conservative pass from original solo profiles, no recursive bootstrapping.
    recovered = recover_profiles(records, profiles) if EXPERIMENTAL_ROUTING else {}
    profiles.update(recovered)
    for r in records:
        if not any(s in recovered for s in r["speakers"]):
            continue
        order, margin, reasons = assign_tracks(r["embs"], r["speakers"], profiles)
        for i, job in enumerate(r["jobs"]):
            job.update(speaker=order[i], reason=reasons[i])
            job["unit"].update(assigned=order, margin=None if margin is None else round(margin, 3))
    return jobs


# ---------- 4. ASR + wyrownanie ----------

def mixture_jobs(audio, units):
    duration = len(audio) / SR
    jobs = []
    for u in units:
        if u["kind"] == "sep":
            continue
        a, b = (context_bounds(u, units, duration, PAD) if EXPERIMENTAL_ROUTING else
                (max(0.0, u["start"] - PAD), min(duration, u["end"] + PAD)))
        piece = audio[int(a * SR):int(b * SR)]
        if DENOISE != "none":
            piece = denoise(piece)
        unresolved = u["kind"] == "unresolved"
        reason = u.get("note", "") if unresolved else ""
        jobs.append({"audio": piece, "offset": a, "core": (u["start"], u["end"]),
                     "speaker": UNKNOWN if unresolved else u["speakers"][0],
                     "source": "unresolved" if unresolved else "solo", "reason": reason, "unit": u,
                     "track": 0, "level": 1.0})
    return jobs


def job_key(job, fkey):
    desc = f"{fkey}|{ASR_CACHE_TAG}|{job['core'][0]:.2f}|{job['core'][1]:.2f}|{job['source']}|{job['track']}"
    if DENOISE != "none":
        desc += f"|denoise={DENOISE}"
    return hashlib.sha256(desc.encode()).hexdigest()[:16]


def run_job(job, fkey):
    res = asr.transcribe_audio(job["audio"], SR, job_key(job, fkey))
    tokens = [t for s in res.get("segments", []) or [{"text": res.get("text", "")}] for t in s["text"].split()]
    times = align.align(job["audio"], tokens)
    words = []
    for tok, (s, e, score) in zip(tokens, times):
        s, e = s + job["offset"], e + job["offset"]
        mid = (s + e) / 2
        if not job["core"][0] <= mid < job["core"][1]:
            continue  # slowo z kontekstu wycinka - nalezy do sasiedniego fragmentu
        reasons = [job["reason"]] if job["reason"] else []
        speaker = job["speaker"]
        stream_id = f"{job['core'][0]:.3f}:{job['core'][1]:.3f}:{job['source']}:{job['track']}"
        for u in job.get("short_overlaps", []):
            if u["start"] <= mid < u["end"]:
                if EXPERIMENTAL_ROUTING:
                    speaker = UNKNOWN
                stream_id = f"short:{u['start']:.3f}:{u['end']:.3f}"
                reasons.append("nierozwiazane: krotkie nakladanie glosow, tekst z mieszaniny")
                break
        if score is not None and score < MIN_ALIGN:
            reasons.append("slabe dopasowanie slowa do nagrania")
        if score is None:
            reasons.append("szacowany czas slowa: brak wiarygodnego wyrownania")
        leakage = {}
        if "peer_audio" in job:
            a = max(0, int((s - job["offset"]) * SR))
            b = min(len(job["audio"]), int((e - job["offset"]) * SR))
            if b - a >= SR * .08:
                x = job["audio"][a:b].astype(np.float64)
                x -= x.mean()
                for k, peer in enumerate(job["peer_audio"]):
                    if k == job["track"]:
                        continue
                    y = peer[a:b].astype(np.float64)
                    y -= y.mean()
                    leakage[k] = round(float(abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 3)
        words.append({"text": tok, "start": round(s, 2), "end": round(e, 2), "speaker": speaker,
                      "source": job["source"], "score": None if score is None else round(score, 2),
                      "timing": "szacowany" if score is None else "wyrownany",
                      "level": job["level"], "track": job["track"],
                      "stream_id": stream_id, "leakage_correlation": leakage,
                      "unit": (job["core"][0], job["core"][1]), "reasons": reasons})
    return words


# ---------- 5. czyszczenie: przeciek i halucynacje (z zapisem, co usunieto) ----------

def clean_separated(words, dropped, conservative=True):
    """Text similarity and volume alone do not prove leakage. Flag, don't erase speech."""
    keep = []
    by_unit = {}
    for w in words:
        if w["source"].startswith("separated"):
            by_unit.setdefault(w["unit"], []).append(w)
        else:
            keep.append(w)
    for unit_words in by_unit.values():
        tracks = {}
        for w in unit_words:
            tracks.setdefault(w["track"], []).append(w)
        removed = set()
        for t1, t2 in itertools.combinations(sorted(tracks), 2):
            for w1 in tracks[t1]:
                for w2 in tracks[t2]:
                    if id(w1) in removed or id(w2) in removed:
                        continue
                    ov = min(w1["end"], w2["end"]) - max(w1["start"], w2["start"])
                    short = min(w1["end"] - w1["start"], w2["end"] - w2["start"]) or 0.01
                    if ov > 0.5 * short and fuzz.ratio(norm(w1["text"]), norm(w2["text"])) >= 80:
                        weak = w1 if w1["level"] < w2["level"] else w2
                        corr = min(w1.get("leakage_correlation", {}).get(t2, 0),
                                   w2.get("leakage_correlation", {}).get(t1, 0))
                        if corr >= .9 or not conservative:
                            removed.add(id(weak))
                            why = ("przeciek: zgodny tekst i korelacja sygnalow >= 0.9" if corr >= .9 else
                                   "podejrzenie przecieku: zgodny tekst w glosniejszej sciezce (heurystyka)")
                            dropped.append(dict(weak, why=why))
                            continue
                        reason = "mozliwy przeciek: podobne slowo w drugiej sciezce"
                        if reason not in weak["reasons"]:
                            weak["reasons"].append(reason)
        for t, ws in tracks.items():
            ws = [w for w in ws if id(w) not in removed]
            text = norm(" ".join(w["text"] for w in ws))
            quiet = ws and ws[0]["level"] < LEAK_LEVEL
            if ws and text in HALLUCINATIONS and (quiet or ws[0]["level"] < 0.6):
                if not conservative:
                    dropped.extend(dict(w, why="podejrzenie halucynacji na cichej sciezce (heurystyka)") for w in ws)
                    continue
                for w in ws:
                    w["reasons"].append("mozliwa halucynacja ASR na cichej sciezce")
            for w in ws:
                if quiet:
                    w["reasons"].append("cicha sciezka po separacji (mozliwy przeciek)")
                keep.append(w)
    return keep


# ---------- 6. wspolna os czasu ----------

STRONG = ("nierozwiazane", "nieustalony", "slabe dopasowanie", "cicha sciezka", "separacja nieudana",
          "szacowany czas", "profil z separacji", "mozliwy przeciek", "mozliwa halucynacja",
          "slabe podobienstwo")


def utterances(words):
    by_speaker = {}
    for index, w in enumerate(sorted(words, key=lambda w: w["start"])):
        stream = w.get("stream_id")
        if stream is None:
            stream = f"{w['unit']}:{w['track']}" if "unit" in w else f"legacy:{index}"
        key = (w["speaker"], stream if w["speaker"] == UNKNOWN else None)
        by_speaker.setdefault(key, []).append(w)
    utts = []
    for (spk, stream), ws in by_speaker.items():
        cur = None
        for w in ws:
            if cur and w["start"] - cur["end"] <= UTT_GAP:
                cur["words"].append(w)
                cur["end"] = max(cur["end"], w["end"])
            else:
                cur = {"speaker": spk, "stream_id": stream, "start": w["start"], "end": w["end"], "words": [w]}
                utts.append(cur)
    utts.sort(key=lambda u: (u["start"], u["speaker"]))
    unknown_streams = {}
    for u in utts:
        if u["speaker"] == UNKNOWN:
            unknown_streams.setdefault(u["stream_id"], f"? [U{len(unknown_streams) + 1}]")
        u["speaker_label"] = unknown_streams.get(u["stream_id"], u["speaker"])
    for u in utts:
        others = [v["speaker_label"] for v in utts if v is not u and v["speaker_label"] != u["speaker_label"]
                  and min(u["end"], v["end"]) - max(u["start"], v["start"]) > 0.2]
        reasons = {}
        for w in u["words"]:
            for r in w["reasons"]:
                reasons[r] = reasons.get(r, 0) + 1
        n = len(u["words"])
        flagged = [r for r, c in reasons.items()
                   if any(k in r for k in STRONG) and (c >= n / 2 or "nierozwiazane" in r
                       or "nieustalony" in r or "szacowany czas" in r or "profil z separacji" in r)]
        if u["end"] - u["start"] < 0.5 and n <= 2:
            flagged.append("bardzo krotki fragment")
        if u["speaker"] == UNKNOWN and not flagged:
            flagged.append("mowca nieustalony")
        u.update(text=" ".join(w["text"] for w in u["words"]), start=round(u["start"], 2),
                 end=round(u["end"], 2), overlap_with=sorted(set(others)),
                 separated=any(w["source"].startswith("separated") for w in u["words"]),
                 timing=("szacowany" if any(w["timing"] == "szacowany" for w in u["words"]) else "wyrownany"),
                 uncertain=bool(flagged), reason="; ".join(flagged))
    return utts


def rename(utts, turns):
    names = {}
    for spk in [t[2] for t in sorted(turns)] + [u["speaker"] for u in utts]:
        if spk != UNKNOWN:
            names.setdefault(spk, f"S{len(names) + 1}")
    names[UNKNOWN] = UNKNOWN
    for u in utts:
        u["speaker"] = names[u["speaker"]]
        if u["speaker"] != UNKNOWN:
            u["speaker_label"] = u["speaker"]
        u["overlap_with"] = [names.get(s, s) for s in u["overlap_with"]]
        for w in u["words"]:
            w["speaker"] = names[w["speaker"]]
    return names


def process_v2(path):
    fkey = file_key(path)
    log = {"diarization": {}, "profiles": {}, "separation": {"units": {}, "errors": []},
           "asr": {"errors": []}, "alignment": {}, "denoise": DENOISE}
    t0 = time.time()
    audio = prepare_audio(load_audio(path))
    duration = len(audio) / SR
    timing = {}

    diar_path = path
    if HIGHPASS_HZ:
        CACHE.mkdir(parents=True, exist_ok=True)
        filtered_key = hashlib.sha256(audio.tobytes()).hexdigest()[:12]
        diar_path = CACHE / f"{path.stem}.{fkey}.hp{HIGHPASS_HZ:g}.{filtered_key}.wav"
        if not diar_path.exists():
            sf.write(diar_path, audio, SR, subtype="FLOAT")
    diar = diarize.diarization(diar_path)
    signature = hashlib.sha256(json.dumps({"pipeline": pipeline_signature(),
                                         "diar": {k: v for k, v in diar.items() if k != "sec"}},
                                         sort_keys=True, default=str).encode()).hexdigest()[:12]
    out = CACHE / f"{path.stem}.{fkey}.{PIPELINE_VERSION}.{signature}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    full = diar["full"]
    timing["diaryzacja"] = diar.get("sec")
    units = make_units(full, duration)
    work_units = processing_units(units) if EXPERIMENTAL_ROUTING else make_units(full, duration, legacy=True)
    log["routing"] = "experimental" if EXPERIMENTAL_ROUTING else "stable_v22_signal"
    log["diarization"] = {k: diar[k] for k in ("model", "versions", "params", "errors",
                                               "max_simultaneous_supported")}
    log["diarization"]["speakers"] = len({t[2] for t in full})
    log["diarization"]["max_simultaneous_found"] = max((u["voices"] for u in units), default=0)

    t = time.time()
    profiles = build_profiles(audio, units if EXPERIMENTAL_ROUTING else work_units)
    timing["profile_ecapa"] = round(time.time() - t, 1)
    log["profiles"] = {"model": "speechbrain/spkrec-ecapa-voxceleb",
                       "seconds": {s: round(p["sec"], 1) for s, p in profiles.items()},
                       "without_profile": sorted({t[2] for t in full} - set(profiles))}

    t = time.time()
    jobs = separate_units(audio, work_units, profiles, log)
    log["profiles"].update(
        seconds={s: round(p["sec"], 1) for s, p in profiles.items()},
        sources={s: {k: v for k, v in p.items() if k != "vec"} for s, p in profiles.items()},
        without_profile=sorted({t[2] for t in full} - set(profiles)))
    log["highpass_hz"] = HIGHPASS_HZ
    timing["separacja"] = round(time.time() - t, 1)
    log["separation"]["models"] = {n: separate.info(n)["model"] for n in (2, 3)}
    jobs += mixture_jobs(audio, work_units)
    for job in jobs:
        job["short_overlaps"] = [u for u in units if u["kind"] == "short_overlap"
                                 and u["end"] > job["core"][0] and u["start"] < job["core"][1]]

    t = time.time()

    def safe(job):
        try:
            return run_job(job, fkey)
        except Exception as e:
            log["asr"]["errors"].append(f"{job['core'][0]:.1f}-{job['core'][1]:.1f}s: {type(e).__name__}: {e}"[:300])
            return []

    with ThreadPoolExecutor(ASR_PARALLEL) as pool:
        words = [w for ws in pool.map(safe, jobs) for w in ws]
    timing["asr_i_wyrownanie"] = round(time.time() - t, 1)
    if jobs and len(log["asr"]["errors"]) == len(jobs):
        raise RuntimeError("Wszystkie zapytania ASR nieudane: " + log["asr"]["errors"][0])
    log["asr"].update(service=urlparse(ASR_URL).netloc, requests=len(jobs),
                      model="Faster-Whisper Large V3 Turbo (API organizatora)")
    log["alignment"] = {"model": "torchaudio WAV2VEC2_ASR_BASE_960H (angielski)",
                        "aligned_words": sum(w["timing"] == "wyrownany" for w in words),
                        "estimated_words": sum(w["timing"] == "szacowany" for w in words),
                        "errors": list(align._failed)}

    dropped = []
    words = clean_separated(words, dropped, conservative=EXPERIMENTAL_ROUTING)
    utts = utterances(words)
    names = rename(utts, full)
    for w in dropped:
        w["speaker"] = names.get(w["speaker"], w["speaker"])
        w.pop("unit", None)
    talk = {}
    for a, b, s in full:
        talk[names[s]] = talk.get(names[s], 0) + b - a
    speakers = []
    for spk, name in names.items():
        if spk == UNKNOWN:
            continue
        own = [u for u in utts if u["speaker"] == name]
        speakers.append({"speaker": name, "talk_sec": round(talk.get(name, 0), 1),
                         "utterances": len(own), "words": sum(len(u["words"]) for u in own),
                         "profile_sec": round(profiles.get(spk, {}).get("sec", 0), 1)})
    kinds = {}
    for u in units:
        key = u["kind"] if u["kind"] != "sep" else f"sep{u['voices']}"
        kinds[key] = round(kinds.get(key, 0) + u["end"] - u["start"], 1)
    warnings_ = []
    if log["diarization"]["errors"]:
        warnings_.append("Diaryzacja: " + "; ".join(log["diarization"]["errors"]))
    if log["diarization"]["max_simultaneous_supported"] < 3:
        warnings_.append(f"{diar['model']} wykrywa najwyzej {log['diarization']['max_simultaneous_supported']} "
                         "glosy naraz - fragmenty z 3+ osobami nie zostana wykryte jako takie.")
    warnings_ += log["separation"]["errors"][:3] + log["asr"]["errors"][:3] + log["alignment"]["errors"]
    if log["profiles"]["without_profile"]:
        warnings_.append("Bez profilu glosu: " + ", ".join(names[s] for s in log["profiles"]["without_profile"]))
    result = {"segments": utts, "speakers": speakers, "duration": duration, "diarizer": diar["model"],
              "mode": f"{PIPELINE_VERSION}: diaryzacja + separacja + wyrownanie", "unit_seconds": kinds,
              "units": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in u.items()} for u in units],
              "processing_units": work_units,
              "asr_requests": len(jobs), "timing": timing, "stages": log, "warnings": warnings_,
              "dropped": dropped, "unknown_words": sum(len(u["words"]) for u in utts if u["speaker"] == UNKNOWN),
              "asr_sec": timing["asr_i_wyrownanie"], "diarization_sec": diar.get("sec"),
              "total_sec": round(time.time() - t0, 1)}
    result["incomplete"] = bool(log["asr"]["errors"])
    if result["incomplete"]:
        # nie zapisujemy - przy nastepnym uruchomieniu brakujace fragmenty zostana ponowione
        warnings_.insert(0, f"Wynik niekompletny: {len(log['asr']['errors'])} z {len(jobs)} zapytan ASR "
                            "nieudanych (serwer ASR). Uruchom ponownie, aby uzupelnic.")
    else:
        out.write_text(json.dumps(result, ensure_ascii=False, default=float), encoding="utf-8")
    return result
