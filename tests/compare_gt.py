"""Porownanie wynikow programu z ground_truth.json (tylko ocena, nie zmienia src/).
Uzywa zapisanych wynikow ASR i pyannote z cache/ - nie wysyla zapytan do API.
Uruchomienie: python tests/compare_gt.py  -> raport w results/compare_gt.md i .json"""
import json
import re
import sys
import warnings
from pathlib import Path

import jiwer
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")
import merge  # noqa: E402
from config import DATA, ROOT  # noqa: E402
from diarize import pyannote_available, pyannote_turns  # noqa: E402
from qa import find_quote  # noqa: E402

FILLERS = {"um", "uh", "hmm", "mm", "mm-hmm", "uh-huh", "mm-mm", "hm", "ah", "oh", "er", "erm"}
FRAME = 0.01


def norm_words(text):
    text = text.lower().replace("_", "")
    return [w for w in re.sub(r"[^\w\s'-]", " ", text).split() if w.strip("-'")]


def activity(turns, speakers, duration):
    m = np.zeros((len(speakers), int(duration / FRAME) + 1), bool)
    for a, b, s in turns:
        m[speakers.index(s), int(a / FRAME):int(b / FRAME)] = True
    return m


def der(ref_turns, hyp_turns, duration):
    """DER bez kolnierza: brak mowy (miss), falszywa mowa (FA), pomylony mowca (conf)."""
    rs = sorted({t[2] for t in ref_turns})
    hs = sorted({t[2] for t in hyp_turns}) or ["-"]
    R, H = activity(ref_turns, rs, duration), activity(hyp_turns, hs, duration)
    nr, nh = R.sum(0), H.sum(0)
    total = nr.sum()
    overlap = (R[:, None, :] & H[None, :, :]).sum(2)
    r, c = linear_sum_assignment(overlap, maximize=True)
    mapping = {hs[j]: rs[i] for i, j in zip(r, c)}
    correct = sum(np.minimum(R[i], H[j]).sum() for i, j in zip(r, c))
    miss = np.maximum(nr - nh, 0).sum()
    fa = np.maximum(nh - nr, 0).sum()
    conf = np.minimum(nr, nh).sum() - correct
    return {"DER": (miss + fa + conf) / total, "miss": miss / total, "fa": fa / total,
            "conf": conf / total}, mapping


def gt_turns(item):
    return [(s["start_sec"], s["end_sec"], s["speaker"]) for s in item["segments"] if s["text"].strip()]


def word_table(item):
    """Slowa GT z informacja o nakladaniu sie mowy."""
    turns = gt_turns(item)
    out = []
    for w in item["words"]:
        mid = (w["start_sec"] + w["end_sec"]) / 2
        others = {s for a, b, s in turns if a <= mid < b and s != w["speaker"]}
        for tok in norm_words(w["text"]):
            out.append({"text": tok, "speaker": w["speaker"], "mid": mid, "overlap": bool(others)})
    return out


def align(ref, hyp):
    """Zwraca liste (ref_idx, hyp_idx, typ) z wyrownania jiwer."""
    o = jiwer.process_words(" ".join(ref), " ".join(hyp))
    pairs = []
    for ch in o.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for k in range(ch.ref_end_idx - ch.ref_start_idx):
                pairs.append((ch.ref_start_idx + k, ch.hyp_start_idx + k, ch.type))
        elif ch.type == "delete":
            pairs += [(i, None, "delete") for i in range(ch.ref_start_idx, ch.ref_end_idx)]
        else:
            pairs += [(None, j, "insert") for j in range(ch.hyp_start_idx, ch.hyp_end_idx)]
    return o, pairs


def asr_stats(gw, res):
    ref = [w["text"] for w in gw]
    hyp_words, hyp_spk = [], []
    if res["segments"] and "words" in res["segments"][0]:  # nowy algorytm: slowa z czasami
        items = sorted((w for s in res["segments"] for w in s["words"]), key=lambda w: w["start"])
        pairs = [(w["text"], w["speaker"]) for w in items]
    else:
        pairs = [(s["text"], s["speaker"]) for s in res["segments"]]
    for text, spk in pairs:
        for tok in norm_words(text):
            hyp_words.append(tok)
            hyp_spk.append(spk)
    o, pairs = align(ref, hyp_words)
    kept = [i for i, w in enumerate(ref) if w not in FILLERS]
    o2 = jiwer.process_words(" ".join(ref[i] for i in kept),
                             " ".join(w for w in hyp_words if w not in FILLERS))
    status = {}
    for i, j, t in pairs:
        if i is not None:
            status[i] = (t, j)
    groups = {}
    for i, w in enumerate(gw):
        for key in ("all", "overlap" if w["overlap"] else "solo", f"spk_{w['speaker']}"):
            g = groups.setdefault(key, [0, 0])
            g[0] += 1
            g[1] += status[i][0] == "equal"
    return {
        "ref_words": len(ref), "hyp_words": len(hyp_words),
        "WER": o.wer, "sub": o.substitutions, "del": o.deletions, "ins": o.insertions,
        "WER_no_fillers": o2.wer, "fillers_in_ref": len(ref) - len(kept),
        "recall": {k: (v[1] / v[0], v[0]) for k, v in groups.items()},
    }, status, hyp_spk


def attribution(gw, status, hyp_spk, mapping):
    """Ile poprawnie rozpoznanych slow przypisano wlasciwej osobie."""
    ok = tot = 0
    per = {}
    for i, w in enumerate(gw):
        t, j = status[i]
        if t != "equal":
            continue
        good = mapping.get(hyp_spk[j]) == w["speaker"]
        ok += good
        tot += 1
        p = per.setdefault(w["speaker"], [0, 0])
        p[0] += good
        p[1] += 1
    return ok / max(tot, 1), tot, {k: (v[0] / v[1], v[1]) for k, v in per.items()}


def main():
    gt = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    questions = json.loads((DATA / "questions_gt.json").read_text(encoding="utf-8"))
    report = {"diarizer": "pyannote" if pyannote_available() else "ECAPA", "clips": {}}
    modes = set()
    for item in gt:
        key, path = item["id"], DATA / item["audio"]
        dur = item["duration_sec"]
        res = merge.process(path)
        modes.add(res.get("mode", "-"))
        ref = gt_turns(item)
        gw = word_table(item)
        talk = {}
        for a, b, s in ref:
            talk[s] = talk.get(s, 0) + b - a
        app_turns = [(s["start"], s["end"], s["speaker"]) for s in res["segments"]]
        clip = {"snr_db": item["artificial_noise_global_snr_db"], "meeting": item["meeting_id"],
                "gt_speakers": {k: round(v, 1) for k, v in sorted(talk.items())},
                "pred_speakers": {s["speaker"]: s["talk_sec"] for s in res["speakers"]}}
        clip["overlap_share"] = round(float((activity(ref, sorted(talk), dur).sum(0) > 1).sum()
                                            / max((activity(ref, sorted(talk), dur).sum(0) > 0).sum(), 1)), 3)
        clip["der_app"], mapping = der(ref, app_turns, dur)
        if res["diarizer"] == "pyannote":
            raw = pyannote_turns(path)["full"]
            clip["der_pyannote"], _ = der(ref, [tuple(t) for t in raw], dur)
            # wyrocznia: idealne tury z GT + ten sam podzial slow -> blad samego przypisania slow
            oracle = merge.split_by_turns(merge.asr_segments(merge.transcribe(path), dur),
                                          {"exclusive": [list(t) for t in ref], "full": [list(t) for t in ref]})
            clip["der_oracle_turns"], _ = der(ref, [(s["start"], s["end"], s["speaker"]) for s in oracle], dur)
        clip["mapping"] = mapping
        clip["asr"], status, hyp_spk = asr_stats(gw, res)
        clip["attribution"] = attribution(gw, status, hyp_spk, mapping)
        if res["diarizer"] == "pyannote":
            o_res = {"segments": oracle}
            _, st2, spk2 = asr_stats(gw, o_res)
            clip["attribution_oracle_turns"] = attribution(gw, st2, spk2, {s: s for s in talk})[:2]
        qs = []
        for q in (x for x in questions if x["audio_id"] == key):
            quote = re.search(r'"(.+)"', q["question"]).group(1)
            hit = find_quote(quote, res["segments"])
            a, b = q["evidence_sec"]
            row = {"quote": quote, "gt_speaker": q["answer"], "gt_time": [a, b], "hit": hit}
            if hit:
                inter = max(0, min(hit["end"], b) - max(hit["start"], a))
                row["iou"] = round(inter / (max(hit["end"], b) - min(hit["start"], a)), 2)
                row["speaker_ok"] = mapping.get(hit["speaker"]) == q["answer"]
                row["asr_text"] = " ".join(s["text"] for s in res["segments"]
                                           if s["end"] > hit["start"] and s["start"] < hit["end"])
            qs.append(row)
        clip["questions"] = qs
        report["clips"][key] = clip
    report["diarizer"] += " | tryb: " + ", ".join(sorted(modes))
    write(report)


def pct(x):
    return f"{100 * x:.0f}%"


def write(rep):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "compare_gt.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    L = [f"# Porownanie z ground_truth.json ({rep['diarizer']})", ""]
    L += ["## Mowcy", "",
          "| Klip | SNR szumu | Nakladanie | Mowcy GT (s mowy) | Mowcy wykryci (s) | DER pyannote | DER aplikacji | miss / FA / pomylka | DER z idealnymi turami |",
          "|---|---|---|---|---|---|---|---|---|"]
    keys = list(rep["clips"])
    for k in keys:
        c = rep["clips"][k]
        d, p, o = c["der_app"], c.get("der_pyannote"), c.get("der_oracle_turns")
        L.append(f"| {k[-3:]} | {c['snr_db'] if c['snr_db'] is not None else 'czyste'} | {pct(c['overlap_share'])} | "
                 f"{len(c['gt_speakers'])}: {', '.join(f'{s} {v}' for s, v in c['gt_speakers'].items())} | "
                 f"{len(c['pred_speakers'])}: {', '.join(f'{s} {v}' for s, v in c['pred_speakers'].items())} | "
                 f"{pct(p['DER']) if p else '-'} | {pct(d['DER'])} | {pct(d['miss'])} / {pct(d['fa'])} / {pct(d['conf'])} | "
                 f"{pct(o['DER']) if o else '-'} |")
    L += ["", "## Slowa (ASR)", "",
          "| Klip | WER | podst. / usun. / wstaw. | WER bez wtracen (um, uh...) | Rozpoznane slowa: wszystkie / bez nakladania / przy nakladaniu | Slowa przypisane wlasciwej osobie | ...przy idealnych turach |",
          "|---|---|---|---|---|---|---|"]
    for k in keys:
        a, c = rep["clips"][k]["asr"], rep["clips"][k]
        r = a["recall"]
        ov = r.get("overlap", (0, 0))
        L.append(f"| {k[-3:]} | {pct(a['WER'])} | {a['sub']} / {a['del']} / {a['ins']} | {pct(a['WER_no_fillers'])} | "
                 f"{pct(r['all'][0])} / {pct(r.get('solo', (0, 0))[0])} / {pct(ov[0])} ({ov[1]} slow) | "
                 f"{pct(c['attribution'][0])} ({c['attribution'][1]} slow) | "
                 f"{pct(c['attribution_oracle_turns'][0]) if 'attribution_oracle_turns' in c else '-'} |")
    L += ["", "## Rozpoznane slowa wedlug mowcy GT", ""]
    for k in keys:
        r = rep["clips"][k]["asr"]["recall"]
        L.append(f"- {k}: " + ", ".join(f"{s[4:]} {pct(v[0])} z {v[1]}" for s, v in sorted(r.items()) if s.startswith("spk_")))
    L += ["", "## Pytania przykladowe", "", "| Klip | Cytat | GT | Wynik | IoU czasu | Tekst ASR w tym miejscu |", "|---|---|---|---|---|---|"]
    for k in keys:
        for q in rep["clips"][k]["questions"]:
            h = q["hit"]
            res = (f"{h['speaker']}={'OK' if q['speaker_ok'] else 'ZLE'} {h['start']}-{h['end']} ({h['score']}%)"
                   if h else "nie znaleziono")
            L.append(f"| {k[-3:]} | {q['quote']} | {q['gt_speaker']} {q['gt_time'][0]}-{q['gt_time'][1]} | {res} | "
                     f"{q.get('iou', '-')} | {q.get('asr_text', '')[:80]} |")
    (out / "compare_gt.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
