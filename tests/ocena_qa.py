"""Ocena odpowiedzi LLM na pytania wzorcowe (data/questions_gt.json).

Osobne narzedzie - nie zmienia kodu aplikacji ani zapisanych wynikow analizy.

Przebieg dla kazdego pytania:
  1. bierze nasza transkrypcje klipu (zapisany wynik v2.x z cache/, ten sam co pokazuje strona),
  2. zadaje LLM-owi samo pytanie (bez odpowiedzi wzorcowej) - tak jak robi to aplikacja:
       web  - strona (web/qa.py GroundedQAClient, ta sama transkrypcja co /api/ask),
       ui   - Streamlit (src/qa.py ask),
       cytat - bez LLM: wyszukiwarka cytatow src/qa.py find_quote (punkt odniesienia),
  3. dopiero potem porownuje odpowiedz z wzorcem: mowca + przedzial czasu.

Ground truth sluzy wylacznie do oceny. Nasze etykiety (S1, S2...) nie musza sie nazywac
jak wzorcowe (A, B, C...), wiec po fakcie dopasowujemy je po wspolnym czasie mowy
(ground_truth.json) - to jedyne miejsce, gdzie uzywamy segmentow wzorcowych.

Uzycie:
  python tests/ocena_qa.py                    # tryby web + ui + cytat
  python tests/ocena_qa.py --tryb web cytat
  python tests/ocena_qa.py --llm-url http://... --model gpt-oss-local
Wyniki: results/ocena_qa/raport.md i wyniki.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

OUT = ROOT / "results" / "ocena_qa"
IOU_OK = 0.5          # przedzial uznany za trafiony
LABEL = re.compile(r"\?\s*\[U\d+\]|\bS\d+\b")
NUM = r"(\d+(?:[.,]\d+)?|\d+:\d{1,2}(?:[.,]\d+)?)"
INTERVAL = re.compile(NUM + r"\s*(?:s|sek\w*|sec\w*)?\s*(?:-|–|—|to|do|until|and)\s*" + NUM)


# ---------- dane ----------

def load_json(name):
    return json.loads((config.DATA / name).read_text(encoding="utf-8"))


def our_result(clip_id, compute=False):
    """Zapisany wynik naszej analizy (ten sam, ktory pokazuje strona)."""
    from web.server import cached_result
    path = config.DATA / "audio" / f"{clip_id}.wav"
    res = cached_result(path)
    if res is None and compute:
        import merge
        res = merge.process(path)
        res["_source"] = "policzone teraz"
    return res


def label(seg):
    return seg.get("speaker_label") or seg.get("speaker") or "?"


# ---------- dopasowanie etykiet (tylko do oceny) ----------

def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def map_speakers(our_segs, gt_segs):
    """Nasza etykieta -> etykieta wzorcowa, zachlannie po najwiekszym wspolnym czasie mowy.
    Etykiety '?' (nieustalony mowca) nie sa mapowane - liczone zawsze jako blad mowcy."""
    pairs = {}
    for s in our_segs:
        if s["speaker"] == "?":
            continue
        for g in gt_segs:
            ov = overlap(s["start"], s["end"], g["start_sec"], g["end_sec"])
            if ov > 0:
                key = (s["speaker"], g["speaker"])
                pairs[key] = pairs.get(key, 0.0) + ov
    mapping, used = {}, set()
    for (ours, gt), sec in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if ours not in mapping and gt not in used:
            mapping[ours] = gt
            used.add(gt)
    return mapping


def to_gt(lbl, mapping):
    if not lbl:
        return None
    m = re.search(r"\bS\d+\b", lbl)
    return mapping.get(m.group()) if m else None


# ---------- odczyt odpowiedzi ----------

def seconds(tok):
    tok = tok.replace(",", ".")
    if ":" in tok:
        m, s = tok.split(":", 1)
        return int(m) * 60 + float(s)
    return float(tok)


def parse_interval(text):
    m = INTERVAL.search(text or "")
    if not m:
        return None
    a, b = seconds(m.group(1)), seconds(m.group(2))
    return (a, b) if b >= a else None


def labels_in(text):
    return [x.replace(" ", "") for x in LABEL.findall(text or "")]


def iou(p, g):
    if not p:
        return 0.0
    inter = overlap(p[0], p[1], g[0], g[1])
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


# ---------- trzy sposoby odpowiadania ----------

def web_transcript(res):
    """Dokladnie ta transkrypcja, ktora strona wysyla do LLM (web/server.py _ask)."""
    from web.models import ASRResult, Segment
    segs = res["segments"]
    return ASRResult(
        text=" ".join(s["text"] for s in segs), language="en", language_probability=None,
        segments=[Segment(s["start"], s["end"], s["text"] + (" [NIEPEWNE]" if s.get("uncertain") else ""),
                          [label(s)]) for s in segs],
        warnings=res.get("warnings", []))


def with_retry(fn, tries=3):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - zapisujemy kazdy blad do raportu
            last = e
            msg = str(e)
            transient = any(k in msg for k in ("HTTP 429", "HTTP 50", "polacz", "połącz", "timed out",
                                               "Connection", "Timeout"))
            if not transient or i == tries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise last


def answer_web(question, res, llm_url, model):
    from web.qa import GroundedQAClient
    client = GroundedQAClient(llm_url, model, api_key="reengineer", timeout=110.0)
    out = with_retry(lambda: client.answer(question, web_transcript(res))).to_dict()
    ev = out["evidence"]
    span = (min(e["start"] for e in ev), max(e["end"] for e in ev)) if ev else None
    ev_labels = [sp for e in ev for sp in e["speakers"]]
    return {"answer": out["answer"], "abstained": out["abstained"], "confidence": out["confidence"],
            "evidence_span": span, "evidence_labels": ev_labels,
            "evidence": [f"[{e['start']}-{e['end']}] {'/'.join(e['speakers'])}: {e['text']}" for e in ev]}


def answer_ui(question, res, llm_url, model):
    import qa
    qa.LLM_URL, qa.LLM_MODEL = llm_url, model   # ten sam kod co Streamlit, tylko adres z parametru
    segs = res["segments"]
    out = with_retry(lambda: qa.ask(question, segs))
    src = [segs[i] for i in out["sources"]]
    span = (min(s["start"] for s in src), max(s["end"] for s in src)) if src else None
    return {"answer": out["answer"], "abstained": not src, "confidence": None,
            "evidence_span": span, "evidence_labels": [label(s) for s in src],
            "evidence": [f"#{segs.index(s)} [{s['start']}-{s['end']}] {label(s)}: {s['text']}" for s in src]}


def answer_quote(question, res, *_):
    """Bez LLM: wyciagamy cytat z pytania i szukamy go wyszukiwarka aplikacji."""
    import qa
    m = re.search(r'"(.+?)"', question)
    hit = qa.find_quote(m.group(1), res["segments"]) if m else None
    if not hit:
        return {"answer": "nie znaleziono", "abstained": True, "confidence": None,
                "evidence_span": None, "evidence_labels": [], "evidence": []}
    return {"answer": f"{hit['speaker']}, {hit['start']}-{hit['end']} s (zgodnosc {hit['score']}%)",
            "abstained": False, "confidence": None, "evidence_span": (hit["start"], hit["end"]),
            "evidence_labels": [hit["speaker"]], "evidence": []}


MODES = {"web": answer_web, "ui": answer_ui, "cytat": answer_quote}


# ---------- ocena jednej odpowiedzi ----------

def score(out, gt, mapping):
    g = tuple(gt["evidence_sec"])
    text_labels = labels_in(out["answer"])
    # mowca: etykieta nazwana w tresci odpowiedzi, a gdy jej brak - z cytowanych segmentow
    pred_label = (text_labels or out["evidence_labels"] or [None])[0]
    pred_gt = to_gt(pred_label, mapping)
    # czas: przedzial podany w tresci, a gdy go brak - zakres cytowanych segmentow
    text_iv = parse_interval(out["answer"])
    pred_iv = text_iv or out["evidence_span"]
    j = iou(pred_iv, g)
    return {
        "pred_label": pred_label, "pred_as_gt": pred_gt, "speaker_ok": pred_gt == gt["answer"],
        "interval": [round(x, 2) for x in pred_iv] if pred_iv else None,
        "interval_from": "tresc" if text_iv else ("dowody" if out["evidence_span"] else "brak"),
        "iou": round(j, 3), "interval_ok": j >= IOU_OK,
        "d_start": round(abs(pred_iv[0] - g[0]), 2) if pred_iv else None,
        "d_end": round(abs(pred_iv[1] - g[1]), 2) if pred_iv else None,
    }


def diagnose(gt, res, mapping):
    """Skad blad: czy cytat w ogole jest w transkrypcji (ASR) i czy nasz przebieg
    przypisal ten fragment wlasciwej osobie (diaryzacja) - niezaleznie od LLM."""
    import qa
    m = re.search(r'"(.+?)"', gt["question"])
    quote = qa.norm(m.group(1)) if m else ""
    g0, g1 = gt["evidence_sec"]
    inside = [s for s in res["segments"] if overlap(s["start"], s["end"], g0 - 1, g1 + 1) > 0]
    text = qa.norm(" ".join(s["text"] for s in inside))
    talk = {}
    for s in res["segments"]:
        talk[label(s)] = talk.get(label(s), 0.0) + overlap(s["start"], s["end"], g0, g1)
    main = max(talk, key=talk.get) if talk and max(talk.values()) > 0 else None
    return {"quote_in_transcript": round(fuzz.partial_ratio(quote, text)) if quote and text else 0,
            "transcript_speaker": main, "transcript_speaker_as_gt": to_gt(main, mapping),
            "transcript_speaker_ok": to_gt(main, mapping) == gt["answer"]}


# ---------- raport ----------

def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def write_report(rows, modes, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wyniki.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    n = len(rows)
    L = [f"# Ocena odpowiedzi na pytania wzorcowe ({meta['when']})", "",
         f"LLM: `{meta['model']}` @ `{meta['llm_url']}` · pytan: {n} · przedzial trafiony gdy IoU >= {IOU_OK}", "",
         "## Podsumowanie", "",
         "| tryb | mowca | przedzial | mowca + przedzial | sr. IoU | odmowy | bledy |",
         "|---|---|---|---|---|---|---|"]
    for m in modes:
        rs = [r[m] for r in rows]
        ok = [x for x in rs if "error" not in x]
        L.append(f"| {m} | {pct(sum(x['speaker_ok'] for x in ok), n)} | {pct(sum(x['interval_ok'] for x in ok), n)} "
                 f"| {pct(sum(x['speaker_ok'] and x['interval_ok'] for x in ok), n)} "
                 f"| {sum(x['iou'] for x in ok) / n:.2f} | {sum(x['abstained'] for x in ok)} "
                 f"| {len(rs) - len(ok)} |")
    d = [r["diag"] for r in rows]
    L += ["", "Gorna granica z samej transkrypcji (bez LLM): cytat obecny (>=80%) "
          f"{pct(sum(x['quote_in_transcript'] >= 80 for x in d), n)}, fragment przypisany wlasciwej osobie "
          f"{pct(sum(x['transcript_speaker_ok'] for x in d), n)}.", "",
          "Jesli LLM myli sie tam, gdzie transkrypcja ma dobra osobe - blad LLM; jesli transkrypcja "
          "ma zla osobe albo brak cytatu - blad wczesniejszego etapu (diaryzacja / ASR).", "",
          "## Pytania", ""]
    for i, r in enumerate(rows, 1):
        g = r["gt"]
        L += [f"### {i}. {g['audio_id']} - {g['question']}", "",
              f"Wzorzec: **{g['answer']}**, {g['evidence_sec'][0]}-{g['evidence_sec'][1]} s · "
              f"mapowanie etykiet: {r['mapping']} · transkrypcja w tym miejscu: "
              f"{r['diag']['transcript_speaker']} (={r['diag']['transcript_speaker_as_gt']}), "
              f"cytat {r['diag']['quote_in_transcript']}%", ""]
        for m in modes:
            x = r[m]
            if "error" in x:
                L.append(f"- **{m}**: BLAD - {x['error']}")
                continue
            mark = lambda ok: "✅" if ok else "❌"  # noqa: E731
            L.append(f"- **{m}** {mark(x['speaker_ok'])} mowca {x['pred_label']} (={x['pred_as_gt']}) · "
                     f"{mark(x['interval_ok'])} {x['interval']} s [{x['interval_from']}], IoU {x['iou']}"
                     f"{' · odmowa' if x['abstained'] else ''}")
            L.append(f"  - odpowiedz: {x['answer']}")
            for e in x.get("evidence", [])[:4]:
                L.append(f"  - dowod: {e}")
        L.append("")
    (OUT / "raport.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tryb", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--llm-url", default=config.LLM_URL)
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--przelicz", action="store_true", help="policz analize, gdy brak zapisanego wyniku")
    a = ap.parse_args(argv)

    questions = load_json("questions_gt.json")
    gt_clips = {c["id"]: c for c in load_json("ground_truth.json")}
    results, rows = {}, []
    for qi, gt in enumerate(questions, 1):
        cid = gt["audio_id"]
        if cid not in results:
            results[cid] = our_result(cid, a.przelicz)
        res = results[cid]
        print(f"[{qi}/{len(questions)}] {cid}: {gt['question'][:70]}", flush=True)
        if res is None:
            print("   brak zapisanego wyniku analizy - uruchom strone/aplikacje albo dodaj --przelicz")
            continue
        mapping = map_speakers(res["segments"], gt_clips[cid]["segments"])
        row = {"gt": gt, "source": res.get("_source"), "mapping": mapping, "diag": diagnose(gt, res, mapping)}
        for m in a.tryb:
            t0 = time.time()
            try:
                out = MODES[m](gt["question"], res, a.llm_url, a.model)   # LLM nie widzi wzorca
                row[m] = {**out, **score(out, gt, mapping), "sec": round(time.time() - t0, 1)}
                x = row[m]
                print(f"   {m:5s} mowca {'OK ' if x['speaker_ok'] else 'zle'} ({x['pred_label']}->{x['pred_as_gt']}, "
                      f"wzorzec {gt['answer']}) | IoU {x['iou']:.2f} | {x['answer'][:60]!r}", flush=True)
            except Exception as e:  # noqa: BLE001
                row[m] = {"error": f"{type(e).__name__}: {e}"[:300]}
                print(f"   {m:5s} BLAD {row[m]['error']}", flush=True)
        rows.append(row)

    meta = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "llm_url": a.llm_url, "model": a.model,
            "modes": a.tryb, "iou_ok": IOU_OK}
    write_report(rows, a.tryb, meta)
    print(f"\nRaport: {OUT / 'raport.md'}")


if __name__ == "__main__":
    main()
