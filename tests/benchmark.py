"""Porownanie wariantow na 6 klipach (ground truth tylko do oceny).
A. Diaryzacja: pyannote Community-1 vs Nemotron-3-Diarization (jesli pobrany):
   DER bez kolnierza z nakladaniem (miss / FA / pomylka), osobno dla fragmentow z 1, 2 i 3+
   glosami wg GT, liczba mowcow, pominieci mowcy, maks. liczba rownoczesnych glosow, czas, pamiec.
B. Caly przeplyw: wersja prosta (przed zmianami) vs v2.1 z kazdym diaryzatorem:
   slowa rozpoznane i przypisane wlasciwej osobie (1 / 2 / 3+ glosy), "kto i kiedy", czas.
Uruchomienie: python tests/benchmark.py   -> results/porownanie.md, results/porownanie.json"""
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore")
import align  # noqa: E402
import diarize  # noqa: E402
import merge  # noqa: E402
import pipeline  # noqa: E402
from config import DATA  # noqa: E402
from diagnose_v2 import analyse  # noqa: E402
from qa import find_quote  # noqa: E402

FPS = 100


def ram_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20)
    except ImportError:
        return None


def matrix(turns, speakers, n):
    m = np.zeros((len(speakers), n), bool)
    for a, b, s in turns:
        m[speakers.index(s), int(a * FPS):int(b * FPS)] = True
    return m


def der_parts(ref, hyp, n):
    rs = sorted({t[2] for t in ref})
    hs = sorted({t[2] for t in hyp}) or ["-"]
    R, H = matrix(ref, rs, n), matrix(hyp, hs, n)
    ov = (R[:, None] & H[None]).sum(2)
    r, c = linear_sum_assignment(ov, maximize=True)
    mapping = {hs[j]: rs[i] for i, j in zip(r, c) if ov[i, j] > 0}
    nr, nh = R.sum(0), H.sum(0)
    corr = np.zeros(n)
    for i, j in zip(r, c):
        corr += R[i] & H[j]
    gtc = nr
    out = {}
    for name, mask in (("all", np.ones(n, bool)), ("1", gtc == 1), ("2", gtc == 2), ("3+", gtc >= 3)):
        tot = nr[mask].sum()
        if tot == 0:
            continue
        miss = np.maximum(nr - nh, 0)[mask].sum()
        fa = np.maximum(nh - nr, 0)[mask].sum()
        conf = (np.minimum(nr, nh) - corr)[mask].sum()
        out[name] = {"DER": (miss + fa + conf) / tot, "miss": miss / tot, "fa": fa / tot, "conf": conf / tot,
                     "sec": tot / FPS}
    talk = R.sum(1) / FPS
    covered = {rs[i]: (R[i] & H[hs.index(h)]).sum() / max(R[i].sum(), 1)
               for h, ri in mapping.items() for i in [rs.index(ri)]}
    missed = [s for k, s in enumerate(rs) if talk[k] >= 2.0 and covered.get(s, 0) < 0.25]
    return out, mapping, missed, {s: round(float(t), 1) for s, t in zip(rs, talk)}


def gt_ref(item):
    return [(s["start_sec"], s["end_sec"], s["speaker"]) for s in item["segments"] if s["text"].strip()]


def diarize_with(name, path):
    diarize.DIARIZER = name
    import config
    config.DIARIZER = name
    t = time.time()
    d = diarize.diarization(path)
    return d, time.time() - t


def words_for_simple(res):
    """Wersja prosta nie ma slow z czasami - czasy szacowane z segmentow (tak dzialala)."""
    for s in res["segments"]:
        toks = s["text"].split()
        s["words"] = [{"text": w, "start": a, "end": b, "speaker": s["speaker"], "source": "solo", "score": None}
                      for w, (a, b, _) in zip(toks, align.estimate(toks, s["start"], s["end"]))]
    return res


def questions_eval(res, item, questions, mapping):
    ok_spk = ok_time = 0
    rows = []
    for q in (x for x in questions if x["audio_id"] == item["id"]):
        quote = re.search(r'"(.+)"', q["question"]).group(1)
        segs = [s for s in res["segments"] if s["speaker"] != "?"]
        hit = find_quote(quote, segs)
        a, b = q["evidence_sec"]
        s_ok = t_ok = False
        if hit:
            s_ok = mapping.get(hit["speaker"]) == q["answer"]
            inter = max(0, min(hit["end"], b) - max(hit["start"], a))
            t_ok = inter / (max(hit["end"], b) - min(hit["start"], a)) >= 0.5
        ok_spk += s_ok
        ok_time += t_ok
        rows.append({"quote": quote, "speaker_ok": s_ok, "time_ok": t_ok})
    return ok_spk, ok_time, len(rows)


def main():
    gt = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    questions = json.loads((DATA / "questions_gt.json").read_text(encoding="utf-8"))
    diarizers = ["pyannote"] + (["nemotron"] if diarize.nemotron_available() else [])
    report = {"diarizers": diarizers, "A": {}, "B": {}, "errors": []}
    if not diarize.nemotron_available():
        report["errors"].append("Nemotron niedostepny - uruchom run.bat albo strona.bat")

    # A. diaryzacja
    for name in diarizers:
        agg = {}
        rows = []
        for item in gt:
            path = DATA / item["audio"]
            ram0 = ram_mb()
            try:
                d, sec = diarize_with(name, path)
            except Exception as e:
                report["errors"].append(f"{name} {item['id']}: {e}"[:300])
                continue
            n = int(item["duration_sec"] * FPS)
            parts, mapping, missed, talk = der_parts(gt_ref(item), d["full"], n)
            act = matrix(d["full"], sorted({t[2] for t in d["full"]}) or ["-"], n).sum(0)
            rows.append({"clip": item["id"][-3:], "speakers_gt": len(talk), "speakers": len({t[2] for t in d["full"]}),
                         "missed": missed, "max_sim": int(act.max()), "parts": parts,
                         "sec": round(d.get("sec") or sec, 1), "ram_mb": ram_mb(), "ram_before": ram0,
                         "model": d["model"], "errors": d["errors"]})
            for k, v in parts.items():
                a = agg.setdefault(k, {"err": 0, "sec": 0, "miss": 0, "fa": 0, "conf": 0})
                a["sec"] += v["sec"]
                for m in ("miss", "fa", "conf"):
                    a[m] += v[m] * v["sec"]
                a["err"] += v["DER"] * v["sec"]
        report["A"][name] = {"rows": rows, "total": {k: {m: v[m] / v["sec"] for m in ("err", "miss", "fa", "conf")} | {"sec": v["sec"]}
                                                    for k, v in agg.items()}}

    # B. caly przeplyw
    variants = [("prosty", None)] + [(f"v2.1+{n}", n) for n in diarizers]
    for vname, dname in variants:
        tot = {1: [0, 0, 0, 0], 2: [0, 0, 0, 0], 3: [0, 0, 0, 0]}
        q = [0, 0, 0]
        t_sum, errs = 0.0, []
        for item in gt:
            path = DATA / item["audio"]
            t = time.time()
            try:
                if dname is None:
                    res = words_for_simple(merge.process_simple(path))
                else:
                    diarize.DIARIZER = dname
                    res = pipeline.process_v2(path)
            except Exception as e:
                errs.append(f"{item['id']}: {type(e).__name__}: {e}"[:300])
                continue
            t_sum += time.time() - t
            st = analyse(item, res)
            for k in (1, 2, 3):
                for m in range(4):
                    tot[k][m] += st["by_n"][k][m] if m < len(st["by_n"][k]) else 0
            from compare_gt import der as der_map
            _, mapping = der_map(gt_ref(item), [(s["start"], s["end"], s["speaker"]) for s in res["segments"]],
                                 item["duration_sec"])
            a, b, c = questions_eval(res, item, questions, mapping)
            q = [q[0] + a, q[1] + b, q[2] + c]
            if res.get("stages"):
                errs += [f"{item['id']}: {w}" for w in res.get("warnings", [])][:2]
        report["B"][vname] = {"by_n": tot, "questions": q, "sec": round(t_sum, 1), "errors": errs}
    write(report)


def pct(x):
    return f"{100 * x:.0f}%"


def write(rep):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "porownanie.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    L = ["# Porownanie wariantow (6 klipow AMI, ground truth tylko do oceny)", "",
         "## A. Diaryzacja (DER bez kolnierza, z nakladaniem; miss / FA / pomylka)", ""]
    for name, d in rep["A"].items():
        L += [f"### {name}", "", "| Klip | Mowcy GT / wykryci | Pominieci (>=2 s mowy) | Maks. glosow naraz | DER | 1 glos | 2 glosy | 3+ glosy | Czas [s] | RAM [MB] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in d["rows"]:
            p = r["parts"]
            f = lambda k: (f"{pct(p[k]['DER'])} ({pct(p[k]['miss'])}/{pct(p[k]['fa'])}/{pct(p[k]['conf'])})" if k in p else "-")
            L.append(f"| {r['clip']} | {r['speakers_gt']} / {r['speakers']} | {', '.join(r['missed']) or '-'} | {r['max_sim']} | "
                     f"{f('all')} | {f('1')} | {f('2')} | {f('3+')} | {r['sec']} | {r['ram_mb']} |")
        t = d["total"]
        L.append("")
        L.append("Razem: " + ", ".join(f"{k}: DER {pct(v['err'])} (miss {pct(v['miss'])}, FA {pct(v['fa'])}, pomylka {pct(v['conf'])}; {v['sec']:.0f} s)" for k, v in t.items()))
        L.append("")
    L += ["## B. Caly przeplyw (slowa wg GT; 'wlasciwa osoba' liczona wsrod rozpoznanych)", "",
          "| Wariant | 1 glos: rozpozn. / wl. osoba | 2 glosy: rozpozn. / wl. osoba | 3+ glosy: rozpozn. / wl. osoba | Nieustalony mowca (slowa) | Kto: trafnie | Kiedy: IoU>=0.5 | Czas [s] |",
          "|---|---|---|---|---|---|---|---|"]
    for v, d in rep["B"].items():
        b = d["by_n"]
        f = lambda k: f"{pct(b[k][1] / max(b[k][0], 1))} / {pct(b[k][2] / max(b[k][1], 1))}"
        L.append(f"| {v} | {f(1)} | {f(2)} | {f(3)} | {sum(b[k][3] for k in b)} | {d['questions'][0]}/{d['questions'][2]} | "
                 f"{d['questions'][1]}/{d['questions'][2]} | {d['sec']} |")
    L += ["", "## Bledy i ostrzezenia", ""] + [f"- {e}" for e in rep["errors"]]
    for v, d in rep["B"].items():
        L += [f"- {v}: {e}" for e in d["errors"]]
    (out / "porownanie.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
