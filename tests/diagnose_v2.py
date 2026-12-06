"""Diagnoza wyniku nowego algorytmu wzgledem ground_truth.json (tylko ocena).
Mierzy: blad czasu slow (wyrownane vs szacowane), trafnosc slow wg zrodla (solo / separacja),
przydatnosc progu pewnosci wyrownania, wyniki osobno dla 1 / 2 / 3+ glosow naraz.
Uruchomienie: python tests/diagnose_v2.py [plik_wynikow.json ...]"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from compare_gt import align, der, gt_turns, norm_words  # noqa: E402
from config import DATA  # noqa: E402


def gt_words(item):
    turns = gt_turns(item)
    out = []
    for w in item["words"]:
        mid = (w["start_sec"] + w["end_sec"]) / 2
        n = len({s for a, b, s in turns if a <= mid < b} | {w["speaker"]})
        for tok in norm_words(w["text"]):
            out.append({"text": tok, "speaker": w["speaker"], "start": w["start_sec"], "end": w["end_sec"],
                        "n": min(n, 3)})
    return out


def hyp_words(res):
    out = []
    for w in sorted((w for s in res["segments"] for w in s.get("words", [])), key=lambda w: w["start"]):
        for tok in norm_words(w["text"]):
            out.append(dict(w, text=tok))
    return out


def analyse(item, res):
    gw, hw = gt_words(item), hyp_words(res)
    turns = [(s["start"], s["end"], s["speaker"]) for s in res["segments"]]
    _, mapping = der(gt_turns(item), turns, item["duration_sec"])
    _, pairs = align([w["text"] for w in gw], [w["text"] for w in hw])
    stats = {"timing": {"aligned": [], "estimated": []}, "src": {}, "score": {"ok": [], "bad": []},
             "by_n": {1: [0, 0, 0, 0], 2: [0, 0, 0, 0], 3: [0, 0, 0, 0]}}
    for i, j, t in pairs:
        if j is not None:
            h = hw[j]
            s = stats["src"].setdefault(h["source"], [0, 0])
            s[0] += 1
            s[1] += t == "equal"
            if h.get("score") is not None:
                stats["score"]["ok" if t == "equal" else "bad"].append(h["score"])
        if i is None:
            continue
        g = gw[i]
        b = stats["by_n"][g["n"]]
        b[0] += 1
        if t == "equal":
            h = hw[j]
            b[1] += 1
            b[2] += mapping.get(h["speaker"]) == g["speaker"]
            b[3] += h["speaker"] == "?"
            err = abs((h["start"] + h["end"]) / 2 - (g["start"] + g["end"]) / 2)
            stats["timing"]["estimated" if h.get("score") is None else "aligned"].append(err)
    return stats


def main(paths):
    gt = {x["id"]: x for x in json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))}
    total = {"timing": {"aligned": [], "estimated": []}, "src": {}, "score": {"ok": [], "bad": []},
             "by_n": {1: [0, 0, 0, 0], 2: [0, 0, 0, 0], 3: [0, 0, 0, 0]}}
    for p in paths:
        res = json.loads(Path(p).read_text(encoding="utf-8"))
        key = Path(p).name.split(".")[0]
        res.setdefault("segments", [])
        st = analyse(gt[key], res)
        for k in ("aligned", "estimated"):
            total["timing"][k] += st["timing"][k]
        for k, v in st["src"].items():
            t = total["src"].setdefault(k, [0, 0])
            t[0] += v[0]
            t[1] += v[1]
        for k in ("ok", "bad"):
            total["score"][k] += st["score"][k]
        for n in (1, 2, 3):
            for m in range(4):
                total["by_n"][n][m] += st["by_n"][n][m]
        print(key, {n: f"{v[1]}/{v[0]} rozp., {v[2]}/{max(v[1],1)} wl. osoba" for n, v in st["by_n"].items() if v[0]},
              {k: f"{v[1]}/{v[0]} trafnych" for k, v in st["src"].items()})
    T = total["timing"]
    for k in ("aligned", "estimated"):
        if T[k]:
            a = np.array(T[k])
            print(f"blad srodka slowa [{k}]: mediana {np.median(a):.2f} s, 90% {np.percentile(a, 90):.2f} s, n={len(a)}")
    S = total["score"]
    for th in (0.2, 0.3, 0.4, 0.5):
        ok = np.mean(np.array(S["ok"]) < th) if S["ok"] else 0
        bad = np.mean(np.array(S["bad"]) < th) if S["bad"] else 0
        print(f"prog pewnosci {th}: oznacza {ok:.0%} poprawnych i {bad:.0%} blednych slow")
    print("trafnosc slow wg zrodla:", {k: f"{v[1]}/{v[0]} ({v[1]/max(v[0],1):.0%})" for k, v in total["src"].items()})
    for n, v in total["by_n"].items():
        known = v[1] - v[3]
        print(f"glosy naraz wg GT = {n if n < 3 else '3+'}: rozpoznane {v[1]}/{v[0]} ({v[1]/max(v[0],1):.0%}), "
              f"wlasciwa osoba {v[2]}/{max(v[1],1)} ({v[2]/max(v[1],1):.0%}); nieustalony {v[3]}; "
              f"trafnosc wsrod przypisanych {v[2]}/{max(known,1)} ({v[2]/max(known,1):.0%})")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(str(p) for p in (Path(__file__).resolve().parent.parent / "cache").glob("*.v2.1.*.json")))
