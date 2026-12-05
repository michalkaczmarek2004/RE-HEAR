"""Test krokow 1-2 nowego algorytmu (pyannote + profile ECAPA) wzgledem ground_truth.json.
Nie wymaga SepFormera ani API ASR. Uruchomienie: python tests/test_steps.py"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")
import diarize  # noqa: E402
import pipeline  # noqa: E402
from config import DATA  # noqa: E402

FPS = 100


def act(turns, speakers, n):
    m = np.zeros((len(speakers), n), bool)
    for a, b, s in turns:
        m[speakers.index(s), int(a * FPS):int(b * FPS)] = True
    return m


def main():
    gt = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    rows = []
    for item in gt:
        path = DATA / item["audio"]
        audio = pipeline.load_audio(path)
        n = int(len(audio) / pipeline.SR * FPS)
        ref = [(s["start_sec"], s["end_sec"], s["speaker"]) for s in item["segments"] if s["text"].strip()]
        gs = sorted({t[2] for t in ref})
        R = act(ref, gs, n)
        cnt = R.sum(0)
        full = [tuple(t) for t in diarize.pyannote_turns(path)["full"]]
        units = pipeline.make_units(full, len(audio) / pipeline.SR)
        det = np.zeros(n, bool)
        for u in units:
            if u["kind"] != "solo":
                det[int(u["start"] * FPS):int(u["end"] * FPS)] = True
        gt_ov = cnt >= 2
        # mapowanie mowcow pyannote -> GT
        ps = sorted({t[2] for t in full})
        P = act(full, ps, n)
        M = (P[:, None] & R[None]).sum(2)
        r, c = linear_sum_assignment(M, maximize=True)
        mapping = {ps[i]: gs[j] for i, j in zip(r, c)}
        # krok 2: profile i identyfikacja na fragmentach, gdzie wg GT mowi jedna osoba
        profiles = pipeline.build_profiles(audio, units)
        names = list(profiles)
        V = np.array([profiles[k]["vec"] for k in names])
        sims = V @ V.T
        cross = max((sims[i, j] for i in range(len(names)) for j in range(len(names)) if i != j), default=None)
        ok = tot = no_profile = 0
        for spk in gs:
            solo = R[gs.index(spk)] & (cnt == 1)
            f = 0
            while f < n:
                if not solo[f]:
                    f += 1
                    continue
                e = f
                while e < n and solo[e] and e - f < 1.5 * FPS:
                    e += 1
                if e - f >= 0.75 * FPS:
                    if spk not in mapping.values():
                        no_profile += 1
                    else:
                        emb = diarize.embed(audio[int(f / FPS * pipeline.SR):int(e / FPS * pipeline.SR)])
                        best = names[int(np.argmax(V @ emb))]
                        ok += mapping.get(best) == spk
                        tot += 1
                f = e
        rows.append({
            "clip": item["id"][-3:],
            "gt_overlap_s": gt_ov.sum() / FPS,
            "gt_2_s": (cnt == 2).sum() / FPS, "gt_3plus_s": (cnt >= 3).sum() / FPS,
            "det_overlap_s": det.sum() / FPS,
            "recall": (det & gt_ov).sum() / max(gt_ov.sum(), 1),
            "precision": (det & gt_ov).sum() / max(det.sum(), 1),
            "units": {k: round(sum(u["end"] - u["start"] for u in units if u["kind"] == k), 1)
                      for k in ("solo", "pair", "unresolved")},
            "profiles": {mapping.get(k, k): round(profiles[k]["sec"], 1) for k in names},
            "gt_speakers": len(gs), "max_cross_sim": None if cross is None else round(float(cross), 2),
            "id_acc": ok / max(tot, 1), "id_chunks": tot, "chunks_no_profile": no_profile,
        })
    L = ["| Klip | Nakladanie GT [s] (2 os. / 3+ os.) | Wykryte nakladanie [s] | Czulosc | Precyzja | Fragmenty: 1 os. / 2 os. / 3+ [s] | Profile (mowca GT: s) | Max podob. profili | Rozpoznanie mowcy z profilu | Fragmenty osob bez profilu |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        u = x["units"]
        L.append(f"| {x['clip']} | {x['gt_overlap_s']:.1f} ({x['gt_2_s']:.1f} / {x['gt_3plus_s']:.1f}) | {x['det_overlap_s']:.1f} | "
                 f"{x['recall']:.0%} | {x['precision']:.0%} | {u['solo']} / {u['pair']} / {u['unresolved']} | "
                 f"{', '.join(f'{k}: {v}' for k, v in sorted(x['profiles'].items()))} ({len(x['profiles'])}/{x['gt_speakers']}) | "
                 f"{x['max_cross_sim']} | {x['id_acc']:.0%} z {x['id_chunks']} | {x['chunks_no_profile']} |")
    print("\n".join(L))
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "test_steps.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
