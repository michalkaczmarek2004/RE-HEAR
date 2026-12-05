"""Eksperyment: wplyw lagodnego odszumiania (noisereduce, bramkowanie widmowe) na:
- cichszych rozmowcow (czy ich mowa nie jest wycinana),
- cechy glosu (podobienstwo ECAPA oryginal vs po odszumieniu),
- rozpoznawanie mowy (zastepczy ASR: wav2vec2 960h, ten sam dla wszystkich wariantow),
- separacje (odszumianie przed separacja vs odszumianie sciezek).
Ground truth tylko do oceny. Uruchomienie: python tests/experiment_denoise.py"""
import json
import sys
import warnings
from pathlib import Path

import jiwer
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")
import align  # noqa: E402
import diarize  # noqa: E402
import pipeline  # noqa: E402
import separate  # noqa: E402
from config import DATA  # noqa: E402

SR = 16000


def proxy_asr(audio):
    model, vocab = align._model()
    labels = {i: c for c, i in vocab.items()}
    with torch.inference_mode():
        em, _ = model(torch.from_numpy(audio).unsqueeze(0))
    ids = em[0].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(labels[i])
        prev = i
    return "".join(out).replace("|", " ").lower().strip()


def norm(t):
    return " ".join(w for w in pipeline.norm(t.replace("_", "")).split())


def main():
    gt = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    rows = {"orig": {"ref": [], "hyp": []}, "dn": {"ref": [], "hyp": []}}
    by_n = {}
    quiet, sims = [], []
    sep = {k: {"ref": [], "hyp": []} for k in ("orig", "dn_mix", "dn_tracks")}
    for item in gt:
        audio = pipeline.load_audio(DATA / item["audio"])
        den = pipeline.denoise(audio)
        segs = [s for s in item["segments"] if s["text"].strip()]
        talk = {}
        for s in segs:
            talk[s["speaker"]] = talk.get(s["speaker"], 0) + s["end_sec"] - s["start_sec"]
        for s in segs:
            a, b = int(s["start_sec"] * SR), int(s["end_sec"] * SR)
            if b - a < SR // 2:
                continue
            others = sum(1 for o in segs if o is not s and min(o["end_sec"], s["end_sec"]) - max(o["start_sec"], s["start_sec"]) > 0.3 * (s["end_sec"] - s["start_sec"]))
            n = min(others + 1, 3)
            ref = norm(s["text"])
            if not ref:
                continue
            for name, sig in (("orig", audio), ("dn", den)):
                hyp = proxy_asr(sig[a:b])
                rows[name]["ref"].append(ref)
                rows[name]["hyp"].append(hyp)
                d = by_n.setdefault((name, n), {"ref": [], "hyp": []})
                d["ref"].append(ref)
                d["hyp"].append(hyp)
            # energia mowy zachowana po odszumieniu (dla osob mowiacych malo/cicho)
            e0 = np.sqrt(np.mean(audio[a:b] ** 2)) + 1e-9
            e1 = np.sqrt(np.mean(den[a:b] ** 2))
            quiet.append((item["id"], s["speaker"], round(talk[s["speaker"]], 1), round(float(20 * np.log10(e0)), 1),
                          round(float(e1 / e0), 2), n))
            if n == 1 and b - a > SR:
                sims.append(float(diarize.embed(audio[a:b]) @ diarize.embed(den[a:b])))
        # separacja na fragmentach z 2 glosami wg pyannote
        full = [tuple(t) for t in diarize.pyannote_turns(DATA / item["audio"])["full"]]
        for u in pipeline.make_units(full, len(audio) / SR):
            if u["kind"] != "sep" or u["voices"] != 2 or u["end"] - u["start"] < 0.8:
                continue
            a, b = int(u["start"] * SR), int(u["end"] * SR)
            ref = norm(" ".join(w["text"] for w in item["words"]
                                if u["start"] <= (w["start_sec"] + w["end_sec"]) / 2 < u["end"]))
            if not ref:
                continue
            variants = {"orig": separate.separate(audio[a:b], 2)[0], "dn_mix": separate.separate(den[a:b], 2)[0]}
            variants["dn_tracks"] = np.stack([pipeline.denoise(t) for t in variants["orig"]])
            for k, tr in variants.items():
                hyp = " ".join(proxy_asr(t) for t in tr)
                sep[k]["ref"].append(ref)
                sep[k]["hyp"].append(hyp)

    def wer(d):
        o = jiwer.process_words(d["ref"], d["hyp"])
        return f"WER {o.wer:.0%} (usun. {o.deletions}, wstaw. {o.insertions}, podst. {o.substitutions})"

    print("Zastepczy ASR (wav2vec2 960h) na wypowiedziach GT:")
    for k in ("orig", "dn"):
        print(f"  {k:5s}: {wer(rows[k])}")
    for n in (1, 2, 3):
        print(f"  glosy naraz {n if n < 3 else '3+'}: oryginal {wer(by_n[('orig', n)])} | odszumione {wer(by_n[('dn', n)])}")
    print("Separacja (2 glosy), slowa obu sciezek vs slowa GT w fragmencie:")
    for k, d in sep.items():
        print(f"  {k:9s}: {wer(d)}  [n={len(d['ref'])}]")
    q = np.array([x[4] for x in quiet])
    print(f"Energia mowy zachowana po odszumieniu: mediana {np.median(q):.2f}, min {q.min():.2f}")
    low = sorted(quiet, key=lambda x: x[3])[:5]
    print("  najcichsze wypowiedzi (klip, mowca, s mowy osoby, poziom dBFS, zachowana energia, glosy):", low)
    print(f"Podobienstwo ECAPA oryginal vs odszumione (ten sam fragment): mediana {np.median(sims):.3f}, "
          f"min {np.min(sims):.3f} (n={len(sims)})")


if __name__ == "__main__":
    main()
