"""WER, trafnosc mowcy i czasu na przykladowych pytaniach. GT sluzy tylko do oceny."""
import json
import re

import jiwer
import numpy as np
from scipy.optimize import linear_sum_assignment

from config import DATA
from merge import process
from qa import find_quote, norm


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def activity(segs, speaker, a, b):
    """Maska czasu (ramki 10 ms), w ktorych dany mowca mowi."""
    mask = np.zeros(6000 * 2, dtype=bool)  # do 120 s
    for s in segs:
        if s["speaker"] == speaker:
            mask[int(s[a] * 100):int(s[b] * 100)] = True
    return mask


def mapping(pred, gt):
    """Przypisuje S1.. do A-D (1:1) wedlug podobienstwa (IoU) osi czasu."""
    ps = sorted({s["speaker"] for s in pred})
    gs = sorted({s["speaker"] for s in gt})
    m = np.zeros((len(ps), len(gs)))
    for i, p in enumerate(ps):
        x = activity(pred, p, "start", "end")
        for j, g in enumerate(gs):
            y = activity(gt, g, "start_sec", "end_sec")
            m[i, j] = (x & y).sum() / max((x | y).sum(), 1)
    rows, cols = linear_sum_assignment(m, maximize=True)
    return {ps[r]: gs[c] for r, c in zip(rows, cols)}


def main():
    gt = {x["id"]: x for x in json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))}
    questions = json.loads((DATA / "questions_gt.json").read_text(encoding="utf-8"))
    results, maps = {}, {}
    for key, item in gt.items():
        res = process(DATA / item["audio"])
        results[key], maps[key] = res["segments"], mapping(res["segments"], item["segments"])
        ref = norm(" ".join(s["text"] for s in item["segments"]))
        hyp = norm(" ".join(s["text"] for s in res["segments"]))
        print(f"{key}: WER {jiwer.wer(ref, hyp):.2f} | mowcy {len({s['speaker'] for s in res['segments']})}"
              f" (GT {len({s['speaker'] for s in item['segments']})})")
    speaker_ok = time_ok = 0
    for q in questions:
        key = q["audio_id"]
        hit = find_quote(re.search(r'"(.+)"', q["question"]).group(1), results[key])
        s_ok = t_ok = False
        if hit:
            s_ok = maps[key].get(hit["speaker"]) == q["answer"]
            a, b = q["evidence_sec"]
            inter = overlap(hit["start"], hit["end"], a, b)
            t_ok = inter / (max(hit["end"], b) - min(hit["start"], a)) >= 0.5
        speaker_ok += s_ok
        time_ok += t_ok
        print(f"{key}: mowca {'OK' if s_ok else 'ZLE'}, czas {'OK' if t_ok else 'ZLE'}, {hit}")
    print(f"Mowca: {speaker_ok}/{len(questions)}  Czas (IoU>=0.5): {time_ok}/{len(questions)}")


if __name__ == "__main__":
    main()
