"""End-to-end verification with organizer ASR; ground truth is evaluation-only.

Run after authorizing transfer of public test audio to the configured ASR:
    python -u tests/verify_v23.py [004 006 002 001 003 005]
No training, reference-derived segmentation, or reference-derived speaker counts.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from config import CACHE, DATA, ROOT, pipeline_signature
from compare_gt import asr_stats, word_table, gt_turns, der, attribution, norm_words


def timed_word_metrics(gw, result, mapping, tolerance=.75):
    """One-to-one exact word matching within a time tolerance; no overlap ordering assumption."""
    hw = [{"text": token, "mid": (w["start"] + w["end"]) / 2, "speaker": w["speaker"]}
          for s in result["segments"] for w in s.get("words", []) for token in norm_words(w["text"])]
    weights = np.zeros((len(gw), len(hw)))
    for i, g in enumerate(gw):
        for j, h in enumerate(hw):
            delta = abs(g["mid"] - h["mid"])
            if g["text"] == h["text"] and delta <= tolerance:
                weights[i, j] = 1 - delta * 1e-6
    rows, cols = linear_sum_assignment(weights, maximize=True)
    matches = [(i, j) for i, j in zip(rows, cols) if weights[i, j] > 0]
    overlap = [i for i, g in enumerate(gw) if g["overlap"]]
    correct = sum(mapping.get(hw[j]["speaker"]) == gw[i]["speaker"] for i, j in matches)
    return {"time_tolerance_sec": tolerance, "matched_words": len(matches),
            "word_recall": round(len(matches) / max(len(gw), 1), 4),
            "word_precision": round(len(matches) / max(len(hw), 1), 4),
            "overlap_word_recall": round(sum(gw[i]["overlap"] for i, _ in matches) / max(len(overlap), 1), 4),
            "correct_word_and_speaker_recall": round(correct / max(len(gw), 1), 4)}


def metrics(result, reference):
    gw = word_table(reference)
    stats, status, hyp_spk = asr_stats(gw, result)
    _, mapping = der(gt_turns(reference), [(s["start"], s["end"], s["speaker"])
                                          for s in result["segments"] if s["speaker"] != "?"],
                     reference["duration_sec"])
    assigned, recognised, per_speaker = attribution(gw, status, hyp_spk, mapping)
    mixed = sum(len({w.get("stream_id", f"legacy-track:{w.get('track')}") for w in s["words"]}) > 1
                for s in result["segments"] if s["speaker"] == "?")
    return {"speakers": len(result["speakers"]), "words": stats["hyp_words"],
            "WER": round(stats["WER"], 4), "overlap_word_recall": stats["recall"].get("overlap"),
            "unknown_words": result.get("unknown_words"), "mixed_unknown_utterances": mixed,
            "attribution_of_correct_words": round(assigned, 4),
            "correct_words_and_speaker_recall": round(assigned * recognised / max(len(gw), 1), 4),
            "attribution_per_reference_speaker": per_speaker,
            "time_matched": timed_word_metrics(gw, result, mapping),
            "profiles": result.get("stages", {}).get("profiles"),
            "incomplete": result.get("incomplete", False)}


def main(ids):
    output = ROOT / "results" / "verification_v23.json"
    output.parent.mkdir(exist_ok=True)
    report = {"signature": pipeline_signature(), "note": "WER ordered by word time; simultaneous speech order is ambiguous.",
              "clips": {}}
    # Ground truth is read only after inference and passed only to evaluation functions.
    for clip in ids:
        path = DATA / "audio" / f"hear_p_{clip}.wav"
        print(f"START {path.name}", flush=True)
        started = time.time()
        result = pipeline.process_v2(path)
        (output.parent / f"hear_p_{clip}.verified-v23.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        gt = next(r for r in json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
                  if r["id"] == path.stem)
        entry = {"new": metrics(result, gt), "elapsed_sec": round(time.time() - started, 1)}
        baseline = sorted(CACHE.glob(f"{path.stem}.*.v2.2.*.none.json"))
        if baseline:
            entry["baseline"] = metrics(json.loads(baseline[-1].read_text(encoding="utf-8")), gt)
        report["clips"][path.stem] = entry
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"clip": path.stem, **entry}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["004", "006", "002", "001", "003", "005"])
