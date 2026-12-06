"""Compare coherent separation windows; experimental inference, never reference-guided.

This diagnostic does not change application defaults. Reference labels are loaded
only by verify_v23.metrics after the whole result exists.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from config import DATA, ROOT
from verify_v23 import metrics


def windows(units, max_seconds=8):
    out = []
    for u in units:
        prev = out[-1] if out else None
        union = set(prev["speakers"]) | set(u["speakers"]) if prev else set()
        if (prev and prev["kind"] != "unresolved" and u["kind"] != "unresolved"
                and (prev["kind"] == "sep" or u["kind"] == "sep")
                and set(prev["speakers"]) & set(u["speakers"])
                and len(union) <= 3 and u["start"] - prev["end"] <= .5
                and u["end"] - prev["start"] <= max_seconds):
            prev.update(end=u["end"], speakers=tuple(sorted(union)), voices=len(union), kind="sep")
        else:
            out.append(dict(u))
    return out


def main(ids):
    original_units, original_profiles = pipeline.make_units, pipeline.build_profiles
    original_signature = pipeline.pipeline_signature
    exact = []

    def make(turns, duration):
        exact[:] = original_units(turns, duration)
        return windows(exact)

    pipeline.make_units = make
    pipeline.EXPERIMENTAL_ROUTING = True
    pipeline.build_profiles = lambda audio, _: original_profiles(audio, exact)
    pipeline.PIPELINE_VERSION = "experiment-windows8"
    pipeline.pipeline_signature = lambda: original_signature() + "-windows8"
    for clip in ids:
        print(f"START windows8 {clip}", flush=True)
        path = DATA / "audio" / f"hear_p_{clip}.wav"
        result = pipeline.process_v2(path)
        gt = next(r for r in json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
                  if r["id"] == path.stem)
        out = {"clip": clip, "metrics": metrics(result, gt), "result": result}
        (ROOT / "results" / f"{path.stem}.windows8.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"clip": clip, **out["metrics"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["004", "006", "002"])
