"""Conservative inference-time profile recovery; no training or reference labels.

A single leftover track is only a candidate, never sufficient to identify a voice.
Require agreement in two disjoint intervals with confidently identified partners.
"""
import numpy as np


def recover_profiles(records, profiles, min_similarity=0.75):
    candidates = {}
    for r in records:
        missing = [s for s in r["speakers"] if s not in profiles]
        unknown = [i for i, s in enumerate(r["assigned"]) if s == "?"]
        known = [s for s in r["speakers"] if s in profiles]
        if (len(missing) != 1 or len(unknown) != 1 or not known
                or set(r["assigned"]) - {"?"} != set(known)
                or r["end"] - r["start"] < 0.75):
            continue
        i = unknown[0]
        e = r["embs"][i]
        if r["levels"][i] < 0.3 or np.linalg.norm(e) < 0.9:
            continue
        if any(float(r["embs"][j] @ profiles[s]["vec"]) < 0.45
               for j, s in enumerate(r["assigned"]) if s != "?"):
            continue  # weakly identified partners cannot establish a new profile
        # A second copy of a known voice is not a new identity.
        if max(float(e @ profiles[s]["vec"]) for s in known) >= 0.65:
            continue
        candidates.setdefault(missing[0], []).append((r, e))
    recovered = {}
    for speaker, items in candidates.items():
        selected = []
        for r, e in sorted(items, key=lambda x: x[0]["start"]):
            if selected and r["start"] < selected[-1][0]["end"]:
                continue
            if all(float(e @ prev) >= min_similarity for _, prev in selected):
                selected.append((r, e))
        if len(selected) < 2:
            continue
        v = np.mean([e for _, e in selected], axis=0)
        recovered[speaker] = {"vec": v / (np.linalg.norm(v) + 1e-9),
                              "sec": sum(r["end"] - r["start"] for r, _ in selected),
                              "source": "separated_consensus", "evidence_count": len(selected)}
    return recovered
