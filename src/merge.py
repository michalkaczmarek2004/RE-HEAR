import soundfile as sf

from asr import transcribe
from diarize import assign_speakers


def process(path, n_speakers=None):
    res = transcribe(path)
    duration = sf.info(str(path)).duration
    segs = []
    for s in res.get("segments", []):
        start, end = max(0.0, s["start"]), min(duration, s["end"])
        if end > start and s["text"].strip():
            segs.append({"start": round(start, 2), "end": round(end, 2), "text": s["text"].strip()})
    for seg, (speaker, short) in zip(segs, assign_speakers(path, segs, n_speakers)):
        seg["speaker"] = speaker
        seg["uncertain"] = short
        seg["reason"] = "krotki fragment lub niepewny mowca" if short else ""
    return {"segments": segs, "asr_sec": res.get("processing_sec"), "duration": duration}
