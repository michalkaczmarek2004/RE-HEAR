import hashlib
import json
import time

import requests

from config import ASR_URL, CACHE, DATA


def transcribe(path):
    CACHE.mkdir(exist_ok=True)
    key = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    out = CACHE / f"{path.stem}.{key}.asr.json"
    if out.exists():  # nie obciazamy wspolnego API drugi raz
        return json.loads(out.read_text(encoding="utf-8"))

    start = time.time()
    for attempt in range(3):
        with open(path, "rb") as f:
            r = requests.post(ASR_URL, files={"file": (path.name, f, "audio/wav")},
                              data={"audio_mode": "raw", "language": "en"}, timeout=120)
        if r.status_code not in (429, 503) or attempt == 2:
            break
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    result = r.json()
    result["processing_sec"] = round(time.time() - start, 2)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    for wav in sorted((DATA / "audio").glob("*.wav")):
        res = transcribe(wav)
        print(f"\n== {wav.stem} ({res['processing_sec']} s)")
        for s in res.get("segments", []):
            print(f"[{s['start']:6.2f}-{s['end']:6.2f}] {s['text'].strip()}")
