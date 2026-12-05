import io
import json
import time

import requests
import soundfile as sf

from config import ASR_URL, CACHE, DATA, file_key


def _post(name, data):
    """Wysyla WAV (bajty) do API ASR z ograniczona liczba ponowien."""
    for attempt in range(4):   # wspolne API bywa przeciazone: 429/502/503/504 -> ponow z przerwa
        r = requests.post(ASR_URL, files={"file": (name, data, "audio/wav")},
                          data={"audio_mode": "raw", "language": "en"}, timeout=120)
        if r.status_code not in (429, 502, 503, 504) or attempt == 3:
            break
        time.sleep(3 * 2 ** attempt)
    r.raise_for_status()
    return r.json()


def transcribe_audio(audio, sr, cache_key):
    """ASR fragmentu nagrania (tablica numpy). Wynik zapamietany pod cache_key."""
    folder = CACHE / "pieces"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{cache_key}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    start = time.time()
    result = _post("piece.wav", buf.getvalue())
    result["processing_sec"] = round(time.time() - start, 2)
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def transcribe(path):
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{path.stem}.{file_key(path)}.asr.json"
    if out.exists():  # nie obciazamy wspolnego API drugi raz
        return json.loads(out.read_text(encoding="utf-8"))

    start = time.time()
    result = _post(path.name, path.read_bytes())
    result["processing_sec"] = round(time.time() - start, 2)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    for wav in sorted((DATA / "audio").glob("*.wav")):
        res = transcribe(wav)
        print(f"\n== {wav.stem} ({res['processing_sec']} s)")
        for s in res.get("segments", []):
            print(f"[{s['start']:6.2f}-{s['end']:6.2f}] {s['text'].strip()}")
