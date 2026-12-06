"""Diaryzacja modelem NVIDIA Nemotron-3-Diarization (gotowe wagi, bez treningu).
Uruchamiany w osobnym srodowisku .venv-nemotron (transformers z GitHuba + huggingface_hub 2.x,
niezgodne z wersjami wymaganymi przez pyannote/speechbrain). Wynik zapisywany do JSON.
Uzycie: python diar_nemotron.py <wav> <wynik.json> <folder_modelu> [prog]"""
import json
import sys
import time


def _ram_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2 ** 20)
    except ImportError:
        return None


def main(wav, out, model_dir, threshold=0.5):
    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        raise SystemExit("Oczekiwany WAV 16 kHz")
    start = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32).eval()
    load_sec = time.time() - start
    start = time.time()
    inputs = processor(audio, sampling_rate=16000)
    with torch.inference_mode():
        logits = model(**inputs).logits
    segs = processor.extract_speaker_dict(logits, inputs.get("attention_mask"), threshold=float(threshold))[0]
    probs = torch.sigmoid(logits[0]).numpy()
    active = (probs > float(threshold)).sum(axis=1)
    data = {
        "full": [[round(float(s["Start"]), 3), round(float(s["End"]), 3), f"N{int(s['Speaker'])}"] for s in segs],
        "sec": round(time.time() - start, 1), "load_sec": round(load_sec, 1),
        "model": "nvidia/Nemotron-3-Diarization", "transformers": transformers.__version__,
        "torch": torch.__version__, "threshold": float(threshold),
        "max_simultaneous": int(active.max()) if len(active) else 0,
        "peak_ram_mb": _ram_mb(),
        "frames_by_simultaneous": {int(k): int(v) for k, v in zip(*np.unique(active, return_counts=True))},
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
