"""Testy wykrytych bledow przeplywu (bez modeli, bez API, bez ground truth).
Uruchomienie: python tests/test_pipeline_units.py   (lub pytest)"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")
import align  # noqa: E402
import pipeline  # noqa: E402
import separate  # noqa: E402


def unit_vec(i, n=8):
    v = np.zeros(n)
    v[i] = 1
    return v


def test_three_voices_are_not_treated_as_two():
    """Blad: 3 glosy naraz trafialy do separatora dwuglosowego."""
    turns = [(0, 4, "A"), (1, 3, "B"), (1.5, 2.5, "C")]
    units = pipeline.make_units(turns, 4)
    three = [u for u in units if u["voices"] == 3]
    assert three and all(u["kind"] == "sep" for u in three)  # separator 3-glosowy
    assert all(u["voices"] <= 3 for u in units)


def test_four_voices_marked_unresolved():
    """Blad: brak jawnego oznaczenia, gdy nie ma modelu dla tylu glosow."""
    turns = [(0, 3, "A"), (0.5, 3, "B"), (0.5, 3, "C"), (1, 2, "D")]
    units = pipeline.make_units(turns, 3)
    four = [u for u in units if u["voices"] == 4]
    assert four and all(u["kind"] == "unresolved" and "nierozwiazane" in u["note"] for u in four)


def test_short_overlap_is_recorded_not_lost():
    """Blad: nakladanie < 0.3 s znikalo bez sladu."""
    turns = [(0, 2, "A"), (1.0, 1.2, "B")]
    units = pipeline.make_units(turns, 2)
    assert any("B" in u.get("short_overlap_with", []) for u in units)


def test_assignment_handles_track_order_swap():
    """Kolejnosc sciezek separatora w kolejnych wycinkach jest dowolna."""
    prof = {"A": {"vec": unit_vec(0), "sec": 5}, "B": {"vec": unit_vec(1), "sec": 5}}
    order, margin, _ = pipeline.assign_tracks([unit_vec(1), unit_vec(0)], ("A", "B"), prof)
    assert order == ["B", "A"] and margin > 0.5


def test_low_margin_gives_unknown_speaker():
    """Blad: przy slabych dowodach sciezka i tak dostawala konkretna osobe."""
    prof = {"A": {"vec": unit_vec(0), "sec": 5}, "B": {"vec": unit_vec(1), "sec": 5}}
    e = (unit_vec(0) + unit_vec(1)) / np.sqrt(2)
    order, margin, reasons = pipeline.assign_tracks([e, e], ("A", "B"), prof)
    assert order == ["?", "?"] and all("nieustalony" in r for r in reasons)


def test_missing_profile_gives_unknown_speaker():
    """Blad: osoba bez czystego przykladu glosu dostawala sciezke 'przez eliminacje'."""
    prof = {"A": {"vec": unit_vec(0), "sec": 5}}
    order, _, reasons = pipeline.assign_tracks([unit_vec(0), unit_vec(3)], ("A", "B"), prof)
    assert order == ["A", "?"] and "kandydat: B" in reasons[1]


def test_three_track_assignment():
    prof = {s: {"vec": unit_vec(i), "sec": 5} for i, s in enumerate("ABC")}
    order, margin, _ = pipeline.assign_tracks([unit_vec(2), unit_vec(0), unit_vec(1)], ("A", "B", "C"), prof)
    assert order == ["C", "A", "B"]


def test_separation_keeps_relative_levels(monkeypatch=None):
    """Blad: kazda sciezka byla podglasniana do poziomu mowy (wzmacnianie przecieku i szumu)."""
    import torch

    class Fake:
        def separate_batch(self, x):
            n = x.shape[1]
            loud, quiet = torch.ones(n) * 0.5, torch.ones(n) * 0.05
            return torch.stack([loud, quiet], dim=1).unsqueeze(0)

    separate._models[2] = Fake()
    tracks, levels = separate.separate(np.full(16000, 0.3, np.float32), 2)
    del separate._models[2]
    assert abs(levels[1] - 0.1) < 0.01
    r = np.sqrt(np.mean(tracks ** 2, axis=1))
    assert r[1] / r[0] < 0.2  # cicha sciezka pozostaje cicha


def word(text, s, e, track, level, unit=(0, 2)):
    return {"text": text, "start": s, "end": e, "speaker": "AB"[track], "source": "separated", "score": 0.9,
            "timing": "wyrownany", "level": level, "track": track, "unit": unit, "reasons": []}


def test_leakage_duplicate_removed_from_quieter_track():
    words = [word("that", 0.5, 0.7, 0, 1.0), word("was", 0.7, 0.9, 0, 1.0),
             word("that", 0.52, 0.71, 1, 0.4), word("would", 0.72, 0.9, 1, 0.4)]
    dropped = []
    kept = pipeline.clean_separated(words, dropped)
    assert [w["text"] for w in kept if w["track"] == 1] == ["would"]
    assert dropped and "przeciek" in dropped[0]["why"]


def test_hallucination_on_quiet_track_dropped_and_logged():
    words = [word("Thank", 0.2, 0.4, 1, 0.1), word("you.", 0.4, 0.6, 1, 0.1), word("Great", 0.2, 0.6, 0, 1.0)]
    dropped = []
    kept = pipeline.clean_separated(words, dropped)
    assert [w["text"] for w in kept] == ["Great"] and len(dropped) == 2


def test_estimated_times_are_marked():
    """Czas szacowany (bez modelu wyrownania) musi byc odroznialny od wyrownanego."""
    times = align.estimate(["a", "bb"], 1.0, 2.0)
    assert all(t[2] is None for t in times) and times[0][0] == 1.0 and abs(times[-1][1] - 2.0) < 1e-6


def test_word_times_relative_to_recording_and_context_deduplicated():
    """Czasy slow przesuniete o poczatek wycinka; slowa z kontekstu nie dublowane."""
    orig_t, orig_a = pipeline.asr.transcribe_audio, pipeline.align.align
    pipeline.asr.transcribe_audio = lambda a, sr, k: {"segments": [{"text": "ctx inside"}]}
    pipeline.align.align = lambda a, toks: [(0.1, 0.3, 0.9), (1.0, 1.2, 0.9)]
    try:
        job = {"audio": np.zeros(32000, np.float32), "offset": 10.0, "core": (10.5, 12.0), "speaker": "A",
               "source": "solo", "reason": "", "track": 0, "level": 1.0}
        ws = pipeline.run_job(job, "x")
    finally:
        pipeline.asr.transcribe_audio, pipeline.align.align = orig_t, orig_a
    assert [w["text"] for w in ws] == ["inside"] and ws[0]["start"] == 11.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK ", t.__name__)
    print(f"{len(tests)} testow zaliczonych")
