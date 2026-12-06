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
    overlap = [u for u in units if u["voices"] == 2]
    assert len(overlap) == 1 and overlap[0]["kind"] == "short_overlap"
    assert abs(overlap[0]["end"] - overlap[0]["start"] - 0.2) < 1e-8
    assert all("B" not in u["speakers"] for u in units if u["kind"] == "solo")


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


def test_same_word_from_two_people_is_preserved_and_flagged():
    words = [word("that", 0.5, 0.7, 0, 1.0), word("was", 0.7, 0.9, 0, 1.0),
             word("that", 0.52, 0.71, 1, 0.4), word("would", 0.72, 0.9, 1, 0.4)]
    dropped = []
    kept = pipeline.clean_separated(words, dropped)
    assert [w["text"] for w in kept if w["track"] == 1] == ["that", "would"]
    assert not dropped and "przeciek" in kept[2]["reasons"][0]


def test_quiet_thank_you_is_not_deleted_by_blacklist():
    words = [word("Thank", 0.2, 0.4, 1, 0.1), word("you.", 0.4, 0.6, 1, 0.1), word("Great", 0.2, 0.6, 0, 1.0)]
    dropped = []
    kept = pipeline.clean_separated(words, dropped)
    assert len(kept) == 3 and not dropped
    assert all(w["reasons"] for w in kept if w["track"] == 1)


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


def test_unknown_tracks_never_form_one_sentence():
    ws = [word("left", 0, .4, 0, 1), word("right", .1, .5, 1, .8),
          word("next", .6, .9, 0, 1, unit=(.5, 1))]
    for w in ws:
        w["speaker"] = "?"
    us = pipeline.utterances(ws)
    assert len(us) == 3
    assert len({u["speaker_label"] for u in us}) == 3
    assert us[0]["overlap_with"] == [us[1]["speaker_label"]]
    pipeline.rename(us, [(0, 1, "A")])
    assert all(u["speaker"] == "?" and "unit" in u["words"][0] for u in us)


def test_low_absolute_similarity_is_rejected_despite_large_margin():
    prof = {"A": {"vec": unit_vec(0)}, "B": {"vec": unit_vec(1)}}
    embs = [.2 * unit_vec(0) + np.sqrt(.96) * unit_vec(2),
            .2 * unit_vec(1) + np.sqrt(.96) * unit_vec(3)]
    out, margin, _ = pipeline.assign_tracks(embs, ("A", "B"), prof)
    assert margin > .1 and out == ["?", "?"]


def test_ambiguous_pair_does_not_discard_clear_third_speaker():
    prof = {s: {"vec": unit_vec(i)} for i, s in enumerate("ABC")}
    mixed = (unit_vec(1) + unit_vec(2)) / np.sqrt(2)
    out, _, _ = pipeline.assign_tracks([unit_vec(0), mixed, mixed], "ABC", prof)
    assert out == ["A", "?", "?"]


def test_short_overlap_keeps_activity_without_micro_asr_jobs():
    from unittest.mock import patch
    audio = np.zeros(32000, np.float32)
    units = pipeline.make_units([(0, 2, "A"), (1, 1.2, "B")], 2)
    work = pipeline.processing_units(units)
    assert len(work) == 1
    assert len(units) == 3 and units[1]["speakers"] == ("A", "B")
    job = pipeline.mixture_jobs(audio, work)[0]
    job["short_overlaps"] = [units[1]]
    with patch.object(pipeline, "EXPERIMENTAL_ROUTING", True), \
            patch.object(pipeline.asr, "transcribe_audio", return_value={"text": "before overlap after"}), \
            patch.object(pipeline.align, "align", return_value=[(.5, .8, .9), (1, 1.2, .9), (1.3, 1.6, .9)]):
        ws = pipeline.run_job(job, "x")
    assert [w["speaker"] for w in ws] == ["A", "?", "A"]
    assert "krotkie nakladanie" in ws[1]["reasons"][0]


def test_duplicate_deletion_requires_waveform_evidence():
    ws = [word("that", .5, .7, 0, 1), word("that", .5, .7, 1, .2)]
    ws[0]["leakage_correlation"], ws[1]["leakage_correlation"] = {1: .96}, {0: .97}
    dropped = []
    kept = pipeline.clean_separated(ws, dropped)
    assert len(kept) == 1 and kept[0]["track"] == 0
    assert "korelacja" in dropped[0]["why"]


def test_context_does_not_add_a_third_person_to_two_voice_separation():
    units = pipeline.make_units([(0, 4, "A"), (0, 4, "B"), (0, 1, "C"), (3, 4, "D")], 4)
    u = next(u for u in units if u["voices"] == 2)
    assert pipeline.context_bounds(u, units, 4, 1) == (1, 3)


def test_context_keeps_successive_solo_speakers_for_asr():
    units = pipeline.make_units([(0, 1, "A"), (1, 2, "B")], 2)
    assert pipeline.context_bounds(units[0], units, 2, .5) == (0, 1.5)


def test_recovery_requires_independent_consistent_evidence():
    from profile_recovery import recover_profiles
    prof = {"A": {"vec": unit_vec(0)}}
    def record(a, e):
        return {"start": a, "end": a + 1, "speakers": ["A", "B"],
                "assigned": ["A", "?"], "levels": [1, .8], "embs": [unit_vec(0), e]}
    r = record(0, unit_vec(1))
    assert not recover_profiles([r], prof)
    assert not recover_profiles([r, record(.5, unit_vec(1))], prof)
    assert not recover_profiles([r, record(2, unit_vec(2))], prof)
    got = recover_profiles([r, record(2, unit_vec(1))], prof)
    assert got["B"]["source"] == "separated_consensus" and got["B"]["evidence_count"] == 2
    order, _, reasons = pipeline.assign_tracks([unit_vec(0), unit_vec(1)], ["A", "B"], dict(prof, **got))
    assert order == ["A", "B"] and "profil z separacji" in reasons[1]
    assert not recover_profiles([record(0, unit_vec(0)), record(2, unit_vec(0))], prof)


def test_estimated_word_times_make_utterance_uncertain():
    from unittest.mock import patch
    job = {"audio": np.zeros(16000, np.float32), "offset": 0, "core": (0, 1), "speaker": "A",
           "source": "solo", "reason": "", "track": 0, "level": 1}
    with patch.object(pipeline.asr, "transcribe_audio", return_value={"text": "hello"}), \
            patch.object(pipeline.align, "align", return_value=[(0, 1, None)]):
        us = pipeline.utterances(pipeline.run_job(job, "x"))
    assert us[0]["uncertain"] and "szacowany" in us[0]["reason"]


def test_asr_cache_follows_actual_pcm_not_track_position():
    import tempfile
    from unittest.mock import patch
    import asr
    a, b = np.zeros(1600, np.float32), np.full(1600, .1, np.float32)
    with tempfile.TemporaryDirectory() as temp, patch.object(asr, "CACHE", Path(temp)), \
            patch.object(asr, "_post", side_effect=[{"text": "one"}, {"text": "two"}]) as post:
        assert asr.transcribe_audio(a, 16000, "same")["text"] == "one"
        assert asr.transcribe_audio(b, 16000, "same")["text"] == "two"
        assert asr.transcribe_audio(a, 16000, "different")["text"] == "one"
        assert post.call_count == 2


def test_quote_uses_word_boundaries_and_never_joins_unknown_voices():
    import qa
    ws = [word("hello", 0, .4, 0, 1), word("world", 4, 4.5, 0, 1)]
    seg = {"speaker": "A", "text": "hello world", "start": 0, "end": 10,
           "uncertain": False, "words": ws}
    hit = qa.find_quote("world", [seg])
    assert (hit["start"], hit["end"]) == (4, 4.5)
    unknown = [dict(seg, speaker="?", text="alpha", stream_id="u1", words=[]),
               dict(seg, speaker="?", text="beta", stream_id="u2", words=[])]
    assert qa.find_quote("alpha beta", unknown, min_score=95) is None
    assert qa.find_quote("", [seg]) is None


def test_evaluation_matches_simultaneous_words_once_without_order_bias():
    from verify_v23 import timed_word_metrics
    ref = [{"text": "hello", "mid": 1, "speaker": "A", "overlap": True},
           {"text": "world", "mid": 1, "speaker": "B", "overlap": True}]
    res = {"segments": [{"words": [word("world", .8, 1.2, 1, 1),
                                     word("hello", .8, 1.2, 0, 1),
                                     word("hello", .8, 1.2, 0, 1)]}]}
    score = timed_word_metrics(ref, res, {"A": "A", "B": "B"})
    assert score["matched_words"] == 2 and score["word_recall"] == 1
    assert score["correct_word_and_speaker_recall"] == 1 and score["word_precision"] == .6667


def test_stable_routing_retains_short_overlap_in_separate_diagnostics():
    turns = [(0, 2, "A"), (1, 1.2, "B")]
    exact = pipeline.make_units(turns, 2)
    stable = pipeline.make_units(turns, 2, legacy=True)
    assert len(stable) == 1 and stable[0]["speakers"] == ("A",)
    assert exact[1]["voices"] == 2 and exact[1]["kind"] == "short_overlap"


def test_stable_filter_preserves_removed_candidates_in_diagnostics():
    ws = [word("Thank", .2, .4, 1, .1), word("you", .4, .6, 1, .1), word("Great", .2, .6, 0, 1)]
    dropped = []
    kept = pipeline.clean_separated(ws, dropped, conservative=False)
    assert len(kept) == 1 and len(dropped) == 2
    assert all("heurystyka" in w["why"] for w in dropped)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK ", t.__name__)
    print(f"{len(tests)} testow zaliczonych")
