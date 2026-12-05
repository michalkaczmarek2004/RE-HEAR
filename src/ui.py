import hashlib
import threading
import time
from pathlib import Path

import streamlit as st

from config import CACHE, DATA
from diarize import model
from merge import process
from qa import ask, find_quote, report

st.set_page_config(page_title="RE:HEAR", layout="wide")
st.title("RE:HEAR")


@st.cache_resource(show_spinner=False)
def preload_model():
    """Laduje model w tle raz na uruchomienie serwera."""
    thread = threading.Thread(target=model, daemon=True)
    thread.start()
    return thread


@st.cache_data(show_spinner=False, max_entries=20)
def cached_process(path_str, size, mtime, n_speakers):
    return process(Path(path_str), n_speakers)


preload_model()

files = {p.name: p for p in sorted((DATA / "audio").glob("*.wav"))}
upload = st.sidebar.file_uploader("Własny WAV (16 kHz)", type="wav")
if upload:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / upload.name
    path.write_bytes(upload.getvalue())
else:
    path = files[st.sidebar.selectbox("Nagranie", list(files))]
n = st.sidebar.number_input("Liczba mówców (0 = automatycznie)", 0, 10, 0)

key = (str(path), path.stat().st_size, n)
if st.session_state.get("key") != key:
    st.session_state.clear()
    st.session_state.key = key

st.audio(str(path))
if st.button("Przetwórz"):
    t = time.time()
    with st.spinner("Przetwarzanie..."):
        info = path.stat()
        # wlasny plik jest zapisywany przy kazdym odswiezeniu, wiec nie uzywamy jego mtime
        mtime = 0 if upload else info.st_mtime
        content = hashlib.sha256(path.read_bytes()).hexdigest() if upload else mtime
        st.session_state.result = cached_process(str(path), info.st_size, content, n or None)
    st.session_state.total = time.time() - t

if "result" not in st.session_state:
    st.stop()
res = st.session_state.result
segs = res["segments"]
st.caption(f"Nagranie {res['duration']:.0f} s | ASR {res['asr_sec']} s | "
           f"to uruchomienie {st.session_state.total:.1f} s")


def play(start, end):
    st.audio(str(path), start_time=int(start), end_time=int(end) + 1)


tab1, tab2, tab3, tab4 = st.tabs(["Transkrypcja", "Znajdź cytat", "Pytanie", "Raport"])
with tab1:
    search = st.text_input("Szukaj w tekście")
    for i, s in enumerate(segs):
        if search.lower() in s["text"].lower():
            flag = f" ⚠️ {s['reason']}" if s["uncertain"] else ""
            with st.expander(f"#{i} [{s['start']}-{s['end']} s] {s['speaker']}: {s['text']}{flag}"):
                play(s["start"], s["end"])
with tab2:
    quote = st.text_input("Cytat")
    if quote:
        hit = find_quote(quote, segs)
        if hit:
            st.success(f"{hit['speaker']}, {hit['start']}-{hit['end']} s (dopasowanie {hit['score']}%)")
            if hit["uncertain"]:
                st.warning("Wynik niepewny - sprawdź odsłuchem")
            play(hit["start"], hit["end"])
        else:
            st.info("Brak wystarczających danych")
with tab3:
    question = st.text_input("Pytanie o nagranie")
    if st.button("Zapytaj") and question:
        out = ask(question, segs)
        st.write(out["answer"])
        if not out["sources"]:
            st.warning("Brak wskazanego źródła w nagraniu")
        for i in out["sources"]:
            st.write(f"#{i} {segs[i]['speaker']}: {segs[i]['text']}")
            play(segs[i]["start"], segs[i]["end"])
with tab4:
    if st.button("Generuj raport"):
        st.session_state.report = report(segs)
    if "report" in st.session_state:
        st.markdown(st.session_state.report)
        st.download_button("Pobierz", st.session_state.report, "raport.md")
        st.caption("Źródła: numery #n z zakładki Transkrypcja")
        for i, s in enumerate(segs):
            if f"#{i}" in st.session_state.report.replace(",", " ").replace(")", " ").replace("]", " ").replace(".", " ").split():
                st.write(f"#{i} {s['speaker']}")
                play(s["start"], s["end"])
