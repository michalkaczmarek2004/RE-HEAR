import threading

import streamlit as st

from config import CACHE, DATA, file_key, pipeline_signature
from merge import process
from qa import ask, find_quote, report

st.set_page_config(page_title="RE:HEAR", layout="wide")


class Store:
    """Wyniki wspolne dla wszystkich kart przegladarki; jeden proces na plik naraz."""

    def __init__(self):
        self.results, self.status, self.locks = {}, {}, {}
        self.guard = threading.Lock()

    def get(self, path):
        key = (str(path), file_key(path), pipeline_signature())
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self.results:
                self.status[path.name] = "w toku"
                try:
                    result = process(path)
                    if not result.get("incomplete"):
                        self.results[key] = result
                    self.status[path.name] = "niekompletne — ponów" if result.get("incomplete") else "gotowe"
                    return result
                except Exception as e:  # np. API ASR niedostepne
                    self.status[path.name] = f"błąd: {e}"
                    raise
            return self.results[key]


@st.cache_resource(show_spinner=False)
def store(signature):
    return Store()


@st.cache_resource(show_spinner=False)
def start_background(_store, names, signature):
    """Po starcie przetwarza w tle wszystkie nagrania z data/audio."""
    def work():
        for name in names:
            _store.status.setdefault(name, "w kolejce")
        for name in names:
            try:
                _store.get(DATA / "audio" / name)
            except Exception:
                pass  # blad widoczny w statusie
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


signature = pipeline_signature()
S = store(signature)
files = {p.name: p for p in sorted((DATA / "audio").glob("*.wav"))}
start_background(S, tuple(files), signature)

st.title("RE:HEAR")
upload = st.sidebar.file_uploader("Własny WAV (16 kHz)", type="wav")
if upload:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / upload.name
    path.write_bytes(upload.getvalue())
elif files:
    path = files[st.sidebar.selectbox("Nagranie", list(files))]
else:
    st.error(f"Brak plików WAV w {DATA / 'audio'}")
    st.stop()


@st.fragment(run_every=3)
def status_panel():
    st.caption("Przetwarzanie w tle")
    icons = {"gotowe": "✅", "w toku": "⏳", "w kolejce": "🕓"}
    for name in files:
        state = S.status.get(name, "w kolejce")
        st.write(f"{icons.get(state, '❌')} {name} — {state}")


with st.sidebar:
    status_panel()

session_key = (str(path), file_key(path), signature)
if st.session_state.get("path") != session_key:
    for k in list(st.session_state):
        if k != "path":
            del st.session_state[k]
    st.session_state.path = session_key

st.audio(str(path))
try:
    with st.spinner("Przetwarzanie nagrania (pierwszy raz może potrwać)..."):
        res = S.get(path)
except Exception as e:
    st.error(f"Nie udało się przetworzyć: {e}")
    st.stop()

segs = res["segments"]
st.caption(f"Nagranie {res['duration']:.0f} s | tryb: {res.get('mode', '-')} | "
           f"mówcy ({res['diarizer']}) {res['diarization_sec'] or 'z pamięci'} s | "
           f"ASR {res['asr_sec']} s | łącznie {res['total_sec']} s")
if res.get("mode", "").startswith("prosty ("):
    st.warning("Nowy algorytm się nie powiódł - pokazuję wynik prostszej metody. " + res["mode"])
for w in res.get("warnings", []):
    st.warning(w)
if res.get("stages"):
    with st.expander("Diagnostyka: modele, parametry, błędy etapów"):
        st.json(res["stages"])
        if res.get("dropped"):
            st.caption(f"Usunięte słowa ({len(res['dropped'])}) - przeciek między ścieżkami lub halucynacje ASR:")
            st.dataframe([{"czas": f"{w['start']}-{w['end']}", "słowo": w["text"], "mówca": w["speaker"],
                           "powód": w["why"]} for w in res["dropped"]], hide_index=True)
if res.get("unit_seconds"):
    us = res["unit_seconds"]
    st.caption(f"Mowa jednej osoby {us.get('solo', 0)} s | 2 głosy naraz (separacja) "
               f"{us.get('sep2', us.get('pair', 0))} s | 3 głosy (separacja) {us.get('sep3', 0)} s | "
               f"krótkie nakładanie bez pewnego przypisania {us.get('short_overlap', 0)} s | "
               f"nierozwiązane {us.get('unresolved', 0)} s | zapytań ASR: {res['asr_requests']} | "
               f"słowa z nieustalonym mówcą: {res.get('unknown_words', 0)}")

st.subheader(f"Wykryci mówcy: {len(res['speakers'])}")
st.dataframe(
    [{"Mówca": s["speaker"], "Czas mowy [s]": s["talk_sec"], "Wypowiedzi": s["utterances"],
      "Słowa": s["words"]} for s in res["speakers"]],
    hide_index=True)
if any(s["words"] == 0 for s in res["speakers"]):
    st.caption("Mówca bez przypisanych słów: diaryzacja wykryła aktywność, ale tekstu nie rozpoznano "
               "lub nie udało się wiarygodnie przypisać go do tej osoby.")
if res.get("unknown_words"):
    st.caption("? [U…] oznacza oddzielną nieustaloną ścieżkę, nie potwierdzoną nową osobę.")


def play(start, end):
    st.audio(str(path), start_time=int(start), end_time=int(end) + 1)


tab1, tab2, tab3, tab4 = st.tabs(["Transkrypcja", "Znajdź cytat", "Pytanie", "Raport"])
with tab1:
    c1, c2 = st.columns([3, 1])
    search = c1.text_input("Szukaj w tekście")
    who = c2.selectbox("Mówca", ["wszyscy"] + [s["speaker"] for s in res["speakers"]]
                      + (["?"] if res.get("unknown_words") else []))
    n_unc = sum(s["uncertain"] for s in segs)
    st.caption(f"{len(segs)} wypowiedzi, niepewnych: {n_unc} (⚠️ — sprawdź odsłuchem)")
    for i, s in enumerate(segs):
        if search.lower() in s["text"].lower() and who in ("wszyscy", s["speaker"]):
            flag = f" ⚠️ {s['reason']}" if s["uncertain"] else ""
            if s.get("overlap_with"):
                flag = f" ⟂ równocześnie z {', '.join(s['overlap_with'])}" + flag
            with st.expander(f"#{i} [{s['start']}-{s['end']} s] {s.get('speaker_label', s['speaker'])}: {s['text']}{flag}"):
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
        cited = st.session_state.report
        for ch in ",.)]":
            cited = cited.replace(ch, " ")
        for i, s in enumerate(segs):
            if f"#{i}" in cited.split():
                st.write(f"#{i} {s['speaker']}")
                play(s["start"], s["end"])
