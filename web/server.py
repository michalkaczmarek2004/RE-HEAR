"""Lokalna strona WWW RE:HEAR (wzorowana na website/web_ui.py).

Analiza dzwieku: obecny przeplyw z katalogu src/ (Nemotron-3-Diarization + separacja + ASR +
wyrownanie slow). Strona najpierw wczytuje ZAPISANE wyniki z cache/ (te same, ktore pokazywala
aplikacja), a liczy tylko nagrania, ktore jeszcze ich nie maja.
Pytania: website/qa.py (GroundedQAClient - odpowiedz z cytatami albo odmowa).

Uruchomienie (w katalogu repozytorium): python -m web.server  [--port 8765] [--no-browser]
Kod strony lezy poza src/, bo pliki src/*.py wchodza do sygnatury zapisanych wynikow."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import sys
import threading
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import config  # noqa: E402
from config import CACHE, DATA, LLM_MODEL, LLM_URL, file_key  # noqa: E402

from .models import ASRResult, Segment  # noqa: E402
from .qa import GroundedQAClient, QAError  # noqa: E402

VERSION = getattr(config, "PIPELINE_VERSION", "v1")   # na galezi main brak - patrz main()
STATIC = Path(__file__).resolve().parent / "static"
AUDIO_DIR = DATA / "audio"
MAX_REQUEST_BYTES = 16 * 1024
MAX_UPLOAD_BYTES = 16 * 2 ** 20          # limit API ASR organizatora
MAX_UPLOAD_SEC = 120.0                   # limit API ASR organizatora
CLIP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
SR = 16000


# ---------- wyniki analizy ----------

def cached_result(path: Path):
    """Najnowszy kompletny zapisany wynik tej wersji przeplywu (do pokazania od razu, zanim
    sprawdzimy w tle, czy pasuje do obecnego kodu i ustawien)."""
    pattern = f"{path.stem}.{file_key(path)}.{VERSION}.*.json"
    for f in sorted(CACHE.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            res = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not res.get("incomplete") and res.get("segments") is not None:
            res["_source"] = f"zapisany wynik: {f.name}"
            return res
    return None


def compute_result(path: Path):
    import merge
    res = merge.process(path)
    res["_source"] = "policzone teraz"
    return res


def label(seg):
    return seg.get("speaker_label") or seg.get("speaker") or "?"


def public_result(res):
    """To, co widzi przegladarka: wypowiedzi, mowcy, ostrzezenia, diagnostyka (bez wektorow)."""
    segs = []
    for i, s in enumerate(res.get("segments", [])):
        segs.append({
            "id": i, "start": s["start"], "end": s["end"], "speaker": s["speaker"],
            "label": label(s), "text": s["text"], "uncertain": bool(s.get("uncertain")),
            "reason": s.get("reason", ""), "overlap_with": s.get("overlap_with", []),
            "separated": bool(s.get("separated")), "timing": s.get("timing", ""),
            "words": [{"t": w["text"], "s": w["start"], "e": w["end"]} for w in s.get("words", [])],
        })
    stages = res.get("stages", {})
    diar = stages.get("diarization", {})
    return {
        "segments": segs, "speakers": res.get("speakers", []), "duration": res.get("duration"),
        "warnings": res.get("warnings", []), "mode": res.get("mode", ""), "diarizer": res.get("diarizer", ""),
        "unit_seconds": res.get("unit_seconds", {}), "unknown_words": res.get("unknown_words", 0),
        "dropped": len(res.get("dropped", [])), "timing": res.get("timing", {}),
        "asr_requests": res.get("asr_requests"), "source": res.get("_source", ""),
        "models": {"diarization": diar.get("model"), "versions": diar.get("versions"),
                   "params": diar.get("params"), "separation": stages.get("separation", {}).get("models"),
                   "alignment": stages.get("alignment", {}).get("model"),
                   "asr": stages.get("asr", {}).get("model")},
    }


# ---------- serwer ----------

class RehearServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, answerer_factory=GroundedQAClient):
        self.answerer_factory = answerer_factory
        self.lock = threading.Lock()
        self.clips: dict[str, Path] = {}
        self.results: dict[str, dict] = {}
        self.status: dict[str, dict] = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rehear")
        super().__init__(address, Handler)
        self.refresh()

    def refresh(self):
        """Wczytuje nowe pliki WAV z data/audio; zapisane wyniki od razu, reszte do kolejki."""
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        for wav in sorted(AUDIO_DIR.glob("*.wav")):
            cid = wav.stem
            with self.lock:
                if cid in self.clips or not CLIP_ID.fullmatch(cid):
                    continue
                self.clips[cid] = wav
            res = cached_result(wav)
            if res is not None:  # pokaz od razu; w tle sprawdz zgodnosc z obecnym kodem
                with self.lock:
                    self.results[cid] = public_result(res)
                    self.status[cid] = {"status": "gotowe", "checking": True}
            self.queue(cid)

    def queue(self, cid):
        with self.lock:
            st = self.status.get(cid, {})
            if st.get("status") in {"w kolejce", "w toku"} or st.get("queued"):
                return
            if cid not in self.results:
                self.status[cid] = {"status": "w kolejce"}
            else:
                st["queued"] = True
        self.executor.submit(self._process, cid)

    def _process(self, cid):
        """merge.process: natychmiast, gdy zapisany wynik pasuje do obecnego kodu; inaczej przelicza.
        Gdy przeliczenie sie nie uda, zostaje poprzedni wynik z ostrzezeniem."""
        with self.lock:
            path = self.clips[cid]
            old = self.results.get(cid)
            if old is None:
                self.status[cid] = {"status": "w toku"}
            else:
                self.status[cid] = {"status": "gotowe", "checking": True, "queued": True}
        try:
            res = public_result(compute_result(path))
            failed = res["mode"].startswith("prosty (")
        except Exception as e:  # blad pokazywany na stronie, bez ukrywania
            res, failed = None, True
            err = f"{type(e).__name__}: {e}"[:500]
        with self.lock:
            if not failed:
                self.results[cid] = res
                self.status[cid] = {"status": "gotowe"}
            elif old is not None:  # zostaje poprzedni wynik, jawnie oznaczony
                why = res["mode"] if res else err
                old["warnings"] = [w for w in old["warnings"] if not w.startswith("Wynik z poprzedniej")] + [
                    "Wynik z poprzedniej wersji kodu - przeliczenie nieudane: " + why[:300]]
                self.status[cid] = {"status": "gotowe", "error": "poprzedni wynik"}
            elif res is not None:
                self.results[cid] = res
                self.status[cid] = {"status": "gotowe", "error": res["mode"]}
            else:
                self.status[cid] = {"status": "blad", "error": err}

    def save_upload(self, filename: str, content: bytes) -> str:
        import numpy as np
        import soundfile as sf
        if not filename or len(filename) > 255 or any(c in filename for c in '/\\:') \
                or Path(filename).suffix.lower() != ".wav":
            raise ValueError("Wgraj plik WAV.")
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._-")[:80]
        if not base:
            raise ValueError("Nazwa pliku musi zawierac litery lub cyfry.")
        try:
            audio, sr = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
        except Exception as e:
            raise ValueError(f"Nie mozna odczytac pliku WAV: {e}") from e
        if len(audio) / sr > MAX_UPLOAD_SEC:
            raise ValueError(f"Nagranie moze miec najwyzej {MAX_UPLOAD_SEC:.0f} s (limit API ASR).")
        audio = audio.mean(axis=1)
        if sr != SR:  # przeplyw wymaga 16 kHz mono - konwersja kopii, oryginal nie jest zapisywany
            import torch
            import torchaudio.functional as F
            audio = F.resample(torch.from_numpy(audio), sr, SR).numpy()
        buf = io.BytesIO()
        sf.write(buf, np.clip(audio, -1, 1), SR, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        for cid in (base, f"{base}_{digest[:8]}"):
            dest = AUDIO_DIR / f"{cid}.wav"
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
                    self.refresh()
                    return cid
                continue
            dest.write_bytes(data)
            self.refresh()
            return cid
        raise ValueError("Nie udalo sie utworzyc unikalnej nazwy nagrania.")


class Handler(BaseHTTPRequestHandler):
    server: RehearServer

    def log_message(self, fmt, *args):  # cisza w konsoli poza bledami
        pass

    def _send(self, status, ctype, body, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode())

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return None, (400, "Nieprawidlowy naglowek Content-Length.")
        if n <= 0 or n > MAX_REQUEST_BYTES:
            return None, (413 if n > 0 else 400, "Nieprawidlowy rozmiar zadania.")
        try:
            return json.loads(self.rfile.read(n).decode("utf-8")), None
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, (400, "Tresc zadania musi byc poprawnym JSON-em.")

    def _clip_result(self, cid):
        with self.server.lock:
            return self.server.results.get(cid)

    # GET
    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", (STATIC / "index.html").read_bytes())
        elif path == "/api/clips":
            self.server.refresh()
            with self.server.lock:
                clips = []
                for cid, wav in self.server.clips.items():
                    r = self.server.results.get(cid) or {}
                    clips.append({"id": cid, **self.server.status.get(cid, {"status": "?"}),
                                  "duration": r.get("duration"), "speakers": len(r.get("speakers", [])),
                                  "diarizer": r.get("diarizer", "")})
            self._json(200, {"clips": clips, "pipeline": VERSION,
                             "diarizer_setting": getattr(config, "DIARIZER", "pyannote/ECAPA")})
        elif path.startswith("/api/clip/"):
            cid = unquote(path[len("/api/clip/"):])
            res = self._clip_result(cid)
            if res is None:
                with self.server.lock:
                    st = self.server.status.get(cid)
                self._json(404 if st is None else 409, {"error": "Brak wyniku.", **(st or {})})
            else:
                self._json(200, res)
        elif path.startswith("/audio/"):
            self._audio(unquote(path[len("/audio/"):]))
        else:
            self._json(404, {"error": "Nie znaleziono zasobu."})

    def _audio(self, cid):
        wav = self.server.clips.get(cid)
        if wav is None:
            return self._json(404, {"error": "Nie znaleziono nagrania."})
        data = wav.read_bytes()
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        if m and (m.group(1) or m.group(2)):  # odtwarzacz przeskakuje do fragmentu - potrzebny Range
            size = len(data)
            if m.group(1):
                a, b = int(m.group(1)), int(m.group(2) or size - 1)
            else:
                a, b = max(0, size - int(m.group(2))), size - 1
            if a >= size or a > b:
                return self._send(416, "text/plain", b"", {"Content-Range": f"bytes */{size}"})
            b = min(b, size - 1)
            return self._send(206, "audio/wav", data[a:b + 1],
                              {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
        self._send(200, "audio/wav", data, {"Accept-Ranges": "bytes"})

    # POST
    def do_POST(self):
        parts = urlsplit(self.path)
        if parts.path == "/api/upload":
            return self._upload(parts.query)
        req, err = self._body()
        if err:
            return self._json(err[0], {"error": err[1]})
        cid = req.get("clip_id") if isinstance(req, dict) else None
        res = self._clip_result(cid) if isinstance(cid, str) else None
        if res is None:
            return self._json(409, {"error": "Nagranie nie jest jeszcze przeanalizowane."})
        if parts.path == "/api/ask":
            self._ask(req, cid, res)
        elif parts.path == "/api/find":
            self._find(req, res)
        else:
            self._json(404, {"error": "Nie znaleziono zasobu."})

    def _ask(self, req, cid, res):
        question = req.get("question")
        if not isinstance(question, str) or not question.strip():
            return self._json(400, {"error": "Wpisz pytanie."})
        # transkrypcja z naszego przeplywu -> format website/models.py
        transcript = ASRResult(
            text=" ".join(s["text"] for s in res["segments"]), language="en", language_probability=None,
            segments=[Segment(s["start"], s["end"], s["text"] + (" [NIEPEWNE]" if s["uncertain"] else ""),
                              [s["label"]]) for s in res["segments"]],
            warnings=res["warnings"])
        try:
            client = self.server.answerer_factory(LLM_URL, LLM_MODEL, api_key="reengineer", timeout=110.0)
            out = client.answer(question, transcript).to_dict()
        except (ValueError, QAError) as e:
            return self._json(502, {"error": f"Nie udalo sie uzyskac odpowiedzi: {e}"})
        out["evidence"] = [dict(ev, speakers=list(ev["speakers"])) for ev in out["evidence"]]
        try:  # zapis jak w website/web_ui.py
            qdir = ROOT / "results" / "qa"
            qdir.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256(question.strip().encode()).hexdigest()[:8]
            (qdir / f"{cid}_{h}.json").write_text(json.dumps({"clip": cid, **out}, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        except OSError:
            pass
        self._json(200, out)

    def _find(self, req, res):
        from qa import find_quote
        quote = req.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            return self._json(400, {"error": "Wpisz cytat."})
        segs = [{"start": s["start"], "end": s["end"], "speaker": s["speaker"], "speaker_label": s["label"],
                 "text": s["text"], "uncertain": s["uncertain"],
                 "words": [{"text": w["t"], "start": w["s"], "end": w["e"]} for w in s["words"]]}
                for s in res["segments"]]
        hit = find_quote(quote, segs)
        self._json(200, {"hit": hit})

    def _upload(self, query):
        names = parse_qs(query).get("filename", [])
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if len(names) != 1 or n <= 0:
            return self._json(400, {"error": "Wybierz jeden plik WAV."})
        if n > MAX_UPLOAD_BYTES:
            return self._json(413, {"error": "Maksymalny rozmiar pliku to 16 MiB."})
        content = self.rfile.read(n)
        try:
            cid = self.server.save_upload(names[0], content)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except OSError as e:
            return self._json(500, {"error": f"Nie mozna zapisac nagrania: {e}"})
        self._json(201, {"id": cid})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lokalna strona RE:HEAR.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if VERSION != "v2.3":
        print(f"UWAGA: w src/ jest wersja {VERSION}, a nie v2.3 z Nemotron. "
              "Przelacz galaz: git checkout two_step_verification", file=sys.stderr)
    try:
        server = RehearServer(("127.0.0.1", args.port))
    except OSError as e:
        print(f"Nie mozna uruchomic serwera: {e}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"RE:HEAR dziala pod adresem {url}  (Ctrl+C - zatrzymanie)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nZatrzymuje strone.")
    finally:
        server.server_close()
        server.executor.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
