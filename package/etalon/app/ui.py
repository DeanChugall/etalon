"""Etalon in the browser:  etalon ui

A small web server on this computer only (127.0.0.1) and one page. Everything the command line does
can be done on the page: lay a recording, lay a dataset, make the bank of a language. Nothing leaves
the computer; the page has no outside fonts, scripts or trackers.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import threading
import uuid
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..audio.reading import read_sound
from ..config import SAMPLE_RATE
from ..errors import EtalonError
from ..laying import align, fit_limit
from ..output import FORMATS, save
from ..soundbank import bank_file, list_banks, remove_bank
from ..config import BUNDLED_DATA_DIR, LANGUAGE_NAMES, PACKAGE_BANKS
from ..text import BUILT_IN, MEASURED

_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")
_MIME = {
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "json": "application/json",
    "tsv": "text/tab-separated-values",
}
_AUDIO_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
}
_AUDIO_MIME.update({".opus": "audio/ogg", ".flac": "audio/flac", ".webm": "audio/webm", ".aac": "audio/aac"})


# ------------------------------------------------------------------------------------------------
# jobs: one at a time, each with the lines it prints
# ------------------------------------------------------------------------------------------------
class _Job:
    def __init__(self, kind: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.state = "running"
        self.line = ""  # the line being printed now (progress)
        self.log: list[str] = []  # the lines that were finished
        self.result = None
        self.error = ""
        self._pending = ""

    def feed(self, text: str) -> None:
        """What the work prints: '\\r' rewrites the line (progress), '\\n' finishes it."""
        self._pending += text
        parts = re.split(r"(\r|\n)", self._pending)
        self._pending = parts.pop()
        for piece, end in zip(parts[0::2], parts[1::2]):
            piece = piece.strip()
            if piece:
                self.line = piece
                if end == "\n":
                    self.log = (self.log + [piece])[-200:]
        if self._pending.strip():
            self.line = self._pending.strip()

    def public(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "line": self.line,
            "log": self.log[-80:],
            "error": self.error,
        }


_jobs: dict[str, _Job] = {}
_job_of_thread: dict[int, _Job] = {}
_one_at_a_time = threading.Lock()
_real_stdout = sys.stdout


class _Stdout(io.TextIOBase):
    """Print as always, except in a thread that works for a job: there the lines go to the job."""

    def write(self, text: str) -> int:
        job = _job_of_thread.get(threading.get_ident())
        if job is None:
            return _real_stdout.write(text)
        job.feed(text)
        return len(text)

    def flush(self) -> None:
        _real_stdout.flush()


def _start(kind: str, work) -> _Job:
    job = _Job(kind)
    _jobs[job.id] = job

    def run() -> None:
        with _one_at_a_time:
            _job_of_thread[threading.get_ident()] = job
            try:
                job.result = work()
                job.state = "done"
            except EtalonError as error:
                job.error, job.state = str(error), "error"
            except Exception as error:  # the page must be told, whatever went wrong
                job.error, job.state = f"{type(error).__name__}: {error}", "error"
            finally:
                _job_of_thread.pop(threading.get_ident(), None)

    threading.Thread(target=run, daemon=True).start()
    return job


# ------------------------------------------------------------------------------------------------
# the three kinds of work
# ------------------------------------------------------------------------------------------------
_uploads: dict[str, str] = {}
_cut_from: dict[str, np.ndarray] = {}  # the samples of the recording words were last cut from (one at a time)


def _samples_of(path: str) -> np.ndarray:
    """The samples of a recording as Etalon reads them, kept while words are cut from it."""
    if path not in _cut_from:
        _cut_from.clear()
        _cut_from[path] = np.asarray(read_sound(path), dtype="<i2")
    return _cut_from[path]


def _wav(samples: np.ndarray) -> bytes:
    """Samples -> the bytes of a plain 16 kHz mono wav."""
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return out.getvalue()
_work_dir = tempfile.mkdtemp(prefix="etalon-ui-")


def _languages() -> list[dict]:
    known = [
        {"code": code, "name": lang.name, "measured": code in MEASURED, "shared": code != "sr", "own": False}
        for code, lang in BUILT_IN.items()
    ]
    for entry in list_banks():
        if entry.kind == "language":
            # a language whose bank comes with the package (Slovenian, Czech) is not "your bank" on the page
            code = entry.language
            # (also when the user has banks of his own for it beside the one of the package: the language is still Etalon's)
            of_the_package = os.path.dirname(os.path.abspath(entry.path)) == os.path.abspath(BUNDLED_DATA_DIR) or (
                code in PACKAGE_BANKS and os.path.isfile(os.path.join(BUNDLED_DATA_DIR, PACKAGE_BANKS[code] + ".etalon"))
            )
            known.append(
                {
                    "code": code,
                    "name": LANGUAGE_NAMES.get(code, code),
                    "measured": of_the_package and code in MEASURED,
                    "shared": False,
                    "own": not of_the_package,
                }
            )
    return known


def _banks() -> list[dict]:
    """Every bank on this computer, as the page shows it."""
    from . import bank_words

    out = []
    for entry in list_banks():
        # a bank that lies in the package (the parliament's, the Slovenian and the Czech one) comes with Etalon and stays
        of_the_package = entry.kind == "built in" or os.path.dirname(os.path.abspath(entry.path)) == os.path.abspath(BUNDLED_DATA_DIR)  # fmt: skip
        out.append(
            {
                "name": entry.name,
                "kind": entry.kind,
                "language": entry.language,
                "languages": entry.languages,
                "what": bank_words.what_it_is(entry),
                "facts": bank_words.facts(entry),
                "licence": bank_words.licence(entry),
                "note": bank_words.note(entry),
                "letters": entry.letters,
                "check": bank_words.check(entry),
                "poor": (entry.info.get("check") or {}).get("verdict") == "poor",
                "kept_as": bank_words.kept_as(entry),
                "problem": "" if entry.usable else entry.problem,
                # the same, piece by piece, for the card of the bank on the page
                "badge": (
                    "Comes with Etalon"
                    if of_the_package
                    else f"First bank of {entry.language}" if entry.kind == "language" else "One more bank"
                ),
                "codes": entry.languages.split(", "),
                "use": f"--lang {entry.language}" + (f" --bank {entry.name}" if entry.kind == "more" else ""),
                "etalons": entry.etalons,
                "made": entry.made,
                "hours": entry.info.get("hours"),
                "rows": entry.info.get("rows"),
                "speakers": entry.info.get("speakers"),
                "source": str(entry.info.get("source") or ""),
                "check_is": (
                    (entry.info.get("check") or {}).get("verdict", "") if entry.kind != "built in" else ""
                ),
                "sha": str(entry.info.get("sha256") or ""),
                "format": entry.file_format,
                "path": entry.path,
                "backup": entry.backup,
                "removable": entry.removable,
            }
        )
    return out


def _lay_recording(body: dict) -> _Job:
    path = _uploads.get(body.get("audio", ""))
    if not path:
        raise EtalonError("the recording did not arrive; choose it again")
    text = str(body.get("text", ""))
    limit = float(body["fit"]) if str(body.get("fit", "")).strip() else None

    def work() -> dict:
        result = align(path, text, slide=body.get("slide") or None, fit=limit, lang=body.get("lang") or None)
        result["audio"] = body["audio"]
        return result

    return _start("recording", work)


def _lay_dataset(body: dict) -> _Job:
    from ..dataset import align_dataset

    out = body.get("out") or os.path.join(_work_dir, "dataset-" + uuid.uuid4().hex[:6])
    return _start(
        "dataset",
        lambda: align_dataset(
            body["source"],
            body["audio_column"],
            body["text_column"],
            body.get("speaker_column") or None,
            out,
            body.get("split") or None,
            int(body.get("limit") or 0),
            body.get("push") or None,
            int(body.get("html") or 20),
            body.get("lang") or None,
        ),
    )


def _make_bank(body: dict) -> _Job:
    from ..dataset import make_language_bank, names_of_a_new_bank

    name, language = names_of_a_new_bank(body.get("lang", ""), body.get("name") or None)  # says why not
    overwrite = bool(body.get("overwrite"))
    if bank_file(name) and not overwrite:
        raise EtalonError(
            f"a bank called '{name}' is there already: tick “Replace it”, or choose another name"
        )

    def work() -> dict:
        path = make_language_bank(
            body.get("sources") or body["source"],
            body.get("lang", ""),
            body["audio_column"],
            body["letters_column"],
            body.get("split") or None,
            float(body.get("hours") or 8),
            body.get("speaker_column") or None,
            overwrite,
            body.get("name") or None,
            body.get("licence") or None,
        )
        made = next((bank for bank in _banks() if bank["name"] == name), {})
        return {
            "file": path,
            "lang": language,
            "name": name,
            "one_more": made.get("kind") == "more",
            "check": made.get("check", ""),
            "poor": made.get("poor", False),
        }

    return _start(
        "bank",
        work,
    )


def _for_page(result: dict) -> dict:
    """A laid recording without the times of its letters (they are in the files to save)."""
    words = [{k: w[k] for k in ("word", "start", "end", "mark", "doubt", "line")} for w in result["words"]]
    return {**{k: v for k, v in result.items() if k not in ("words", "lines", "sound")}, "words": words}


# ------------------------------------------------------------------------------------------------
# the server
# ------------------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    server_version = "Etalon"

    def log_message(self, *_) -> None:  # the terminal stays quiet
        pass

    def _send(
        self, body: bytes, kind: str = "application/json", status: int = 200, headers: dict | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), status=status)

    def _file(self, path: str, kind: str) -> None:
        """A file, in parts if the browser asks for a part (it does, to jump within a recording)."""
        size = os.path.getsize(path)
        first, last = 0, size - 1
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                first = int(match.group(1))
                last = min(size - 1, int(match.group(2))) if match.group(2) else size - 1
            else:
                first = max(0, size - int(match.group(2)))
        with open(path, "rb") as handle:
            handle.seek(first)
            body = handle.read(last - first + 1)
        headers = {"Accept-Ranges": "bytes"}
        if match:
            headers["Content-Range"] = f"bytes {first}-{last}/{size}"
        self._send(body, kind, 206 if match else 200, headers)

    def do_GET(self) -> None:  # noqa: N802 (the name http.server asks for)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                with open(_PAGE, "rb") as handle:
                    self._send(handle.read(), "text/html; charset=utf-8")
            elif url.path == "/api/languages":
                self._json({"languages": _languages(), "fit": fit_limit()})
            elif url.path == "/api/banks":
                self._json({"banks": _banks()})
            elif url.path == "/api/job":
                job = _jobs.get(query.get("id", ""))
                if not job:
                    return self._json({"error": "no such job"}, 404)
                data = job.public()
                if job.state == "done":
                    data["result"] = _for_page(job.result) if job.kind == "recording" else job.result
                self._json(data)
            elif url.path == "/api/audio":
                path = _uploads.get(query.get("id", ""))
                if not path:
                    return self._json({"error": "no such recording"}, 404)
                self._file(
                    path, _AUDIO_MIME.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
                )
            elif url.path == "/api/cut":
                # ONE WORD, CUT TO THE SAMPLE: the very samples Etalon laid the text over, from `from` to `to` seconds, as a small
                # wav. The player of a browser stops a little late and jumps a little off (more so in an mp3); a cut made here
                # holds exactly what the times say - so what is heard is Etalon's cut, not the player's.
                path = _uploads.get(query.get("id", ""))
                if not path:
                    return self._json({"error": "no such recording"}, 404)
                try:
                    start, end = float(query.get("from", "")), float(query.get("to", ""))
                except ValueError:
                    return self._json({"error": "from and to must be seconds"}, 400)
                samples = _samples_of(path)
                first = max(0, min(len(samples), int(round(start * SAMPLE_RATE))))
                after = max(first, min(len(samples), int(round(end * SAMPLE_RATE))))
                self._send(_wav(samples[first:after]), "audio/wav")
            elif url.path == "/api/save":
                job = _jobs.get(query.get("id", ""))
                kind = query.get("format", "")
                if (
                    not job
                    or job.state != "done"
                    or job.kind != "recording"
                    or kind not in FORMATS
                    or kind == "html"
                ):
                    return self._json({"error": "nothing to save"}, 404)
                base = os.path.join(_work_dir, job.id)
                with open(save(job.result, base, (kind,))[0], "rb") as handle:
                    body = handle.read()
                name = re.sub(r"[^\w.-]", "_", query.get("name", "etalon")) + (
                    ".TextGrid" if kind == "textgrid" else "." + kind
                )
                self._send(
                    body,
                    _MIME.get(kind, "text/plain") + "; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'},
                )
            elif url.path == "/api/page":
                job = _jobs.get(query.get("id", ""))
                page = (job.result or {}).get("page") if job and job.state == "done" else None
                if not page or not os.path.isfile(page):
                    return self._json({"error": "no page"}, 404)
                with open(page, "rb") as handle:
                    self._send(handle.read(), "text/html; charset=utf-8")
            elif url.path == "/api/check":
                from ..dataset import check_columns
                from ..text.languages import use_language

                use_language(query.get("lang") or None)
                self._json(
                    check_columns(
                        query.get("source", ""),
                        query.get("audio") or None,
                        query.get("text") or None,
                        query.get("letters") or None,
                    )
                )
            elif url.path == "/api/columns":
                from ..dataset import columns_of

                self._json(
                    {
                        "files": [
                            {"file": path, "columns": cols}
                            for path, cols in columns_of(query.get("source", ""))
                        ]
                    }
                )
            else:
                self._json({"error": "not found"}, 404)
        except EtalonError as error:
            self._json({"error": str(error)}, 400)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            if url.path == "/api/upload":
                name = parse_qs(url.query).get("name", ["recording"])[0]
                extension = os.path.splitext(name)[1].lower()[:6] or ".bin"
                key = uuid.uuid4().hex[:12]
                path = os.path.join(_work_dir, key + extension)
                with open(path, "wb") as handle:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        handle.write(chunk)
                        left -= len(chunk)
                _uploads[key] = path
                return self._json({"id": key})
            body = json.loads(self.rfile.read(length) or b"{}")
            starters = {
                "/api/recording": _lay_recording,
                "/api/dataset": _lay_dataset,
                "/api/bank": _make_bank,
            }
            if url.path == "/api/banks/remove":
                remove_bank(str(body.get("name", "")))
                return self._json({"banks": _banks()})
            if url.path not in starters:
                return self._json({"error": "not found"}, 404)
            self._json(starters[url.path](body).public())
        except (EtalonError, KeyError, ValueError) as error:
            self._json(
                {"error": str(error) if isinstance(error, EtalonError) else f"missing or wrong: {error}"}, 400
            )


def serve(port: int = 8765, open_browser: bool = True) -> None:
    """Start the page on this computer and keep serving until Ctrl+C."""
    sys.stdout = _Stdout()
    server = None
    for candidate in range(port, port + 20):  # the next free port, if this one is taken
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), _Handler)
            break
        except OSError:
            continue
    if server is None:
        raise EtalonError(f"no free port between {port} and {port + 19}")
    address = f"http://127.0.0.1:{server.server_address[1]}"
    _real_stdout.write(f"Etalon is open at {address}   (only this computer can reach it; Ctrl+C stops it)\n")
    _real_stdout.flush()
    if open_browser:
        threading.Timer(0.4, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _real_stdout.write("\nEtalon is closed.\n")
    finally:
        sys.stdout = _real_stdout
        server.server_close()
