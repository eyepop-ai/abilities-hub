"""The library UI on http://localhost:8090, the /watch webcam page, and the
on-premise webhook receiver.

    python server.py

Label enrolled faces into people, add photos and videos to enroll, and follow the
sightings that client.py, /watch and the webhook receiver record. The UI has no login
and listens on localhost only; the receiver (receiver.py) starts when WEBHOOK_TOKEN is set.

/watch streams the browser's webcam over WebRTC with the EyePop Node SDK, to EyePop's
cloud, or with WATCH_MODE=instance to the on-premise instance at INSTANCE_URL. The page
draws the live predictions and posts each selected one here, with its face's thumbnail
when the source is recorded (MEDIA_CACHE_SECONDS). In cloud mode the page gets a
short-lived token from /api/eyepop-token; the API key never leaves this process.
"""
import base64
import json
import os
import re
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()

import library  # noqa: E402
import receiver  # noqa: E402
from client import MEDIA_CACHE_SECONDS, predictions  # noqa: E402
from faces import faces_in  # noqa: E402
from pop import video_pop  # noqa: E402
from recognize import INSTANCE_URL, GivenFrame, describe, enroll, recognize  # noqa: E402

PORT = int(os.getenv("PORT", "8090"))  # an on-premise instance has 8080
EYEPOP_URL = os.getenv("EYEPOP_URL", "https://compute.eyepop.ai").rstrip("/")
WATCH_MODE = os.getenv("WATCH_MODE", "cloud")  # or "instance"
STATIC = Path(__file__).parent / "static"
UPLOADS = library.DATA_DIR / "uploads"
ENROLLING: dict[str, str] = {}  # upload -> its status, for the UI


_token: dict = {"access_token": None, "expires_at": 0.0}


def eyepop_token() -> str:
    """A short-lived bearer token for the browser, exchanged for the API key."""
    if _token["access_token"] and _token["expires_at"] > time.time() + 300:
        return _token["access_token"]
    account = os.getenv("EYEPOP_ACCOUNT_UUID")
    query = f"?{urlencode({'account_uuid': account})}" if account else ""
    request = Request(f"{EYEPOP_URL}/v1/auth/authenticate{query}", method="POST",
                      headers={"Authorization": f"Bearer {os.environ['EYEPOP_API_KEY']}"})
    with urlopen(request, timeout=15) as answer:
        token = json.loads(answer.read())
    _token.update(access_token=token["access_token"], expires_at=time.time() + token["expires_in"])
    return _token["access_token"]


def watch_config() -> dict:
    """What /watch connects to, and the Pop it runs."""
    instance = WATCH_MODE == "instance"
    return {"mode": WATCH_MODE, "eyepopUrl": INSTANCE_URL if instance else EYEPOP_URL,
            "pop": json.loads(video_pop().model_dump_json(exclude_none=True)),
            "mediaCacheSeconds": MEDIA_CACHE_SECONDS or None}


def selected(conn, body: dict) -> list[dict]:
    """A selected prediction from /watch, with the thumbnail the page read from its
    recording, if any."""
    jpeg = base64.b64decode(body["thumbnail"]) if body.get("thumbnail") else None
    sightings = []
    for face in faces_in(body["prediction"]):
        found = recognize(conn, face, "webcam", GivenFrame(jpeg))
        print(f"[webcam] {describe(face, found)}")
        sightings.append({"name": found.name if found.person_id else None,
                          "similarity": round(found.similarity, 2), "seconds": round(face.seconds, 1)})
    return sightings


def enroll_upload(path: Path) -> None:
    ENROLLING[path.name] = "enrolling"
    try:
        with closing(library.connect()) as conn:
            added = 0
            for prediction, frames in predictions(str(path)):
                for face in faces_in(prediction):
                    added += enroll(conn, face, path.name, frames) is not None
        ENROLLING[path.name] = f"{added} face(s) enrolled"
    except Exception as e:
        ENROLLING[path.name] = f"failed: {e}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, content_type: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200):
        self._send(code, json.dumps(payload).encode())

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        with closing(library.connect()) as conn:
            if url.path == "/":
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html")
            elif url.path == "/watch":
                self._send(200, (STATIC / "watch.html").read_bytes(), "text/html")
            elif url.path == "/eyepop.min.js":
                self._send(200, (STATIC / "eyepop.min.js").read_bytes(), "text/javascript")
            elif url.path == "/api/watch":
                self._json(watch_config())
            elif url.path == "/api/eyepop-token":
                self._json({"access_token": eyepop_token()})
            # Any plain file name in the thumbnail folder: no "/" so it cannot leave it, and
            # names written by other tools (e.g. "<video>_<seconds>s_<hash>.jpg") are served too.
            elif m := re.fullmatch(r"/thumbnail/([\w.-]+\.jpg)", url.path, re.ASCII):
                path = library.THUMBNAIL_DIR / m[1]
                self._send(200, path.read_bytes(), "image/jpeg") if path.exists() else self._json({}, 404)
            elif url.path == "/api/people":
                self._json(library.people(conn))
            elif url.path == "/api/faces":  # ?person=<id>, or unlabeled without
                self._json(library.faces(conn, int(query["person"]) if "person" in query else None))
            elif url.path == "/api/groups":
                threshold = float(query.get("threshold", library.FAMILIARITY_THRESHOLD))
                self._json(library.suggest_groups(conn, threshold))
            elif url.path == "/api/status":
                self._json({"sightings": library.sightings(conn), "streams": receiver.STREAM_STATUS,
                            "enrolling": ENROLLING, "threshold": library.FAMILIARITY_THRESHOLD})
            else:
                self._json({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with closing(library.connect()) as conn:
            if self.path == "/api/assign":  # {face_ids, name}; no name unlabels them
                person = library.person_id(conn, body["name"]) if body.get("name") else None
                library.assign(conn, body["face_ids"], person)
                self._json({"person_id": person})
            elif self.path == "/api/enroll":  # {filename, data: base64}
                UPLOADS.mkdir(parents=True, exist_ok=True)
                path = UPLOADS / Path(body["filename"]).name
                path.write_bytes(base64.b64decode(body["data"]))
                threading.Thread(target=enroll_upload, args=(path,), daemon=True).start()
                self._json({"enrolling": path.name})
            elif self.path == "/api/selected":  # {prediction, thumbnail: base64 JPEG or null}
                self._json({"sightings": selected(conn, body)})
            else:
                self._json({}, 404)


if __name__ == "__main__":
    if receiver.WEBHOOK_TOKEN:
        receiver.start()
    else:
        print("Webhook receiver off: set WEBHOOK_TOKEN in .env to receive an instance's streams")
    print(f"Open http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
