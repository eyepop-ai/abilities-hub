"""The library UI on http://localhost:8080, and the on-premise webhook receiver.

    python server.py

Label enrolled faces into people, add photos and videos to enroll, and follow the
sightings that client.py and the webhook receiver record. The UI has no login and
listens on localhost only; the receiver (receiver.py) starts when WEBHOOK_TOKEN is set.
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
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

load_dotenv()

import library  # noqa: E402
import receiver  # noqa: E402
from client import predictions  # noqa: E402
from faces import faces_in  # noqa: E402
from recognize import FrameReader, enroll  # noqa: E402

PORT = int(os.getenv("PORT", "8080"))
STATIC = Path(__file__).parent / "static"
UPLOADS = library.DATA_DIR / "uploads"
ENROLLING: dict[str, str] = {}  # upload -> its status, for the UI
CAMERAS = library.DATA_DIR / "cameras"  # each camera.py writes its status and snapshot here


def cameras() -> list[dict]:
    """What each camera.py last reported, with whether a snapshot exists."""
    found = []
    for path in sorted(CAMERAS.glob("*.json")) if CAMERAS.exists() else []:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        data["has_snapshot"] = path.with_suffix(".jpg").exists()
        found.append(data)
    return found


def enroll_upload(path: Path) -> None:
    ENROLLING[path.name] = "enrolling"
    try:
        with closing(library.connect()) as conn:
            frames, added = FrameReader(str(path)), 0
            for prediction in predictions(str(path)):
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
            elif m := re.fullmatch(r"/thumbnail/([0-9a-f]+\.jpg)", url.path):
                path = library.THUMBNAIL_DIR / m[1]
                self._send(200, path.read_bytes(), "image/jpeg") if path.exists() else self._json({}, 404)
            elif m := re.fullmatch(r"/camera/([A-Za-z0-9_-]+)\.jpg", url.path):
                path = CAMERAS / f"{m[1]}.jpg"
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
                            "cameras": cameras(), "now": time.time(),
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
            elif self.path == "/api/sightings/enroll":  # {sighting_id, name}; no name: unlabeled
                try:
                    face_id, person = library.enroll_sighting(conn, int(body["sighting_id"]), body.get("name"))
                except ValueError as e:
                    self._json({"error": str(e)}, 400)
                else:
                    self._json({"face_id": face_id, "person_id": person})
            elif self.path == "/api/enroll":  # {filename, data: base64}
                UPLOADS.mkdir(parents=True, exist_ok=True)
                path = UPLOADS / Path(body["filename"]).name
                path.write_bytes(base64.b64decode(body["data"]))
                threading.Thread(target=enroll_upload, args=(path,), daemon=True).start()
                self._json({"enrolling": path.name})
            else:
                self._json({}, 404)


if __name__ == "__main__":
    if receiver.WEBHOOK_TOKEN:
        receiver.start()
    print(f"Open http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
