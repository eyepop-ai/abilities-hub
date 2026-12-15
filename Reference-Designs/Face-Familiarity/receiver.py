"""On-premise mode: the webhook that an instance's persistent streams deliver to.

The instance runs the Pop on its cameras around the clock and POSTs each event to
this receiver (https://docs.eyepop.ai/platform/outputs). Nothing here holds a
connection to EyePop; only `prediction.selected` events matter, a few per person who
walks by, each carrying a face-ID vector. A stream that records to the instance's
media cache names its recording in each event (`media_id`), and the face's thumbnail
is read from it at the selected frame's timestamp.

    eyepop instance stream start door --url rtsp://192.168.1.20:554/stream1 --pop pop.json \\
      --media-cache-seconds 3600 --output 'webhook=http://192.168.1.50:9099/eyepop,events=prediction.selected+stream.status_changed,header=Authorization:env:FF_WEBHOOK_AUTH'

Started by server.py on WEBHOOK_PORT when WEBHOOK_TOKEN is set. It listens on every
interface, since the instance's container reaches it by the machine's LAN address,
and refuses any request without the token.

A delivery is answered as soon as it is queued: reading a thumbnail can wait seconds
for the media cache to hold the frame, longer than the instance waits for an answer
before it delivers again. One worker handles the queue in order, so a redelivered
event is seen after its first copy and skipped. An event queued when the process
stops is lost.
"""
import hmac
import json
import os
import queue
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import library
from faces import faces_in
from recognize import NO_FRAMES, describe, instance_frames, recognize

WEBHOOK_PORT = int(os.getenv("WEBHOOK_PORT", "9099"))
WEBHOOK_TOKEN = os.getenv("WEBHOOK_TOKEN", "")

STREAM_STATUS: dict[str, str] = {}  # stream -> its last status, for the UI
EVENTS: queue.Queue[dict] = queue.Queue()


def handle(conn, event: dict) -> None:
    """One `eyepop.agent_event.v1` event. Delivery is at least once and retried, so
    an event seen before is skipped."""
    if library.delivered(conn, event["event_id"]):
        return
    stream = event.get("stream_id") or event.get("source_id") or "webhook"
    if event["event_type"] == "stream.status_changed":
        STREAM_STATUS[stream] = event.get("status", "?")
        print(f"[{stream}] {STREAM_STATUS[stream]}")
    elif event["event_type"] == "prediction.selected":
        frames = instance_frames(event["media_id"]) if event.get("media_id") else NO_FRAMES
        for face in faces_in(event["content"]):
            print(f"[{stream}] {describe(face, recognize(conn, face, stream, frames))}")
    library.mark_delivered(conn, event["event_id"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {WEBHOOK_TOKEN}"):
            return self._answer(401)  # any 4xx but 408/429 tells the instance to drop it, not retry
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            events = body if isinstance(body, list) else [body]  # a batched output sends an array
            if not all(isinstance(e, dict) and "event_id" in e and "event_type" in e for e in events):
                raise ValueError("not an agent event")
        except ValueError:
            return self._answer(400)
        for event in events:
            EVENTS.put(event)
        self._answer(204)

    def _answer(self, code: int):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()


def work() -> None:
    with closing(library.connect()) as conn:
        while True:
            event = EVENTS.get()
            try:
                handle(conn, event)
            except Exception as error:  # one bad event must not stop the rest
                print(f"event {event.get('event_id')} failed: {error}")


def start() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", WEBHOOK_PORT), Handler)
    threading.Thread(target=work, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Webhook receiver on port {WEBHOOK_PORT}, for persistent streams' outputs")
