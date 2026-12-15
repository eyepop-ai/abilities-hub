"""On-premise mode: the webhook that an instance's persistent streams deliver to.

The instance runs the Pop on its cameras around the clock and POSTs each event to
this receiver (https://docs.eyepop.ai/platform/outputs). Nothing here holds a
connection to EyePop; only `prediction.selected` events matter, a few per person who
walks by, each carrying a face-ID vector. A stream that records to the instance's
media cache names its recording in each event (`media_id`), and the face's thumbnail
is read from it at the selected frame's timestamp.

    # on one machine RECEIVER_IP is the eyepop Docker network's gateway (README, on-premise mode);
    # the camera url is a placeholder
    eyepop instance stream start door --url rtsp://192.168.1.20:554/stream1 --pop pop.json \\
      --media-cache-seconds 3600 --output "webhook=http://$RECEIVER_IP:9099/eyepop,events=prediction.selected+stream.status_changed,header=Authorization:env:FF_WEBHOOK_AUTH"

Started by server.py on WEBHOOK_PORT when WEBHOOK_TOKEN is set. It listens on every
interface, since the instance's container reaches it by the Docker network's gateway (or
from another host by the machine's LAN address), and refuses any request without the token.

A delivery is answered as soon as it is queued: reading a thumbnail can wait seconds
for the media cache to hold the frame, longer than the instance waits for an answer
before it delivers again. One worker handles the queue in order, so a redelivered
event is seen after its first copy and skipped. An event queued when the process
stops is lost.

It logs, with the time and the stream: each sighting, each change of a stream's
status with the cause the instance gives when one fails (`message`), any other event
but per-frame predictions, an event it failed to handle, and a delivery it refused.
"""
import hmac
import json
import os
import queue
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import library
from faces import faces_in
from recognize import NO_FRAMES, describe, instance_frames, recognize

WEBHOOK_PORT = int(os.getenv("WEBHOOK_PORT", "9099"))
WEBHOOK_TOKEN = os.getenv("WEBHOOK_TOKEN", "")

STREAM_STATUS: dict[str, str] = {}  # stream -> its last status, for the UI
EVENTS: queue.Queue[dict] = queue.Queue()
FAILED = {"error", "preempted"}  # stream statuses that mean it is not watching its camera
PER_FRAME = {"prediction.made", "prediction.tracked"}  # too many to log, if an output sends them


def log(line: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)


def handle(conn, event: dict) -> None:
    """One `eyepop.agent_event.v1` event. Delivery is at least once and retried, so
    an event seen before is skipped."""
    if library.delivered(conn, event["event_id"]):
        return
    stream = event.get("stream_id") or event.get("source_id") or "webhook"
    kind, status, message = event["event_type"], event.get("status"), event.get("message")
    if kind == "stream.status_changed":
        # running, then completed, error, stopped or preempted; a failure says why in `message`
        STREAM_STATUS[stream] = f"{status}: {message}" if message else status or "?"
        log(f"[{stream}] {'STREAM FAILED, ' if status in FAILED else ''}stream {STREAM_STATUS[stream]}")
    elif kind == "prediction.selected":
        frames = instance_frames(event["media_id"]) if event.get("media_id") else NO_FRAMES
        for face in faces_in(event["content"]):
            log(f"[{stream}] {describe(face, recognize(conn, face, stream, frames))}")
    elif kind not in PER_FRAME:  # e.g. track.started, when an output names no events
        log(f"[{stream}] {kind}" + "".join(f" {v}" for v in (event.get("track_id"), status, message) if v))
    library.mark_delivered(conn, event["event_id"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {WEBHOOK_TOKEN}"):
            # any 4xx but 408/429 tells the instance to drop it, not retry
            return self._refuse(401, "no or wrong token in Authorization")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            events = body if isinstance(body, list) else [body]  # a batched output sends an array
            if not all(isinstance(e, dict) and "event_id" in e and "event_type" in e for e in events):
                raise ValueError("not an agent event")
        except ValueError as error:
            return self._refuse(400, f"not agent events ({error})")
        for event in events:
            EVENTS.put(event)
        self._answer(204)

    def _refuse(self, code: int, why: str):
        log(f"refused a delivery from {self.client_address[0]}: {code}, {why}")
        self._answer(code)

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
                log(f"[{event.get('stream_id') or '?'}] {event.get('event_type')} {event.get('event_id')} failed: {error!r}")


def start() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", WEBHOOK_PORT), Handler)
    threading.Thread(target=work, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"Webhook receiver on port {WEBHOOK_PORT}, for persistent streams' outputs")
