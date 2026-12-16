"""Turn faces into library entries and sightings. Every transport ends here.

`enroll` adds a face to the library for a person to label. `recognize` matches a
walk-by against the library and records the sighting; an unknown face with a clear
view is enrolled as well, unlabeled, so a returning stranger can be labeled later.
The client (client.py), the webhook receiver (receiver.py) and the browser's /watch
page (server.py) all call these, each with the frames it can cut a thumbnail from.
"""
import os
import uuid
from typing import Callable
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import cv2

import library
from faces import Face

INSTANCE_URL = os.getenv("INSTANCE_URL", "http://127.0.0.1:8080").rstrip("/")
THUMBNAIL_WIDTH = 320
# A selection can arrive before the media cache holds its frame; a read waits up to this
# long for it (the most the media cache allows) instead of answering 425 Too Early.
FRAME_WAIT_MS = 10_000


def pixels(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """A face box in whole pixels: a thumbnail shows the face as it was detected, unpadded."""
    x, y, w, h = box
    return int(max(0, x)), int(max(0, y)), round(w), round(h)


def save_thumbnail(jpeg: bytes) -> str:
    name = f"{uuid.uuid4().hex[:12]}.jpg"
    (library.THUMBNAIL_DIR / name).write_bytes(jpeg)
    return name


class Frames:
    """Where a face's thumbnail comes from. The base has none."""

    def thumbnail(self, face: Face) -> str | None:
        return None


class FileFrames(Frames):
    """Thumbnails cut from a local video or photo, at the selected frame."""

    def __init__(self, path: str):
        self.path = path

    def thumbnail(self, face: Face) -> str | None:
        capture = cv2.VideoCapture(self.path)  # a photo reads as a one-frame video
        capture.set(cv2.CAP_PROP_POS_MSEC, face.seconds * 1000)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            return None
        x, y, w, h = pixels(face.box)
        ok, jpeg = cv2.imencode(".jpg", frame[y:y + h, x:x + w])
        return save_thumbnail(jpeg.tobytes()) if ok else None


class RecordedFrames(Frames):
    """Thumbnails read from a recording in a media cache, by the selected frame's
    timestamp: a camera's frame is gone by the time its selection arrives, but the
    source's recording keeps it. `read(timestamp_ns, bbox)` returns the cropped JPEG."""

    def __init__(self, read: Callable[[int, tuple[int, int, int, int]], bytes]):
        self.read = read

    def thumbnail(self, face: Face) -> str | None:
        try:
            return save_thumbnail(self.read(face.timestamp, pixels(face.box)))
        except Exception as e:  # expired, or no recording: the sighting stands without a picture
            print(f"no thumbnail: {e}")
            return None


def instance_frames(media_id: str) -> RecordedFrames:
    """A recording on the on-premise instance on this machine, which answers a local
    request without credentials."""
    def read(timestamp_ns: int, bbox: tuple[int, int, int, int]) -> bytes:
        query = urlencode({"timestamp": timestamp_ns, "bbox": ",".join(map(str, bbox)), "maxWidth": THUMBNAIL_WIDTH,
                       "wait": FRAME_WAIT_MS})
        with urlopen(f"{INSTANCE_URL}/media/{quote(media_id, safe='')}/frame?{query}", timeout=15) as answer:
            return answer.read()
    return RecordedFrames(read)


class GivenFrame(Frames):
    """A thumbnail the browser already read from its recording."""

    def __init__(self, jpeg: bytes | None):
        self.jpeg = jpeg

    def thumbnail(self, face: Face) -> str | None:
        return save_thumbnail(self.jpeg) if self.jpeg else None


NO_FRAMES = Frames()


def enroll(conn, face: Face, source: str, frames: Frames = NO_FRAMES,
           thumbnail: str | None = None) -> int | None:
    if not face.enrollable:
        return None
    return library.add_face(conn, face.embedding, source=source, seconds=face.seconds,
                            confidence=face.confidence, thumbnail=thumbnail or frames.thumbnail(face))


def recognize(conn, face: Face, source: str, frames: Frames = NO_FRAMES) -> library.Match:
    """Match a face and record the sighting, with its own thumbnail whoever it is; an
    unknown face that is clear enough is also enrolled, with the same thumbnail."""
    found = library.match(conn, face.embedding)
    thumbnail = frames.thumbnail(face)
    face_id = enroll(conn, face, source, frames, thumbnail) if found.person_id is None else None
    library.add_sighting(conn, source=source, track_id=face.track_id, seconds=face.seconds,
                         found=found, face_id=face_id, thumbnail=thumbnail)
    return found


def describe(face: Face, found: library.Match) -> str:
    who = found.name if found.person_id else "unknown"
    return f"{face.seconds:8.2f}s  person #{face.track_id or '-':<4} {who:<20} similarity {found.similarity:.2f}"

