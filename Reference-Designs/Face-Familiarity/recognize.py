"""Turn faces into library entries and sightings. Every transport ends here.

`enroll` adds a face to the library for a person to label. `recognize` matches a
walk-by against the library and records the sighting; an unknown face with a clear
view is enrolled as well, unlabeled, so a returning stranger can be labeled later.
The client (client.py) and the webhook receiver (server.py) both call these.
"""
import uuid
from pathlib import Path

import cv2

import library
from faces import Face


class FrameReader:
    """Face thumbnails from a local video or photo. A camera has none: by the time a
    selection arrives, its frame has passed."""

    def __init__(self, path: str | None):
        self.path = path if path and Path(path).exists() else None

    def thumbnail(self, face: Face) -> str | None:
        if self.path is None:
            return None
        capture = cv2.VideoCapture(self.path)  # a photo reads as a one-frame video
        capture.set(cv2.CAP_PROP_POS_MSEC, face.seconds * 1000)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            return None
        x, y, w, h = (int(v) for v in face.box)
        pad_x, pad_y = w // 4, h // 4
        crop = frame[max(0, y - pad_y):y + h + pad_y, max(0, x - pad_x):x + w + pad_x]
        name = f"{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(str(library.THUMBNAIL_DIR / name), crop)
        return name


NO_FRAMES = FrameReader(None)


def enroll(conn, face: Face, source: str, frames: FrameReader = NO_FRAMES) -> int | None:
    if not face.enrollable:
        return None
    return library.add_face(conn, face.embedding, source=source, seconds=face.seconds,
                            confidence=face.confidence, thumbnail=frames.thumbnail(face))


def recognize(conn, face: Face, source: str, frames: FrameReader = NO_FRAMES) -> library.Match:
    found = library.match(conn, face.embedding)
    face_id = enroll(conn, face, source, frames) if found.person_id is None else None
    library.add_sighting(conn, source=source, track_id=face.track_id, seconds=face.seconds,
                         found=found, face_id=face_id)
    return found


def describe(face: Face, found: library.Match) -> str:
    who = found.name if found.person_id else "unknown"
    return f"{face.seconds:8.2f}s  person #{face.track_id or '-':<4} {who:<20} similarity {found.similarity:.2f}"

