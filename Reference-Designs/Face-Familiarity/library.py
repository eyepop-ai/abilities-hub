"""The face library: people, their enrolled faces, and every sighting, in SQLite.

    faces      enrolled face-ID vectors, each with a thumbnail; person_id NULL until labeled
    people     named people
    sightings  every recognized walk-by: who (or nobody), how alike, where, when

Matching is nearest neighbor: a face is as familiar as its best match among any ONE
of a person's enrolled faces, not their average, which washes out once a person has
faces with and without glasses, from several angles, in several lights.
"""
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
THUMBNAIL_DIR = DATA_DIR / "thumbnails"
THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)

# Cosine similarity at which a face counts as a known person. 0.25 is where the
# face-ID example in the EyePop docs separates its two returning visitors (0.42, 0.29)
# from different people (at most 0.16). Tune it on your own cameras: lighting,
# distance and angle all move it.
FAMILIARITY_THRESHOLD = float(os.getenv("FAMILIARITY_THRESHOLD", "0.25"))

# Enrolling a sighting names the other sightings of its track within this window.
SAME_TRACK_WINDOW_S = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    source TEXT NOT NULL, seconds REAL NOT NULL, confidence REAL NOT NULL,
    thumbnail TEXT, embedding BLOB NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, track_id INTEGER, seconds REAL NOT NULL,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL, similarity REAL NOT NULL,
    face_id INTEGER REFERENCES faces(id) ON DELETE SET NULL, seen_at REAL NOT NULL,
    thumbnail TEXT, embedding BLOB, enrolled INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY);
"""


@dataclass
class Match:
    person_id: int | None   # None: unknown
    name: str
    similarity: float       # to the nearest enrolled face of the nearest person


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DATA_DIR / "library.db", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")  # the webhook receiver and the UI write at once
    conn.executescript(SCHEMA)
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(sightings)")}
    for column, kind in (("thumbnail", "TEXT"), ("embedding", "BLOB"), ("enrolled", "INTEGER NOT NULL DEFAULT 0")):
        if column not in columns:  # libraries from before it
            conn.execute(f"ALTER TABLE sightings ADD COLUMN {column} {kind}")
    return conn


def _vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


# -- enrolling and labeling --------------------------------------------------------

def add_face(conn, embedding: np.ndarray, *, source: str, seconds: float, confidence: float,
             thumbnail: str | None, person_id: int | None = None) -> int:
    return conn.execute(
        "INSERT INTO faces (person_id, source, seconds, confidence, thumbnail, embedding, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (person_id, source, seconds, confidence, thumbnail, embedding.astype(np.float32).tobytes(), time.time()),
    ).lastrowid


def person_id(conn, name: str) -> int:
    """The person with this name, created if new."""
    conn.execute("INSERT OR IGNORE INTO people (name) VALUES (?)", (name.strip(),))
    return conn.execute("SELECT id FROM people WHERE name = ?", (name.strip(),)).fetchone()["id"]


def assign(conn, face_ids: list[int], person: int | None) -> None:
    conn.executemany("UPDATE faces SET person_id = ? WHERE id = ?", [(person, f) for f in face_ids])


def people(conn) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT p.id, p.name, COUNT(f.id) AS faces FROM people p LEFT JOIN faces f ON f.person_id = p.id"
        " GROUP BY p.id ORDER BY p.name COLLATE NOCASE")]


def faces(conn, person: int | None) -> list[dict]:
    """A person's enrolled faces, or the unlabeled ones."""
    where = "person_id IS NULL" if person is None else "person_id = ?"
    rows = conn.execute(f"SELECT id, person_id, source, seconds, confidence, thumbnail FROM faces"
                        f" WHERE {where} ORDER BY id DESC", () if person is None else (person,))
    return [dict(r) for r in rows]


# -- matching ------------------------------------------------------------------------

def match(conn, embedding: np.ndarray, threshold: float = FAMILIARITY_THRESHOLD) -> Match:
    rows = conn.execute("SELECT f.embedding, p.id, p.name FROM faces f JOIN people p ON p.id = f.person_id").fetchall()
    if not rows:
        return Match(None, "Unknown", 0.0)
    similarities = np.stack([_vector(r["embedding"]) for r in rows]) @ embedding
    best = int(similarities.argmax())
    similarity = round(float(similarities[best]), 3)
    if similarity < threshold:
        return Match(None, "Unknown", similarity)
    return Match(rows[best]["id"], rows[best]["name"], similarity)


def suggest_groups(conn, threshold: float, min_size: int = 2) -> list[list[int]]:
    """Unlabeled faces grouped by likeness, to label many at once. A face joins a group
    only when it is alike to every face already in it, so one borderline face cannot
    chain two different people together."""
    rows = conn.execute("SELECT id, embedding FROM faces WHERE person_id IS NULL ORDER BY confidence DESC").fetchall()
    if not rows:
        return []
    vectors = np.stack([_vector(r["embedding"]) for r in rows])
    similarity = vectors @ vectors.T
    groups: list[list[int]] = []
    for i in range(len(rows)):
        fits = [(similarity[i, g].min(), g) for g in groups]
        fits = [(s, g) for s, g in fits if s > threshold]
        if fits:
            max(fits, key=lambda fit: fit[0])[1].append(i)
        else:
            groups.append([i])
    return [[rows[i]["id"] for i in g] for g in groups if len(g) >= min_size]


# -- sightings -----------------------------------------------------------------------

def add_sighting(conn, *, source: str, track_id: int | None, seconds: float, found: Match,
                 face_id: int | None = None, thumbnail: str | None = None,
                 embedding: np.ndarray | None = None) -> None:
    vector = embedding.astype(np.float32).tobytes() if embedding is not None else None
    conn.execute(
        "INSERT INTO sightings (source, track_id, seconds, person_id, similarity, face_id, seen_at, thumbnail,"
        " embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (source, track_id, seconds, found.person_id, found.similarity, face_id, time.time(), thumbnail, vector),
    )


def enroll_sighting(conn, sighting_id: int, name: str | None) -> tuple[int, int | None]:
    """Add an unknown sighting's face to the library, under a name or unlabeled, and
    give that person to the other unknown sightings of the same track: one track is
    one person. A face the sighting already enrolled is labeled rather than added again.
    The quality bar for automatic enrolling does not apply: someone chose this face.
    Returns the face and the person."""
    s = conn.execute("SELECT * FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
    if s is None or (s["person_id"] is not None and not s["enrolled"]):
        raise ValueError("only an unknown sighting can be enrolled")
    if s["face_id"] is None and s["embedding"] is None:
        raise ValueError("this sighting kept no face-ID vector")
    person = person_id(conn, name) if name and name.strip() else None
    face_id = s["face_id"]
    if face_id is None:
        face_id = add_face(conn, _vector(s["embedding"]), source=s["source"], seconds=s["seconds"],
                           confidence=0.0, thumbnail=s["thumbnail"], person_id=person)
    else:
        assign(conn, [face_id], person)
    conn.execute("UPDATE sightings SET face_id = ?, person_id = ?, enrolled = 1 WHERE id = ?",
                 (face_id, person, sighting_id))
    if s["track_id"] is not None:
        # Track numbers restart when a stream reconnects, so only nearby sightings count.
        same_track = ("source = ? AND track_id = ? AND ABS(seen_at - ?) < ? AND id != ?"
                      " AND (person_id IS NULL OR enrolled = 1)")
        args = (s["source"], s["track_id"], s["seen_at"], SAME_TRACK_WINDOW_S, sighting_id)
        assign(conn, [r["face_id"] for r in conn.execute(
            f"SELECT face_id FROM sightings WHERE {same_track} AND face_id IS NOT NULL", args)], person)
        conn.execute(f"UPDATE sightings SET person_id = ?, enrolled = 1 WHERE {same_track}", (person, *args))
    return face_id, person


def sightings(conn, limit: int = 100) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT s.id, s.source, s.track_id, s.seconds, s.person_id, s.similarity, s.face_id, s.seen_at,"
        " s.enrolled, s.embedding IS NOT NULL OR s.face_id IS NOT NULL AS enrollable,"
        " COALESCE(p.name, 'Unknown') AS name,"
        " COALESCE(s.thumbnail, f.thumbnail) AS thumbnail FROM sightings s"
        " LEFT JOIN people p ON p.id = s.person_id LEFT JOIN faces f ON f.id = s.face_id"
        " ORDER BY s.id DESC LIMIT ?", (limit,))]


def delivered(conn, event_id: str) -> bool:
    """Whether a webhook event was handled already: delivery is at least once."""
    return conn.execute("SELECT 1 FROM events WHERE event_id = ?", (event_id,)).fetchone() is not None


def mark_delivered(conn, event_id: str) -> None:
    conn.execute("INSERT OR IGNORE INTO events (event_id) VALUES (?)", (event_id,))
