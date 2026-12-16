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
    thumbnail TEXT);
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
    # A library from before sightings kept their own thumbnail.
    if "thumbnail" not in {c["name"] for c in conn.execute("PRAGMA table_info(sightings)")}:
        conn.execute("ALTER TABLE sightings ADD COLUMN thumbnail TEXT")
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
                 face_id: int | None = None, thumbnail: str | None = None) -> None:
    conn.execute(
        "INSERT INTO sightings (source, track_id, seconds, person_id, similarity, face_id, seen_at, thumbnail)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (source, track_id, seconds, found.person_id, found.similarity, face_id, time.time(), thumbnail),
    )


def sightings(conn, limit: int = 100) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT s.*, COALESCE(p.name, 'Unknown') AS name, COALESCE(s.thumbnail, f.thumbnail) AS thumbnail"
        " FROM sightings s"
        " LEFT JOIN people p ON p.id = s.person_id LEFT JOIN faces f ON f.id = s.face_id"
        " ORDER BY s.id DESC LIMIT ?", (limit,))]


def delivered(conn, event_id: str) -> bool:
    """Whether a webhook event was handled already: delivery is at least once."""
    return conn.execute("SELECT 1 FROM events WHERE event_id = ?", (event_id,)).fetchone() is not None


def mark_delivered(conn, event_id: str) -> None:
    conn.execute("INSERT OR IGNORE INTO events (event_id) VALUES (?)", (event_id,))
