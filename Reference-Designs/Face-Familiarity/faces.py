"""Read face-ID vectors out of predictions, wherever they came from.

A selected prediction (video, camera, or a webhook's `prediction.selected` event)
holds one person with at most one face nested under it. A photo's prediction holds
every person in it. Both come out as `Face` records.
"""
from dataclasses import dataclass

import numpy as np

# Enrollment is stricter than recognition: an enrolled face stands for a person from
# then on. 0.9 and 80 px wide are the bar the face-ID example in the EyePop docs uses.
ENROLL_MIN_CONFIDENCE = 0.9
ENROLL_MIN_WIDTH_PX = 80


@dataclass
class Face:
    embedding: np.ndarray            # 512 floats, L2-normalized
    confidence: float                # the face detector's
    box: tuple[float, float, float, float]  # x, y, width, height of the face, in source pixels
    seconds: float = 0.0             # the frame it was seen on
    timestamp: int = 0               # the same, in nanoseconds
    track_id: int | None = None      # the person's track, on video

    @property
    def enrollable(self) -> bool:
        return self.confidence >= ENROLL_MIN_CONFIDENCE and self.box[2] >= ENROLL_MIN_WIDTH_PX


def _embedding(obj: dict) -> np.ndarray | None:
    for raw in obj.get("raw") or []:
        for tensor in raw.get("tensors") or []:
            if tensor.get("name") == "embedding":
                vector = np.asarray(tensor["data"][0], dtype=np.float32)
                return vector / (np.linalg.norm(vector) or 1.0)  # face-ID vectors are not normalized
    return None


def faces_in(prediction: dict) -> list[Face]:
    """Every person -> face -> face-ID vector in a prediction. A person whose face
    was not clear enough to embed yields nothing."""
    faces = []
    for person in prediction.get("objects") or []:
        for face in person.get("objects") or []:
            embedding = _embedding(face)
            if embedding is None:
                continue
            faces.append(Face(
                embedding=embedding,
                confidence=face.get("confidence", 0.0),
                box=(face["x"], face["y"], face["width"], face["height"]),
                seconds=prediction.get("seconds", 0.0),
                timestamp=prediction.get("timestamp", 0),
                track_id=person.get("trackId"),
            ))
    return faces
