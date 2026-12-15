"""The Pops: one face-ID chain, used two ways.

VIDEO_POP is the temporal-context Pop from
https://docs.eyepop.ai/platform/temporal-context/example-face-id-from-walk-bys:
people are detected and tracked on every frame, and the face-ID stages run once
per person, on the frame where the face detector sees their face best. It serves
video files, cameras and on-premise streams alike.

PHOTO_POP runs the same face-ID stages on every person of a still image: a photo
never starts a track, so it can never be selected.

    python pop.py > pop.json    # VIDEO_POP for `eyepop instance stream start --pop pop.json`
"""
from eyepop.worker.worker_types import CropForward, InferenceComponent, Pop, SelectForward, TrackingComponent

PERSON_DETECTOR = "eyepop.person.medium:latest"
PERSON_REID = "eyepop.person.reid:latest"
FACE_DETECTOR = "eyepop.person.face.short-range:latest"
# Every vector you compare must come from the same face-ID model: vectors of two
# sizes are not comparable. Re-enroll the library if you change it.
FACE_ID = "eyepop.face-id.large:latest"

# Tracks shorter than this are fragments, never selected.
MIN_TRACK_SECONDS = 2.0
# A person in view is selected 2 s after their track starts, then at most every 2 s
# while a better face turns up, so they are recognized while they are still there.
# None selects each person once, when they leave: the docs' choice for walk-bys.
SELECT_INTERVAL_SECONDS: float | None = 2.0
# Below 0.8 a face is often too small, blurred or turned to embed well, and on
# some cameras it is the back of a head. A person without one clear face gets no
# vector rather than a wrong one.
FACE_CONFIDENCE = 0.8


def face_id_stages(confidence: float = FACE_CONFIDENCE) -> list[InferenceComponent]:
    """Person crop -> the one clear face -> aligned face crop -> 512-dim face-ID vector."""
    return [InferenceComponent(
        ability=FACE_DETECTOR,
        confidenceThreshold=confidence,
        topK=1,
        forward=CropForward(
            # Context around the face embeds better: on the docs' walk-by video, without it a
            # return visit scored 0.10 against its first visit, below two strangers' 0.17 (0.30 with it).
            boxPadding=1.25,
            orientationTargetAngle=-90,  # rotate upright along the eye line
            targets=[InferenceComponent(ability=FACE_ID)],
        ),
    )]


def video_pop(interval_seconds: float | None = SELECT_INTERVAL_SECONDS) -> Pop:
    """With an interval, a person in view is selected every interval while a better
    face turns up, so they are recognized before they leave. Without one (None), each
    person is selected once, when their track ends."""
    return Pop(components=[InferenceComponent(
        ability=PERSON_DETECTOR,
        forward=CropForward(targets=[TrackingComponent(
            reidModel=PERSON_REID,
            forward=SelectForward(
                relevancyModel=FACE_DETECTOR,  # a frame is as relevant as the face in it
                minTrackLengthSeconds=MIN_TRACK_SECONDS,
                intervalSeconds=interval_seconds,
                targets=face_id_stages(),
            ),
        )]),
    )])


VIDEO_POP = video_pop()

PHOTO_POP = Pop(components=[InferenceComponent(
    ability=PERSON_DETECTOR,
    forward=CropForward(targets=face_id_stages()),
)])


if __name__ == "__main__":
    print(VIDEO_POP.model_dump_json(exclude_none=True, indent=2))
