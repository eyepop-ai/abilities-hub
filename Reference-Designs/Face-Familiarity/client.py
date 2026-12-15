"""Client mode: this process holds the EyePop connection and receives the predictions.

    python client.py enroll photo.jpg team-walkthrough.mp4   # faces to label in the UI
    python client.py watch lobby.mp4                         # recognize walk-bys in a video
    python client.py watch rtsps://camera.example.com/s1     # ... or on a camera, until Ctrl-C
    python client.py watch rtsp://... --interval 5           # ... before people leave the frame

Video runs the temporal-context Pop (pop.py): EyePop tracks every person on every
frame and returns one selected prediction per person, so this client only asks for
`prediction.selected` and handles a handful of events instead of every frame.
A camera must be reachable from the internet: EyePop's cloud fetches its URL. For a
camera on your own network, camera.py relays it to the cloud from this machine; for
cameras that should run unattended, see the on-premise mode in README.md. A file gives
thumbnails from itself; a camera gives them when MEDIA_CACHE_SECONDS asks EyePop to
record it, where its pipeline API has a media cache.
"""
import argparse
import mimetypes
import os

from dotenv import load_dotenv
from eyepop import EyePopSdk

load_dotenv()

import library  # noqa: E402  (after load_dotenv: reads its settings from the environment)
from faces import faces_in  # noqa: E402
from pop import PHOTO_POP, video_pop  # noqa: E402
from recognize import THUMBNAIL_WIDTH, FileFrames, Frames, RecordedFrames, describe, enroll, recognize  # noqa: E402

MEDIA_CACHE_SECONDS = int(os.getenv("MEDIA_CACHE_SECONDS") or 0)


def is_photo(source: str) -> bool:
    return (mimetypes.guess_type(source)[0] or "").startswith("image/")


def predictions(source: str, interval: float | None = None):
    """A photo's one prediction, or a video's or camera's selected predictions, each
    with the frames its thumbnails are cut from."""
    if is_photo(source):
        with EyePopSdk.sync_worker(pop=PHOTO_POP) as endpoint:
            yield endpoint.upload(source).predict(), FileFrames(source)
        return
    with EyePopSdk.sync_worker(pop=video_pop(interval)) as endpoint:
        frames: Frames
        if "://" not in source:
            job, frames = endpoint.upload(source, events=["prediction.selected"]), FileFrames(source)
        elif MEDIA_CACHE_SECONDS:
            job = endpoint.load_from(source, events=["prediction.selected"], media_cache_seconds=MEDIA_CACHE_SECONDS)
            frames = RecordedFrames(lambda timestamp, bbox: endpoint.media_frame(
                job.media_id, timestamp, bbox=bbox, max_width=THUMBNAIL_WIDTH))
        else:
            job, frames = endpoint.load_from(source, events=["prediction.selected"]), Frames()
        while (prediction := job.predict()) is not None:
            if prediction.get("selected"):
                yield prediction, frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    enroll_cmd = commands.add_parser("enroll", help="add the faces in photos and videos to the library, unlabeled")
    enroll_cmd.add_argument("sources", nargs="+")
    watch_cmd = commands.add_parser("watch", help="recognize the people walking by in a video or on a camera")
    watch_cmd.add_argument("source", help="a video file, or an rtsp:// or https:// url")
    watch_cmd.add_argument("--interval", type=float, help="select a person in view every this many seconds")
    args = parser.parse_args()

    conn = library.connect()
    if args.command == "enroll":
        for source in args.sources:
            added, seen = 0, 0
            for prediction, frames in predictions(source):
                for face in faces_in(prediction):
                    seen += 1
                    added += enroll(conn, face, source, frames) is not None
            print(f"{source}: {seen} face(s), {added} clear enough to enroll")
        print(f"Label them at http://localhost:{os.getenv('PORT', '8090')}")
    else:
        try:
            for prediction, frames in predictions(args.source, args.interval):
                for face in faces_in(prediction):
                    print(describe(face, recognize(conn, face, args.source, frames)))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
