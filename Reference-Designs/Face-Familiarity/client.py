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
cameras that should run unattended, see the on-premise mode in README.md.
"""
import argparse
import mimetypes

from dotenv import load_dotenv
from eyepop import EyePopSdk

load_dotenv()

import library  # noqa: E402  (after load_dotenv: reads its settings from the environment)
from faces import faces_in  # noqa: E402
from pop import PHOTO_POP, video_pop  # noqa: E402
from recognize import FrameReader, describe, enroll, recognize  # noqa: E402


def is_photo(source: str) -> bool:
    return (mimetypes.guess_type(source)[0] or "").startswith("image/")


def predictions(source: str, interval: float | None = None):
    """A photo's one prediction, or a video's or camera's selected predictions."""
    if is_photo(source):
        with EyePopSdk.sync_worker(pop=PHOTO_POP) as endpoint:
            yield endpoint.upload(source).predict()
        return
    with EyePopSdk.sync_worker(pop=video_pop(interval)) as endpoint:
        load = endpoint.load_from if "://" in source else endpoint.upload
        job = load(source, events=["prediction.selected"])
        while (prediction := job.predict()) is not None:
            if prediction.get("selected"):
                yield prediction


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
            frames, added, seen = FrameReader(source), 0, 0
            for prediction in predictions(source):
                for face in faces_in(prediction):
                    seen += 1
                    added += enroll(conn, face, source, frames) is not None
            print(f"{source}: {seen} face(s), {added} clear enough to enroll")
        print("Label them at http://localhost:8080")
    else:
        frames = FrameReader(args.source)
        try:
            for prediction in predictions(args.source, args.interval):
                for face in faces_in(prediction):
                    print(describe(face, recognize(conn, face, args.source, frames)))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
