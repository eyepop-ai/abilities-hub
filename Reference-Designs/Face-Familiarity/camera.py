"""Client mode for a camera on your own network: this machine reads it, the cloud runs the Pop.

    python camera.py rtsp://user:pass@192.168.1.20:554/stream1 --label door --interval 5

client.py hands EyePop's cloud a camera URL to fetch, which only works for a camera
reachable from the internet. Here the SDK's RTSP relay reads the camera locally and
uploads its video as it is recorded, so any camera this machine can reach will do,
with no on-premise instance. Each selection is recognized like any other, and a crop
of the face is cut from the uploaded video itself (stream_tap.py).

For the UI it writes data/cameras/<label>.json (state, counters, the tracks in view,
a heartbeat) and data/cameras/<label>.jpg (a snapshot every 10 s). Ctrl-C stops it.
"""
import argparse
import asyncio
import json
import os
import re
import time

from dotenv import load_dotenv
from eyepop import EyePopSdk
from eyepop.relay.rtsp import rtsp_relay_stream

load_dotenv()

import cv2  # noqa: E402
import library  # noqa: E402  (after load_dotenv: reads its settings from the environment)
from faces import faces_in  # noqa: E402
from pop import video_pop  # noqa: E402
from recognize import describe, recognize  # noqa: E402
from stream_tap import StreamTap  # noqa: E402

CAMERAS = library.DATA_DIR / "cameras"
LABEL = re.compile(r"[A-Za-z0-9_-]+")  # also the snapshot's URL path in server.py
SNAPSHOT_EVERY_S = 10
HEARTBEAT_EVERY_S = 3
RECONNECT_AFTER_S = 5


class Status:
    """What the UI shows for this camera, written atomically as JSON."""

    def __init__(self, label: str, interval: float | None):
        CAMERAS.mkdir(parents=True, exist_ok=True)
        self.path = CAMERAS / f"{label}.json"
        self.data = {"label": label, "mode": "cloud (relayed from this machine)",
                     "interval_s": interval, "state": "starting", "detail": "",
                     "state_since": time.time(), "updated_at": time.time(),
                     "video_packets": 0, "dropped_packets": 0,
                     "selections": 0, "faces": 0, "last_selection_at": None,
                     "last_match": None, "snapshot_at": None,
                     # Track ids restart with every session, so the UI matches them only
                     # against sightings since session_started_at.
                     "active_tracks": [], "session_started_at": None}
        self.relay = None
        self.tap: StreamTap | None = None

    def set(self, state: str, detail: str = "") -> None:
        if state != self.data["state"]:
            self.data["state_since"] = time.time()
        # Camera errors can quote the URL: keep its user:password out of the UI.
        self.data.update(state=state, detail=re.sub(r"//[^/@\s]+@", "//***@", detail)[:200])
        self.write()

    def write(self) -> None:
        if self.relay is not None:
            stats = self.relay.stats
            self.data.update(video_packets=stats.video_packets, dropped_packets=stats.dropped_packets)
        self.data["updated_at"] = time.time()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data))
        os.replace(tmp, self.path)


def save_snapshot(tap: StreamTap | None, out) -> bool:
    frame = tap.frame_at(None) if tap is not None else None
    if frame is None:
        return False
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (640, round(640 * h / w)))
    tmp = out.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    os.replace(tmp, out)
    return True


async def snapshots(status: Status) -> None:
    out = CAMERAS / f"{status.data['label']}.jpg"
    while True:
        if await asyncio.to_thread(save_snapshot, status.tap, out):
            status.data["snapshot_at"] = time.time()
        await asyncio.sleep(SNAPSHOT_EVERY_S)


async def heartbeat(status: Status) -> None:
    while True:
        status.write()
        await asyncio.sleep(HEARTBEAT_EVERY_S)


async def watch_session(endpoint, relay, status: Status, conn, label: str) -> None:
    """One RTSP session, until the camera drops: track changes and selections."""
    job = await endpoint.upload_stream(status.tap.wrap(relay), "video/mp2t", is_live=True,
                                       events=["prediction.selected", "prediction.tracked"])
    active: set[int] = set()
    while (prediction := await job.predict()) is not None:
        if not prediction.get("selected"):
            for event in prediction.get("track_events") or []:
                (active.discard if event.get("is_ended") else active.add)(event["track_id"])
            status.data["active_tracks"] = sorted(active)
            status.write()
            continue
        status.data["selections"] += 1
        status.data["last_selection_at"] = time.time()
        for face in faces_in(prediction):
            # Wait off the event loop: the loop is what feeds the tap.
            await asyncio.to_thread(status.tap.wait_for, face.seconds)
            found = recognize(conn, face, label, status.tap)
            status.data["faces"] += 1
            status.data["last_match"] = {"name": found.name, "similarity": found.similarity}
            print(describe(face, found), flush=True)
        status.write()


async def open_camera(url: str, status: Status):
    """The camera's relay, retried until the camera answers."""
    while True:
        status.set("connecting", "opening the camera")
        try:
            return await rtsp_relay_stream(url)
        except Exception as e:
            status.set("reconnecting", f"camera: {type(e).__name__}: {e}")
            await asyncio.sleep(RECONNECT_AFTER_S)


async def relay_sessions(endpoint, url: str, status: Status, conn, label: str) -> None:
    """Relay the camera to one cloud session, reopening the camera whenever it drops.
    Returns when the cloud side fails, so the caller can open a new session."""
    while True:
        relay = await open_camera(url, status)
        status.relay, status.tap = relay, StreamTap()
        status.data.update(active_tracks=[], session_started_at=time.time())
        status.set("watching", "relaying to EyePop cloud")
        print(f"{label}: relaying to EyePop cloud", flush=True)
        cloud_closed = False
        try:
            await watch_session(endpoint, relay, status, conn, label)
            ended = f"stream ended: {relay.failure or 'no failure recorded'}"
        except Exception as e:  # the cloud closed the session, e.g. while it restarts
            cloud_closed, ended = True, f"EyePop session ended: {type(e).__name__}: {e}"
        finally:
            await relay.aclose()
            status.relay = None
            status.data["active_tracks"] = []
        status.set("reconnecting", ended)
        print(f"{label}: {ended}; reconnecting", flush=True)
        await asyncio.sleep(RECONNECT_AFTER_S)
        if cloud_closed:
            return


async def watch(url: str, interval: float | None, label: str) -> None:
    conn = library.connect()
    status = Status(label, interval)
    background = [asyncio.create_task(snapshots(status)), asyncio.create_task(heartbeat(status))]
    connected_once = False
    try:
        while True:
            try:
                async with EyePopSdk.async_worker(pop=video_pop(interval)) as endpoint:
                    connected_once = True
                    await relay_sessions(endpoint, url, status, conn, label)
            except Exception as e:
                # A key or Pop that is wrong from the start will not fix itself: stop. Once
                # it has worked, a failure is the cloud's to recover from: keep retrying.
                if not connected_once:
                    raise
                status.set("reconnecting", f"EyePop: {type(e).__name__}: {e}")
                print(f"{label}: EyePop: {type(e).__name__}: {e}; retrying", flush=True)
                await asyncio.sleep(RECONNECT_AFTER_S)
    except asyncio.CancelledError:
        status.set("stopped", "stopped")
        raise
    except Exception as e:
        status.set("stopped", f"{type(e).__name__}: {e}")
        raise
    finally:
        for task in background:
            task.cancel()


def label_arg(value: str) -> str:
    if not LABEL.fullmatch(value):
        raise argparse.ArgumentTypeError("letters, digits, - and _ only")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="the camera's rtsp:// url")
    parser.add_argument("--label", type=label_arg, default="camera",
                        help="its name in the UI and on its sightings (default: camera)")
    parser.add_argument("--interval", type=float, help="select a person in view every this many seconds")
    args = parser.parse_args()
    try:
        asyncio.run(watch(args.url, args.interval, args.label))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
