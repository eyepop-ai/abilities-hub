"""Face crops and snapshots from the video camera.py uploads, without decoding all of it.

`StreamTap.wrap()` sits between the relay's MPEG-TS bytes and `upload_stream()`: every
chunk still goes up unchanged, and a demuxer thread keeps the last `keep_s` of
compressed video packets with their offset from the start of the stream. That offset
is what a prediction's `seconds` measures, so `thumbnail(face)` decodes from the
keyframe before the selected frame up to it and crops the face: the frame the cloud
chose, for a few hundred kilobytes a second of memory.
"""
import collections
import queue
import threading
import time
import uuid
from typing import NamedTuple

import av
import cv2
import numpy as np

import library
from faces import Face

MIN_CROP_PX = 112  # small faces are scaled up to this, for the UI
WAIT_FOR_FRAME_S = 5.0
REORDER_REACH_S = 0.5  # decoding this far past a frame covers any B-frame reordering


class Packet(NamedTuple):
    offset_s: float
    is_key: bool
    data: bytes
    pts: int
    dts: int | None
    time_base: object


class _QueueReader:
    """A blocking, read-only file over a queue of byte chunks, for PyAV's demuxer."""

    def __init__(self):
        self.chunks: queue.Queue[bytes | None] = queue.Queue()
        self.buffer = bytearray()
        self.eof = False

    def read(self, n: int = -1) -> bytes:
        while not self.eof and (n < 0 or len(self.buffer) < n):
            chunk = self.chunks.get()
            if chunk is None:
                self.eof = True
            else:
                self.buffer += chunk
        n = len(self.buffer) if n < 0 else n
        out = bytes(self.buffer[:n])
        del self.buffer[:n]
        return out


class StreamTap:
    def __init__(self, keep_s: float = 30.0):
        self.keep_s = keep_s
        self.lock = threading.Lock()
        self.packets: collections.deque[Packet] = collections.deque()
        self.codec: str | None = None
        self.first_pts: int | None = None
        self.error: str | None = None
        self.reader = _QueueReader()
        threading.Thread(target=self._demux, daemon=True).start()

    async def wrap(self, stream):
        try:
            async for chunk in stream:
                self.reader.chunks.put(bytes(chunk))
                yield chunk
        finally:
            self.reader.chunks.put(None)

    def _demux(self) -> None:
        try:
            container = av.open(self.reader, format="mpegts", mode="r")
            video = container.streams.video[0]
            self.codec = video.codec_context.name
            for packet in container.demux(video):
                if packet.pts is None or packet.size == 0:
                    continue
                if self.first_pts is None:
                    self.first_pts = packet.pts
                offset = float((packet.pts - self.first_pts) * packet.time_base)
                with self.lock:
                    self.packets.append(Packet(offset, packet.is_keyframe, bytes(packet), packet.pts,
                                               packet.dts, packet.time_base))
                    while self.packets and offset - self.packets[0].offset_s > self.keep_s:
                        self.packets.popleft()
        except Exception as e:  # a broken tap costs crops, never the upload
            self.error = f"{type(e).__name__}: {e}"
            while self.reader.chunks.get() is not None:  # keep draining so wrap() never blocks
                pass

    def newest(self) -> float | None:
        with self.lock:
            return self.packets[-1].offset_s if self.packets else None

    def wait_for(self, offset_s: float, timeout_s: float = WAIT_FOR_FRAME_S) -> bool:
        """Wait until the tap holds the frame at an offset. The cloud can answer before the
        demuxer here has parsed the bytes it was sent, and the newest frame the tap has
        would then stand in for the selected one: a face box drawn on the wrong moment."""
        deadline = time.monotonic() + timeout_s
        while (newest := self.newest()) is None or newest < offset_s:
            if time.monotonic() > deadline or self.error:
                return False
            time.sleep(0.05)
        return True

    def frame_at(self, offset_s: float | None) -> np.ndarray | None:
        """The frame at an offset, or the latest keyframe without one, as BGR."""
        with self.lock:
            packets = list(self.packets)
        if not packets or self.codec is None or self.first_pts is None:
            return None
        keys = [i for i, p in enumerate(packets)
                if p.is_key and (offset_s is None or p.offset_s <= offset_s + 1e-3)]
        if not keys:
            return None
        start = keys[-1]
        if offset_s is None:
            offset_s = packets[start].offset_s
        time_base = packets[start].time_base  # frames from a bare decoder carry none

        # Pick by each frame's own timestamp: decoder delay and reordering mean the last
        # frame out is not the frame of the last packet in.
        decoder = av.CodecContext.create(self.codec, "r")
        best, best_gap = None, float("inf")

        def consider(frames) -> None:
            nonlocal best, best_gap
            for frame in frames:
                if frame.pts is not None:
                    gap = abs(float((frame.pts - self.first_pts) * time_base) - offset_s)
                    if gap < best_gap:
                        best, best_gap = frame, gap

        for p in packets[start:]:
            if p.offset_s > offset_s + REORDER_REACH_S:
                break
            packet = av.Packet(p.data)
            packet.pts, packet.dts, packet.time_base = p.pts, p.dts, p.time_base
            consider(decoder.decode(packet))
        consider(decoder.decode(None))
        return best.to_ndarray(format="bgr24") if best is not None else None

    def thumbnail(self, face: Face) -> str | None:
        if not self.wait_for(face.seconds):
            return None  # no picture rather than the wrong one
        frame = self.frame_at(face.seconds)
        if frame is None:
            return None
        x, y, w, h = (int(v) for v in face.box)
        pad_x, pad_y = w // 4, h // 4
        crop = frame[max(0, y - pad_y):y + h + pad_y, max(0, x - pad_x):x + w + pad_x]
        if crop.size == 0:
            return None
        if min(crop.shape[:2]) < MIN_CROP_PX:
            scale = MIN_CROP_PX / min(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        name = f"{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(str(library.THUMBNAIL_DIR / name), crop)
        return name
