"""Background camera reader that always yields the *newest* frame.

cv2.VideoCapture.read() blocks until the next frame is ready and, depending
on the backend, may hand back stale buffered frames (CAP_PROP_BUFFERSIZE is
often ignored). Doing that on the main thread serializes "wait for camera ->
decode MJPG -> inference -> draw" and any slow iteration makes the stream
fall behind, which shows up as growing latency.

This reads continuously in its own thread (cv2 releases the GIL during
read/decode, so it overlaps with inference), keeps only the latest frame,
and stamps each frame with the time it arrived - the hand filters use that
timestamp, so their smoothing isn't thrown off by main-loop jitter.
"""
from __future__ import annotations

import threading
import time

import numpy as np


class LatestFrameGrabber:
    def __init__(self, cap) -> None:
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t: float = 0.0
        self._seq = 0           # increments per captured frame
        self._served_seq = 0    # last seq handed out by read()
        self._failed = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="camera-grabber", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        consecutive_fail = 0
        while not self._stop:
            ok, frame = self._cap.read()
            t = time.monotonic()
            if not ok or frame is None:
                consecutive_fail += 1
                if consecutive_fail > 30:
                    with self._cond:
                        self._failed = True
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            consecutive_fail = 0
            with self._cond:
                self._frame, self._t = frame, t
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0) -> tuple[bool, np.ndarray | None, float]:
        """Blocks until a frame newer than the last one returned is
        available. Returns (ok, frame, capture_time). Frames the caller was
        too slow to consume are dropped, never queued."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._seq != self._served_seq or self._failed, timeout=timeout
            )
            if not ok or self._frame is None or self._seq == self._served_seq:
                return False, None, 0.0
            self._served_seq = self._seq
            return True, self._frame, self._t

    @property
    def failed(self) -> bool:
        return self._failed

    def release(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self._cap.release()
