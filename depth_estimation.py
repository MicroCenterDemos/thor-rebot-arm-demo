"""Monocular depth estimation (Depth Anything V2 Small, ONNX) in a
background thread.

Started when the app opens (App.__init__), so the model is loaded - and
downloaded, the very first time, if install.sh wasn't run - while the rest of
the UI comes up. Everything here is asynchronous and best-effort: if the model
or onnxruntime is missing, `status` says so and the app simply keeps using
hand size alone for depth. Nothing in the tracking/control path ever waits on
this.

What the model gives: a per-pixel *relative inverse depth* ("disparity" -
bigger = closer) with an unknown scale and offset that vary a little from
frame to frame. So the raw values are not metres and aren't comparable
across frames. Two things are derived from each map:

  * `vis`: a colorized map for the on-screen depth overlay.
  * `n`: how far the hand's palm sticks out in front of the scene, in units
    of the scene's own depth spread: (palm - background) / (near - background).
    Scale and offset cancel in that ratio, so `n` is stable across frames.
    App._update_depth_bias compares n against its value at engage time to get
    a relative inverse-depth for the hand - an independent estimate that
    isn't fooled by finger curl or wrist tilt the way hand size is.

Run `python depth_estimation.py --download` to fetch the model ahead of time
(install.sh does this).
"""
from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import mapping

MODEL_PATH = Path(__file__).parent / "models" / mapping.DEPTH_MODEL_FILE

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DepthResult:
    t: float                      # capture time of the frame this was computed from (same clock as the camera grabber)
    vis: np.ndarray               # uint8 BGR colorized depth map, near = warm
    n: float                      # hand pop-out ratio (see module docstring); only meaningful if valid
    valid: bool                   # False if no usable hand region / degenerate scene
    hand_xy: tuple[float, float] | None  # normalized centre of the sampled palm region (for the overlay marker)
    infer_ms: float


def ensure_model(path: Path = MODEL_PATH, url: str = mapping.DEPTH_MODEL_URL, log=print) -> Path:
    """Downloads the ONNX model if it isn't already on disk. Atomic (writes
    to a .part file first) so an interrupted download can't leave a corrupt
    model that would then be loaded forever."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"[depth] downloading {path.name} (~27 MB) ...")
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, path)
    log("[depth] model ready")
    return path


class DepthEstimator:
    def __init__(self) -> None:
        self.status = "loading depth model..."
        self.ready = False
        self._lock = threading.Lock()
        self._pending: tuple[np.ndarray, float, np.ndarray | None] | None = None
        self._event = threading.Event()
        self._stop = False
        self._busy = True          # not accepting frames until the model is loaded
        self._result: DepthResult | None = None
        self._thread = threading.Thread(target=self._run, name="depth", daemon=True)
        self._thread.start()

    # -- main-thread API (all cheap, non-blocking) -------------------------
    def wants_frame(self) -> bool:
        """True when the worker is idle - callers should only prepare/submit
        a frame then, so no work is wasted on frames that would be dropped."""
        return self.ready and not self._busy

    def submit(self, frame_bgr: np.ndarray, t: float, palm_poly_norm: np.ndarray | None) -> None:
        """Hands over the newest frame. Downscales here, on the caller's
        thread, so the caller is free to draw on `frame_bgr` afterwards (and
        the worker never sees those drawings). `palm_poly_norm`: (K,2)
        normalized [0,1] image points outlining the palm, or None if no
        target hand."""
        h, w = frame_bgr.shape[:2]
        iw = int(mapping.DEPTH_INPUT_WIDTH)
        ih = max(14, int(round(iw * h / w / 14.0)) * 14)
        small = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._pending = (small, t, None if palm_poly_norm is None else np.asarray(palm_poly_norm, dtype=np.float32))
            self._busy = True
        self._event.set()

    def latest(self) -> DepthResult | None:
        with self._lock:
            return self._result

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=2.0)

    # -- worker ------------------------------------------------------------
    def _run(self) -> None:
        try:
            import onnxruntime as ort
            path = ensure_model()
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(mapping.DEPTH_THREADS))
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            session = ort.InferenceSession(str(path), so, providers=providers)
            in_name = session.get_inputs()[0].name
            self.status = f"depth: ready ({providers[0].replace('ExecutionProvider', '')})"
        except Exception as e:  # noqa: BLE001 - missing onnxruntime / no network / bad model: degrade, don't crash
            self.status = f"depth unavailable ({type(e).__name__}: {str(e)[:60]})"
            print(f"[depth] {self.status}", file=sys.stderr)
            return
        self.ready, self._busy = True, False

        while not self._stop:
            self._event.wait()
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                self._busy = False
                continue
            frame, t, poly = job
            try:
                t0 = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                x = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]
                disp = session.run(None, {in_name: x})[0][0].astype(np.float32)  # (H, W), bigger = closer
                result = self._summarize(disp, t, poly, (time.perf_counter() - t0) * 1e3)
                with self._lock:
                    self._result = result
            except Exception as e:  # noqa: BLE001
                self.status = f"depth error ({type(e).__name__}: {str(e)[:60]})"
            finally:
                self._busy = False

    @staticmethod
    def _summarize(disp: np.ndarray, t: float, poly: np.ndarray | None, infer_ms: float) -> DepthResult:
        h, w = disp.shape
        lo, hi = np.percentile(disp, (2, 98))
        norm = np.clip((disp - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

        n, valid, hand_xy = 0.0, False, None
        if poly is not None and len(poly) >= 3:
            pts = (poly * np.array([w, h], dtype=np.float32)).astype(np.int32)
            hull = cv2.convexHull(pts)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mask, hull, 255)
            # Shrink so the sample is palm, not the palm's edge blending into the background.
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
            if int(mask.sum() // 255) >= 12:
                d_hand = float(np.median(disp[mask > 0]))
                # Scene reference excludes the hand and its immediate surroundings (forearm, fingers).
                outside = cv2.dilate(mask, np.ones((max(5, w // 12) | 1,) * 2, np.uint8)) == 0
                far, near = np.percentile(disp[outside], (10, 90)) if outside.any() else (0.0, 0.0)
                spread = float(near - far)
                if spread > 1e-3:
                    n = (d_hand - float(far)) / spread
                    valid = bool(np.isfinite(n) and n > 0.02)
                m = cv2.moments(mask, binaryImage=True)
                if m["m00"] > 0:
                    hand_xy = (m["m10"] / m["m00"] / w, m["m01"] / m["m00"] / h)
        return DepthResult(t=t, vis=vis, n=float(n), valid=valid, hand_xy=hand_xy, infer_ms=infer_ms)


if __name__ == "__main__":
    if "--download" in sys.argv:
        ensure_model()
        print(f"OK: {MODEL_PATH}")
    else:
        print(__doc__)
