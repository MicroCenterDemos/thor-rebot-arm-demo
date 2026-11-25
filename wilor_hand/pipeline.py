"""Real-time WiLoR hand pipeline: YOLO hand detector + WiLoR 3D hand on GPU.

Per frame:
  1. Hand boxes. The YOLO detector runs in a background thread on its own
     CUDA stream (up to `detect_hz`), so it never costs the per-frame path.
     Every frame the crop follows the hand's own WiLoR keypoints from the
     previous frame; detections confirm/label tracks, start new ones, and
     re-anchor a box that drifted. When the detector misses a hand it just
     had - typical for edge-on / back-of-hand poses - the track keeps
     going on its keypoints ("coasting") for up to `coast_s` seconds.
  2. One 256x256 crop per selected hand -> WiLoR (fp16 ViT-H + refinement +
     MANO) -> 21 keypoints in metres (camera-aligned) + full-image camera
     translation -> projected 2D keypoints.

The heavy part is the ViT-H forward (~32 transformer layers at 192 tokens);
everything else is small. CUDA graphs are used when available to remove
per-layer launch overhead.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np  # before torch: on Jetson, torch's bundled BLAS breaks a later numpy import
import torch

from . import setup_weights as sw
from .model import WiLoR

PATCH = 256
RESCALE = 2.5      # crop side = RESCALE * hand box side (WiLoR's training framing)


@dataclass
class HandResult:
    kp2d: np.ndarray          # (21, 2) pixels, full frame
    kp3d: np.ndarray          # (21, 3) metres, camera-aligned, root-relative
    cam_t: np.ndarray         # (3,) translation of the hand in camera coords (WiLoR's nominal focal)
    focal: float              # the nominal focal length (px) cam_t/kp2d are consistent with
    is_right: bool            # detector's label, in the frame as given
    score: float              # detector confidence (decays while coasting)
    coasting: bool            # box came from the previous frame's keypoints, not the detector


class HandDetector:
    """YOLOv8m-pose hand detector (classes: 0 left, 1 right), rebuilt from
    Ultralytics' source + the converted plain state dict - see
    setup_weights.convert_detector. Letterbox, fp16 forward, NMS, all on GPU."""

    def __init__(self, device: torch.device, imgsz: int = 640):
        n_cv = cv2.getNumThreads()
        from ultralytics.nn.tasks import PoseModel  # heavy import, only needed here
        import ultralytics.utils.nms  # noqa: F401  (import now, not on the detector thread)
        # Importing ultralytics calls cv2.setNumThreads(0), which would make
        # every OpenCV resize/draw in the whole app single-threaded.
        cv2.setNumThreads(n_cv)
        ck = torch.load(sw.DETECTOR, map_location="cpu", weights_only=True)
        model = PoseModel(cfg=dict(ck["yaml"]), ch=3, nc=len(ck["names"]), verbose=False)
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"detector weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.model = model.fuse(verbose=False).eval().half().to(device)
        self.names = ck["names"]
        self.right_cls = next((k for k, v in self.names.items() if v.lower().startswith("r")), 1)
        self.device, self.imgsz = device, imgsz
        self.stride = int(max(model.stride))

    def prepare(self, frame: np.ndarray):
        """CPU letterbox (own copy of the pixels, so the caller may keep
        drawing on `frame`) -> (img, scale)."""
        h, w = frame.shape[:2]
        r = self.imgsz / max(h, w)
        nh, nw = int(round(h * r)), int(round(w * r))
        ph, pw = (-nh) % self.stride, (-nw) % self.stride          # minimal stride padding
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114)), r

    def __call__(self, frame: np.ndarray, conf: float, iou: float = 0.5):
        """-> list of (cx, cy, side, is_right, score) in frame pixels."""
        return self.infer(*self.prepare(frame), conf, iou)

    def infer(self, img: np.ndarray, r: float, conf: float, iou: float = 0.5):
        from ultralytics.utils.nms import non_max_suppression
        with torch.inference_mode():
            x = torch.from_numpy(img).to(self.device, non_blocking=True)
            x = x[..., [2, 1, 0]].permute(2, 0, 1)[None].half() / 255.0
            pred = self.model(x)
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            det = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, nc=len(self.names), max_det=10)[0]
            det = det.float().cpu().numpy()
        out = []
        for row in det:
            x0, y0, x1, y1, sc, c = row[:6] / np.array([r, r, r, r, 1, 1])
            out.append(((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), int(c) == self.right_cls, float(sc)))
        return out


@dataclass
class _Track:
    cx: float
    cy: float
    size: float               # hand box side, px
    is_right: bool
    score: float
    t_det: float              # last time the detector confirmed it
    kp: np.ndarray | None = None   # last WiLoR kp2d for this hand (for coasting / box following)


class WilorPipeline:
    def __init__(self, device: str = "cuda", det_conf: float = 0.3, det_imgsz: int = 640,
                 detect_hz: float = 20.0, coast_s: float = 0.5, max_hands: int = 1,
                 use_cuda_graph: bool = True):
        if not sw.ready():
            raise FileNotFoundError("WiLoR model files missing - run: python -m wilor_hand.setup_weights")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA not available to PyTorch")
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False  # autotune costs ~1.5 s per new input shape (stalls tracking)

        mean = dict(np.load(sw.MEAN_NPZ))
        mano = dict(np.load(sw.MANO_NPZ))
        model = WiLoR(mean, mano)
        sd = torch.load(sw.WEIGHTS, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        bad = [k for k in missing if k.startswith(("backbone.", "refine_net."))
               and not k.endswith(("init_cam", "init_hand_pose", "init_betas"))]
        if bad or unexpected:
            raise RuntimeError(f"WiLoR weights mismatch: missing {bad[:5]} unexpected {list(unexpected)[:5]}")
        model.float().eval()
        model.backbone.half()
        self.model = model.to(self.device)

        self.detector = HandDetector(self.device, det_imgsz)
        self.det_conf, self.det_imgsz = det_conf, det_imgsz
        self.detect_period, self.coast_s, self.max_hands = 1.0 / max(detect_hz, 1e-3), coast_s, max_hands
        self._tracks: list[_Track] = []
        # The detector runs in its own thread on its own CUDA stream, so its
        # ~7 ms (+ letterbox) never lands on the per-frame path: each frame
        # only pays for WiLoR, and fresh boxes are merged in when they arrive.
        self._det_cv = threading.Condition()
        self._det_job = None            # (img, scale, t_submit) waiting for the thread
        self._det_out = None            # (t_submit, dets) newest result
        self._det_busy = False
        self._det_last_submit = 0.0
        self._det_seen_t = -1.0
        self._det_stream = torch.cuda.Stream() if self.device.type == "cuda" else None
        self._closed = False

        self._graph = None
        self._static_in = torch.zeros(1, PATCH, PATCH, 3, dtype=torch.uint8, device=self.device)
        self._pinned_in = torch.zeros(1, PATCH, PATCH, 3, dtype=torch.uint8).pin_memory() if self.device.type == "cuda" else None
        self._warmup(use_cuda_graph and self.device.type == "cuda")
        self._det_thread = threading.Thread(target=self._det_loop, name="wilor-detector", daemon=True)
        self._det_thread.start()
        # The first run on the detector thread's own stream pays a one-off
        # per-thread CUDA/cuDNN setup (>1 s). Pay it now, not on the first
        # real frame.
        with self._det_cv:
            self._det_busy = True
            self._det_job = (np.zeros((480, 640, 3), np.uint8), -1.0)
            self._det_cv.notify()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30.0:
            with self._det_cv:
                if not self._det_busy:
                    break
            time.sleep(0.01)
        self._det_out = None

    def close(self) -> None:
        with self._det_cv:
            self._closed = True
            self._det_cv.notify_all()

    def _det_loop(self) -> None:
        while True:
            with self._det_cv:
                while self._det_job is None and not self._closed:
                    self._det_cv.wait()
                if self._closed:
                    return
                frame, t_sub = self._det_job
                self._det_job = None
            try:
                img, r = self.detector.prepare(frame)
                if self._det_stream is not None:
                    with torch.cuda.stream(self._det_stream):
                        dets = self.detector.infer(img, r, self.det_conf)
                else:
                    dets = self.detector.infer(img, r, self.det_conf)
            except Exception as e:  # noqa: BLE001 - keep tracking alive; report once per failure
                print(f"[wilor] detector error: {e}")
                dets = []
            with self._det_cv:
                self._det_out = (t_sub, dets)
                self._det_busy = False

    # ------------------------------------------------------------------
    def _warmup(self, use_graph: bool) -> None:
        dummy = np.zeros((480, 640, 3), np.uint8)
        with torch.inference_mode():
            for _ in range(3):
                self.model(self._static_in)
                self.detector(dummy, self.det_conf)
        if use_graph:
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s), torch.inference_mode():
                    for _ in range(2):
                        self.model(self._static_in)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g), torch.inference_mode():
                    self._static_out = self.model(self._static_in)
                self._graph = g
            except Exception as e:  # graphs are an optimisation only
                print(f"[wilor] CUDA graph capture failed ({e}); running eagerly")
                self._graph = None
        torch.cuda.synchronize() if self.device.type == "cuda" else None

    def _run_model(self, patches: np.ndarray):
        """patches (B,256,256,3) uint8 BGR -> kp (B,21,3), cam (B,3) numpy."""
        with torch.inference_mode():
            if self._graph is not None and patches.shape[0] == 1:
                self._pinned_in.numpy()[...] = patches
                self._static_in.copy_(self._pinned_in, non_blocking=True)
                self._graph.replay()
                kp, cam = self._static_out
            else:
                kp, cam = self.model(torch.from_numpy(patches).to(self.device))
            return kp.float().cpu().numpy(), cam.float().cpu().numpy()

    # ------------------------------------------------------------------
    def _detect(self, frame: np.ndarray) -> list[tuple[float, float, float, bool, float]]:
        return self.detector(frame, self.det_conf)

    @staticmethod
    def _crop(frame: np.ndarray, cx: float, cy: float, side: float, flip: bool) -> np.ndarray:
        """Square crop of `side` px centred on (cx, cy), zero-padded at the
        frame edges, area-resampled to 256 (anti-aliased), mirrored for left
        hands (WiLoR is a right-hand model)."""
        h, w = frame.shape[:2]
        s = max(int(round(side)), 8)
        x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
        canvas = np.zeros((s, s, 3), np.uint8)
        fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + s, w), min(y0 + s, h)
        if fx1 > fx0 and fy1 > fy0:
            canvas[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = frame[fy0:fy1, fx0:fx1]
        interp = cv2.INTER_AREA if s > PATCH else cv2.INTER_LINEAR
        patch = cv2.resize(canvas, (PATCH, PATCH), interpolation=interp)
        return np.ascontiguousarray(patch[:, ::-1]) if flip else patch

    # ------------------------------------------------------------------
    def update_tracks(self, frame: np.ndarray) -> list[_Track]:
        """Step 1: hand boxes. Hands the frame to the detector thread when
        it's idle (at most detect_hz), merges any detections that have come
        back since, and otherwise keeps the tracks alive on their own
        keypoints (coasting) for up to coast_s without a detector confirm.
        Returns the current tracks, best first."""
        now = time.monotonic()
        with self._det_cv:
            out = self._det_out
            submit = not self._det_busy and now - self._det_last_submit >= self.detect_period
            if submit:
                self._det_busy = True
                self._det_last_submit = now
        if submit:
            job = (frame.copy(), now)   # own copy: the caller draws on `frame` right after
            with self._det_cv:
                self._det_job = job
                self._det_cv.notify()
        if out is not None and out[0] > self._det_seen_t:
            self._det_seen_t, dets = out
            self._merge(dets, out[0])
        self._tracks = [t for t in self._tracks if now - t.t_det < self.coast_s]
        return self._tracks

    def _merge(self, dets, t_det: float) -> None:
        new_tracks: list[_Track] = []
        used = set()
        for tr in self._tracks:              # keep each track, refreshed by its nearest detection
            best, bd = None, 0.75 * tr.size
            for di, (cx, cy, sz, r, sc) in enumerate(dets):
                d = float(np.hypot(cx - tr.cx, cy - tr.cy))
                if di not in used and d < bd:
                    best, bd = di, d
            if best is not None:
                used.add(best)
                cx, cy, sz, r, sc = dets[best]
                if tr.kp is not None and bd < 0.4 * sz:
                    # keypoint-following box stays (steadier, and newer than
                    # the detector's frame); the detector confirms + labels
                    tr.is_right, tr.score, tr.t_det = r, sc, t_det
                    new_tracks.append(tr)
                else:                         # drifted off what the detector sees: re-anchor
                    new_tracks.append(_Track(cx, cy, sz, r, sc, t_det))
            else:
                new_tracks.append(tr)        # detector missed it (edge-on hand...): coast; expires after coast_s
        for di, (cx, cy, sz, r, sc) in enumerate(dets):
            if di not in used:
                new_tracks.append(_Track(cx, cy, sz, r, sc, t_det))
        new_tracks.sort(key=lambda t: -t.score)
        self._tracks = new_tracks[: self.max_hands + 1]

    def estimate(self, frame: np.ndarray, tr: _Track) -> HandResult:
        """Step 2: WiLoR on one tracked hand."""
        now = time.monotonic()
        h, w = frame.shape[:2]
        if tr.kp is not None:   # crop follows the hand's own keypoints: temporally steady
            x0, y0 = tr.kp.min(0)
            x1, y1 = tr.kp.max(0)
            tr.cx, tr.cy = (x0 + x1) / 2, (y0 + y1) / 2
            tr.size = 0.7 * tr.size + 0.3 * 1.15 * max(x1 - x0, y1 - y0)
        side, r = tr.size * RESCALE, tr.is_right
        cx, cy = tr.cx, tr.cy
        kp3d, cam = self._run_model(self._crop(frame, cx, cy, side, not r)[None])
        k, c = kp3d[0].astype(np.float64), cam[0].astype(np.float64)
        if not r:   # undo the mirror of the crop
            k[:, 0] *= -1
            c[1] *= -1
        focal = WiLoR.FOCAL_LENGTH / PATCH * max(w, h)
        bs = side * c[0] + 1e-9
        t = np.array([2 * (cx - w / 2) / bs + c[1], 2 * (cy - h / 2) / bs + c[2], 2 * focal / bs])
        p = k + t
        kp2d = p[:, :2] / p[:, 2:3] * focal + np.array([w / 2, h / 2])
        tr.kp = kp2d
        age = now - tr.t_det
        coasting = age > 2.5 * self.detect_period      # detector hasn't confirmed it for a while
        score = tr.score if not coasting else tr.score * max(0.0, 1 - age / max(self.coast_s, 1e-3))
        return HandResult(kp2d, k, t, focal, r, score, coasting)
