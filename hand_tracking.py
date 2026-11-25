"""Webcam hand tracking: WiLoR 3D hand model on the GPU (default), with
MediaPipe Tasks HandLandmarker as the automatic fallback.

Backends (HandTracker(backend=...), app.py --hand-model):
  * "wilor": YOLO hand detector + WiLoR (ViT-H + MANO) on CUDA - see
    wilor_hand/. Full 3D hand mesh fit, stays accurate for edge-on and
    back-of-hand poses where MediaPipe's landmarks break down. ~10-16 ms
    per frame on Jetson Thor.
  * "mediapipe": the original CPU tracker.
  * "auto" (default): wilor if PyTorch+CUDA+model files are present, else
    mediapipe, with the reason printed and shown in the HUD.
Both feed the same orientation-invariant geometry below (21 points in pixels
+ the same 21 in metric, camera-aligned 3D).

mediapipe 1.0.0 dropped the old `mediapipe.solutions.hands` convenience API,
so the fallback uses the Tasks API directly, and the skeleton is drawn by
hand since `mediapipe.solutions.drawing_utils` is also gone.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np  # keep before any torch import (Jetson BLAS clash - see wilor_hand)

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Standard 21-point hand connectivity (MediaPipe hand landmark topology),
# used for drawing since drawing_utils no longer ships with the package.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]

WRIST, THUMB_TIP, INDEX_TIP, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 4, 8, 5, 9, 17
INDEX_PIP, MIDDLE_TIP, MIDDLE_PIP, RING_TIP, RING_PIP, PINKY_TIP, PINKY_PIP = 6, 12, 10, 16, 14, 20, 18
THUMB_IP = 3  # thumb's own "pip"-equivalent joint, for _finger_extension()

# -- gesture detection (both rotation-invariant by design - distance ratios,
# not y-coordinate comparison - since this app already treats in-plane
# wrist twist as a real control input (rotation_rad), so a gesture needs to
# register whether or not the hand happens to be twisted when it's thrown).
# See _finger_extension() for the metric.
_EXTENDED_RATIO = 1.2   # tip notably farther from wrist than its own pip
_CURLED_RATIO = 1.1     # tip about at (or closer than) its own pip

# app.py deliberately requests capture at the *display's* resolution for a
# sharp picture (see its "Request capture at the real display's resolution"
# comment) - great for what's drawn on screen, but landmark coordinates
# below are normalized [0,1] regardless of input size, and cvtColor +
# inference cost scales with pixel count. So the detector gets its own
# downscaled copy, capped at this width, while drawing/display still use
# the untouched full-res frame - free latency, since a 1920-wide frame buys
# HandLandmarker's already-cropped-and-resized-internally pipeline nothing
# a ~640-wide one doesn't, given a hand held at a normal teleop distance.
_DETECT_MAX_WIDTH = 640

_PALM_IDS = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]   # palm centroid points
_KNUCKLE_IDS = [INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]       # hand-size / orientation points
# Rigid palm segments (they don't change length with finger curl) used for
# the orientation-invariant distance estimate. Spanning several directions
# within the palm means some always lie across the image even when the hand
# is edge-on.
_PALM_SEGMENTS = np.array([
    (WRIST, INDEX_MCP), (WRIST, MIDDLE_MCP), (WRIST, 13), (WRIST, PINKY_MCP), (WRIST, 1),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, 13), (13, PINKY_MCP), (INDEX_MCP, PINKY_MCP), (1, INDEX_MCP),
])

# Handedness-flicker guard: a label flip within this window, with the palm
# still within this normalized distance of where the target hand last was,
# is treated as the same (target) hand.
_HANDEDNESS_HOLD_S = 0.4
_HANDEDNESS_HOLD_DIST = 0.10
# While engaged (process(follow=True)) the tracked hand is followed by
# position continuity: a detection within this normalized distance of the
# last tracked palm, seen within this many seconds, is the same hand
# whatever its label.
_FOLLOW_HOLD_S = 1.0
_FOLLOW_DIST = 0.20


@dataclass
class HandObservation:
    present: bool
    matches_target: bool = False                     # True iff handedness == what we asked for
    palm_xy_norm: tuple[float, float] = (0.5, 0.5)  # (x, y) in [0,1], image space: palm centroid
    wrist_xy_norm: tuple[float, float] = (0.5, 0.5) # (x, y) in [0,1]: the wrist - the control point (it barely moves when the hand turns)
    pinch_norm: float = 0.0                          # 0 = pinched shut, 1 = fully open
    rotation_rad: float = 0.0                        # in-plane wrist twist; 0 = fingers pointing straight up
    rotation_conf: float = 1.0                       # 0..1: share of the hand axis lying in the image plane (low = fingers point at the camera, twist unreliable)
    hand_scale: float = 0.0                          # depth proxy (bigger = closer): f/Z from 3D-vs-pixel palm size, in px-of-hand / frame width; independent of palm orientation
    palm_facing: float = 1.0                         # |cos| of the angle between the palm normal and the camera axis: 1 = flat to the camera, 0 = edge-on
    palm_side: int = 0                               # +1/-1 = which side of the hand the camera sees (sign of the image-plane palm winding); flips when the hand turns over. 0 = unknown
    rude_gesture: bool = False                        # middle finger extended, index/ring/pinky curled - see app.py's easter egg
    rock_gesture: bool = False                        # thumb+pinky extended, index/middle/ring curled ("rock on") - see app.py's easter egg
    landmarks_px: list[tuple[int, int]] | None = None
    handedness: str = ""
    handedness_score: float = 0.0


class HandTracker:
    def __init__(
        self,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.35,
        backend: str = "auto",
    ):
        """backend: "auto" | "wilor" | "mediapipe" (see module docstring).
        self.backend is the one actually running; self.backend_note says why
        when auto fell back.

        MediaPipe: min_detection_confidence gates *acquiring* a hand and
        stays strict; min_tracking_confidence is looser - it decides whether
        MediaPipe keeps riding the tracked region or reruns palm detection,
        and a fresh detection's ROI rarely lines up with the old one (visible
        as a landmark jump), so it's relaxed once tracking."""
        self.num_hands = num_hands
        self.backend, self.backend_note = "mediapipe", ""
        self._wilor = None
        self._detector = None
        if backend in ("auto", "wilor"):
            try:
                from wilor_hand.pipeline import WilorPipeline
                import mapping
                self._wilor = WilorPipeline(
                    det_conf=mapping.WILOR_DET_CONF, detect_hz=mapping.WILOR_DETECT_HZ,
                    coast_s=mapping.WILOR_COAST_S, max_hands=num_hands,
                )
                self.backend = "wilor"
            except Exception as e:  # noqa: BLE001 - any failure -> fallback (or re-raise if forced)
                if backend == "wilor":
                    raise
                self.backend_note = f"WiLoR unavailable ({type(e).__name__}: {e}); using MediaPipe"
                print(f"[hand] {self.backend_note}")
        if self.backend == "mediapipe":
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
        print(f"[hand] tracking backend: {self.backend}")
        self._t0 = time.monotonic()
        self._last_ts_ms = -1
        self._last_match_t = -1e9
        self._last_match_xy: tuple[float, float] | None = None

    # -- backends: each returns (P (21,2) px, W (21,3) m or None, label, score) for the chosen hand
    def _select(self, centers_norm, labels, want_handedness, follow):
        """Index of the hand to report + whether it was picked by follow."""
        idx = 0
        follow_ok = (follow and self._last_match_xy is not None
                     and time.monotonic() - self._last_match_t < _FOLLOW_HOLD_S)
        if follow_ok:
            # Engaged: follow the *same physical hand* by continuity, not by
            # its left/right label - hands often get relabelled when they
            # turn their back to the camera, which used to read as "hand lost".
            d = [math.hypot(cx - self._last_match_xy[0], cy - self._last_match_xy[1]) for cx, cy in centers_norm]
            idx = int(np.argmin(d))
            if d[idx] > _FOLLOW_DIST:
                follow_ok = False
        if not follow_ok and want_handedness is not None:
            idx = next((i for i, lab in enumerate(labels) if lab == want_handedness), 0)
        return idx, follow_ok

    def _infer_wilor(self, frame_bgr, want_handedness, follow):
        h, w = frame_bgr.shape[:2]
        tracks = self._wilor.update_tracks(frame_bgr)
        if not tracks:
            return None
        # Labels: the detector sees the same mirrored frame MediaPipe did, and
        # its raw left/right matches MediaPipe's raw label on it, so the
        # app's handedness setting / display swap need no changes.
        labels = ["Right" if t.is_right else "Left" for t in tracks]
        centers = [(t.cx / w, t.cy / h) for t in tracks]
        idx, follow_ok = self._select(centers, labels, want_handedness, follow)
        r = self._wilor.estimate(frame_bgr, tracks[idx])
        return r.kp2d, r.kp3d, labels[idx], r.score, follow_ok

    def _infer_mediapipe(self, frame_bgr, want_handedness, follow):
        from mediapipe import Image, ImageFormat
        h, w = frame_bgr.shape[:2]
        detect_frame = frame_bgr
        if w > _DETECT_MAX_WIDTH:
            detect_frame = cv2.resize(frame_bgr, (_DETECT_MAX_WIDTH, round(h * _DETECT_MAX_WIDTH / w)),
                                      interpolation=cv2.INTER_AREA)
        mp_image = Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB))
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(self._last_ts_ms + 1, int((time.monotonic() - self._t0) * 1000))
        self._last_ts_ms = timestamp_ms
        result = self._detector.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None
        labels = [hl[0].category_name if hl else "" for hl in (result.handedness or [[]] * len(result.hand_landmarks))]
        centers = [(sum(lm[j].x for j in _PALM_IDS) / len(_PALM_IDS), sum(lm[j].y for j in _PALM_IDS) / len(_PALM_IDS))
                   for lm in result.hand_landmarks]
        idx, follow_ok = self._select(centers, labels, want_handedness, follow)
        P = np.array([(p.x * w, p.y * h) for p in result.hand_landmarks[idx]], dtype=np.float64)
        world = getattr(result, "hand_world_landmarks", None)
        W = (np.array([(p.x, p.y, p.z) for p in world[idx]], dtype=np.float64)
             if world and idx < len(world) and world[idx] else None)
        score = result.handedness[idx][0].score if result.handedness else 0.0
        return P, W, labels[idx], score, follow_ok

    def process(self, frame_bgr: np.ndarray, want_handedness: str | None = "Right",
                follow: bool = False) -> HandObservation:
        """Always returns whatever hand it found (for display/debugging),
        with `matches_target` telling the caller whether it's the hand they
        asked for. This deliberately does NOT hide non-matching hands, so a
        "wrong handedness label" failure looks different on screen than a
        "no hand detected at all" failure.

        All geometry (scale, rotation, pinch, gesture ratios) is computed in
        *pixel* space of the original frame, not in normalized [0,1] space:
        normalized x and y have different physical units on a 16:9 image, so
        distances/angles computed there are anisotropic - e.g. twisting the
        wrist changed hand_scale (and so forward reach), and the in-plane
        rotation angle was skewed. Pixel space makes both rotation-invariant
        and geometrically correct."""
        h, w = frame_bgr.shape[:2]
        if self._wilor is not None:
            got = self._infer_wilor(frame_bgr, want_handedness, follow)
        else:
            got = self._infer_mediapipe(frame_bgr, want_handedness, follow)
        if got is None:
            return HandObservation(present=False)
        P, W, handedness, handedness_score, follow_ok = got
        px = [(int(x), int(y)) for x, y in P]

        # Palm centre = centroid of the wrist + 4 knuckles. Five rigid-ish
        # points average down per-landmark noise, versus the single
        # middle-MCP point used before, and it doesn't wobble when fingers
        # flex.
        palm_px = P[_PALM_IDS].mean(axis=0)
        palm_xy = (float(palm_px[0] / w), float(palm_px[1] / h))
        wrist_xy = (float(P[WRIST, 0] / w), float(P[WRIST, 1] / h))

        label_matches = want_handedness is None or handedness == want_handedness
        now = time.monotonic()
        matches_target = label_matches
        if label_matches or follow_ok:
            matches_target = True
            self._last_match_t, self._last_match_xy = now, palm_xy
        elif (
            self._last_match_xy is not None
            and now - self._last_match_t < _HANDEDNESS_HOLD_S
            and math.hypot(palm_xy[0] - self._last_match_xy[0], palm_xy[1] - self._last_match_xy[1]) < _HANDEDNESS_HOLD_DIST
        ):
            # MediaPipe's left/right label flickers on borderline frames. A
            # hand that was the target a moment ago and hasn't moved is
            # still the same hand - don't let a one-frame label flip read
            # as "hand lost" downstream.
            matches_target = True
            self._last_match_t, self._last_match_xy = now, palm_xy

        wrist = P[WRIST]
        knuckle_vecs = P[_KNUCKLE_IDS] - wrist
        # W: (21, 3) metres, camera-aligned axes (WiLoR's MANO fit, or MediaPipe world landmarks)

        # --- Orientation-invariant geometry -----------------------------
        # 2D lengths shrink as the hand turns away from the camera
        # (foreshortening), so 2D hand size, pinch and twist all change with
        # palm orientation, not just with where the hand is. MediaPipe's
        # world landmarks are metric 3D with camera-aligned axes, so for any
        # rigid palm segment:   pixel length  ~=  (f / Z) * |world xy length|.
        # A least-squares fit of that ratio over the palm segments gives
        # f/Z - true distance - however the palm is turned.
        if W is not None:
            seg = _PALM_SEGMENTS
            px_len = np.linalg.norm(P[seg[:, 1]] - P[seg[:, 0]], axis=1)
            w_xy = np.linalg.norm(W[seg[:, 1], :2] - W[seg[:, 0], :2], axis=1)
            f_over_z = float((px_len * w_xy).sum() / max(float((w_xy * w_xy).sum()), 1e-12))
            knuckle_3d = float(np.linalg.norm(W[_KNUCKLE_IDS] - W[WRIST], axis=1).mean()) + 1e-6
            # Same units as before (px of wrist->knuckle at that distance, /
            # frame width) so existing calibration/HUD values still read sensibly.
            hand_scale = f_over_z * knuckle_3d / w
            # Pinch in 3D, relative to the hand's own 3D size: turning the
            # hand doesn't open or close the gripper.
            pinch_raw = float(np.linalg.norm(W[THUMB_TIP] - W[INDEX_TIP])) / knuckle_3d
            # Twist ("flat rotation" of the palm): image-plane angle of the
            # hand's 3D wrist->knuckles axis. `rotation_conf` = how much of
            # that axis lies in the image plane; when the fingers point at
            # the camera the angle is meaningless and callers hold it.
            axis3 = (W[_KNUCKLE_IDS] - W[WRIST]).mean(axis=0)
            rotation_rad = float(np.arctan2(axis3[0], -axis3[1]))
            rotation_conf = float(np.linalg.norm(axis3[:2]) / (np.linalg.norm(axis3) + 1e-9))
            a, b = W[INDEX_MCP] - W[WRIST], W[PINKY_MCP] - W[WRIST]
            nrm = np.cross(a, b)
            palm_facing = float(abs(nrm[2]) / (np.linalg.norm(nrm) + 1e-12))
        else:  # no world landmarks: 2D fallback (orientation-dependent)
            hand_scale_px = float(np.linalg.norm(knuckle_vecs, axis=1).mean()) + 1e-6
            hand_scale = hand_scale_px / w
            pinch_raw = float(np.linalg.norm(P[THUMB_TIP] - P[INDEX_TIP])) / hand_scale_px
            axis = knuckle_vecs.mean(axis=0)
            rotation_rad = float(np.arctan2(axis[0], -axis[1]))
            rotation_conf = 1.0
            palm_facing = 1.0
        # pinch/hand-size ratio runs ~0.1 (pinched) to ~1.3 (open hand).
        pinch_norm = float(np.clip((pinch_raw - 0.1) / (1.3 - 0.1), 0.0, 1.0))
        cross2d = float((P[INDEX_MCP, 0] - wrist[0]) * (P[PINKY_MCP, 1] - wrist[1])
                        - (P[INDEX_MCP, 1] - wrist[1]) * (P[PINKY_MCP, 0] - wrist[0]))
        palm_side = 1 if cross2d > 0 else -1 if cross2d < 0 else 0

        # Each finger's ratio computed once and compared against both
        # thresholds, rather than recomputing it per threshold.
        index_ratio = _finger_extension(P, WRIST, INDEX_TIP, INDEX_PIP)
        middle_ratio = _finger_extension(P, WRIST, MIDDLE_TIP, MIDDLE_PIP)
        ring_ratio = _finger_extension(P, WRIST, RING_TIP, RING_PIP)
        pinky_ratio = _finger_extension(P, WRIST, PINKY_TIP, PINKY_PIP)
        thumb_ratio = _finger_extension(P, WRIST, THUMB_TIP, THUMB_IP)

        rude_gesture = (
            middle_ratio > _EXTENDED_RATIO
            and index_ratio < _CURLED_RATIO
            and ring_ratio < _CURLED_RATIO
            and pinky_ratio < _CURLED_RATIO
        )
        rock_gesture = (
            thumb_ratio > _EXTENDED_RATIO
            and pinky_ratio > _EXTENDED_RATIO
            and index_ratio < _CURLED_RATIO
            and middle_ratio < _CURLED_RATIO
            and ring_ratio < _CURLED_RATIO
        )

        return HandObservation(
            present=True,
            matches_target=matches_target,
            palm_xy_norm=palm_xy,
            wrist_xy_norm=wrist_xy,
            pinch_norm=pinch_norm,
            rotation_rad=rotation_rad,
            rotation_conf=rotation_conf,
            hand_scale=hand_scale,
            palm_facing=palm_facing,
            palm_side=palm_side,
            rude_gesture=rude_gesture,
            rock_gesture=rock_gesture,
            landmarks_px=px,
            handedness=handedness,
            handedness_score=handedness_score,
        )

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
        if self._wilor is not None:
            self._wilor.close()


def _finger_extension(P: np.ndarray, wrist_idx: int, tip_idx: int, pip_idx: int) -> float:
    """Ratio of (tip's distance from wrist) to (pip's distance from
    wrist), on pixel-space points P. An extended finger's tip sits well
    beyond its own pip joint; a curled finger folds its tip back toward the
    palm, so its tip ends up about as close to (or closer to) the wrist as
    its own pip. Purely distance-based, so - unlike comparing landmark
    y-coordinates - it doesn't care how the hand is rotated in-plane."""
    wrist = P[wrist_idx]
    return float(np.linalg.norm(P[tip_idx] - wrist) / (np.linalg.norm(P[pip_idx] - wrist) + 1e-6))


_ENGAGE_GUIDE_TEXT = "PLACE HAND HERE"


def _outlined(frame, text, org, scale, color, thick):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thick + max(3, thick), cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _fit_scale(text: str, scale: float, thick: int, max_w: int) -> float:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return scale if tw <= max_w else scale * max_w / tw


def draw_engage_guide(
    frame_bgr: np.ndarray,
    center_px: tuple[int, int],
    radius_px: int,
    color: tuple[int, int, int],
    progress: float | None = None,
    text: str = _ENGAGE_GUIDE_TEXT,
    seconds_left: float | None = None,
) -> None:
    """Draws the engage-zone guide: a target circle (with a progress ring
    while the hold is counting), a big outlined prompt above it (e.g.
    "PLACE LEFT HAND HERE", or "HOLD STILL" while counting), and the
    seconds remaining as a large number inside the circle.

    Sized for reading from a few metres away: the prompt is about 1/3 of
    the circle's diameter tall, with a black outline so it reads over any
    background. Plain instruction text rather than a hand-shaped icon: a
    specific finger pose there read as "match this exact gesture" to people
    trying it, when all the zone actually asks for is the configured hand
    held still inside the circle."""
    cx, cy = center_px
    h, w = frame_bgr.shape[:2]
    ring = max(2, radius_px // 25)
    cv2.circle(frame_bgr, (cx, cy), radius_px, (0, 0, 0), ring + 4, cv2.LINE_AA)
    cv2.circle(frame_bgr, (cx, cy), radius_px, color, ring, cv2.LINE_AA)
    if progress is not None:
        pr = radius_px + ring * 3
        cv2.ellipse(
            frame_bgr, (cx, cy), (pr, pr), 0,
            -90, -90 + 360 * max(0.0, min(1.0, progress)),
            (0, 255, 255), ring * 3, cv2.LINE_AA,
        )

    # Prompt above the circle. Scale follows the circle (which already
    # follows the window size), capped so it never runs off the screen.
    thick = max(2, radius_px // 22)
    scale = _fit_scale(text, radius_px / 60.0, thick, int(w * 0.9))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    ty = cy - radius_px - ring * 4 - base - th // 3
    ty = max(th + 4, ty)
    _outlined(frame_bgr, text, (cx - tw // 2, ty), scale, color, thick)

    if seconds_left is not None:
        num = str(max(1, int(np.ceil(seconds_left))))
        nthick = max(3, radius_px // 14)
        nscale = radius_px / 30.0
        (nw, nh), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, nscale, nthick)
        _outlined(frame_bgr, num, (cx - nw // 2, cy + nh // 2), nscale, (0, 255, 255), nthick)


def draw_landmarks(frame_bgr: np.ndarray, obs: HandObservation) -> None:
    if not obs.present or not obs.landmarks_px:
        return
    # matched (target) hand draws green; a detected-but-wrong hand draws
    # orange, so "no hand at all" vs. "wrong hand seen" look different.
    line_color = (0, 220, 0) if obs.matches_target else (0, 140, 255)
    for i, j in HAND_CONNECTIONS:
        cv2.line(frame_bgr, obs.landmarks_px[i], obs.landmarks_px[j], line_color, 2)
    for idx, (x, y) in enumerate(obs.landmarks_px):
        color = (0, 120, 255) if idx in (THUMB_TIP, INDEX_TIP) else line_color
        cv2.circle(frame_bgr, (x, y), 4, color, -1)
    cv2.line(
        frame_bgr,
        obs.landmarks_px[THUMB_TIP],
        obs.landmarks_px[INDEX_TIP],
        (0, 120, 255),
        2,
    )
