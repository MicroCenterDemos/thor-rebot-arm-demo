"""Webcam hand tracking via MediaPipe Tasks HandLandmarker.

mediapipe 1.0.0 dropped the old `mediapipe.solutions.hands` convenience API,
so this uses the newer Tasks API directly, and draws the skeleton by hand
since `mediapipe.solutions.drawing_utils` is also gone.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat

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

# Handedness-flicker guard: a label flip within this window, with the palm
# still within this normalized distance of where the target hand last was,
# is treated as the same (target) hand.
_HANDEDNESS_HOLD_S = 0.4
_HANDEDNESS_HOLD_DIST = 0.10


@dataclass
class HandObservation:
    present: bool
    matches_target: bool = False                     # True iff handedness == what we asked for
    palm_xy_norm: tuple[float, float] = (0.5, 0.5)  # (x, y) in [0,1], image space
    pinch_norm: float = 0.0                          # 0 = pinched shut, 1 = fully open
    rotation_rad: float = 0.0                        # in-plane wrist twist; 0 = fingers pointing straight up
    hand_scale: float = 0.0                          # mean wrist-to-knuckle dist / frame width; depth proxy (bigger = closer)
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
    ):
        """min_detection_confidence gates *acquiring* a hand - first
        contact, or re-acquiring after tracking is fully lost - and stays
        strict so noise doesn't get accepted as a hand. min_tracking_
        confidence is deliberately looser: it covers both the hand-
        presence score (is the already-tracked hand still there, frame to
        frame) and the tracking IoU (is the previous frame's region still
        a good match), which together decide whether MediaPipe keeps
        riding the existing tracked region or throws it away and reruns
        full palm detection. A too-strict threshold here means an
        already-locked-on hand gets kicked back to fresh detection on
        every minor pose change/motion blur - and a fresh detection's ROI
        rarely lines up pixel-for-pixel with the one just discarded, so
        that shows up as a small landmark jitter/jump even though the same
        real hand never moved or left frame. Loosening it once already
        tracking (this app's own grace-period tolerance in app.py's
        _update_control handles genuine, longer drops) trades a little
        acquisition strictness for a visibly steadier stream while
        engaged."""
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts_ms = -1
        self._last_match_t = -1e9
        self._last_match_xy: tuple[float, float] | None = None

    def process(self, frame_bgr: np.ndarray, want_handedness: str | None = "Right") -> HandObservation:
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
        h, w = frame_bgr.shape[:2]  # original size - px below always scales to this, not the detector's input size
        detect_frame = frame_bgr
        if w > _DETECT_MAX_WIDTH:
            detect_h = round(h * _DETECT_MAX_WIDTH / w)
            detect_frame = cv2.resize(frame_bgr, (_DETECT_MAX_WIDTH, detect_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(self._last_ts_ms + 1, int((time.monotonic() - self._t0) * 1000))
        self._last_ts_ms = timestamp_ms
        result = self._detector.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return HandObservation(present=False)

        idx = 0
        if want_handedness is not None and result.handedness:
            match = next(
                (i for i, hlist in enumerate(result.handedness)
                 if hlist and hlist[0].category_name == want_handedness),
                None,
            )
            if match is not None:
                idx = match  # else fall through and just show hand[0] for debugging

        lm = result.hand_landmarks[idx]
        handedness = result.handedness[idx][0].category_name if result.handedness else ""
        handedness_score = result.handedness[idx][0].score if result.handedness else 0.0

        P = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float64)  # (21, 2) pixels
        px = [(int(x), int(y)) for x, y in P]

        # Palm centre = centroid of the wrist + 4 knuckles. Five rigid-ish
        # points average down per-landmark noise, versus the single
        # middle-MCP point used before, and it doesn't wobble when fingers
        # flex.
        palm_px = P[_PALM_IDS].mean(axis=0)
        palm_xy = (float(palm_px[0] / w), float(palm_px[1] / h))

        label_matches = want_handedness is None or handedness == want_handedness
        now = time.monotonic()
        matches_target = label_matches
        if label_matches:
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

        # Hand size: mean wrist->knuckle length over 4 fingers (noise on any
        # one landmark averages out), in pixels, normalized by frame width so
        # it's a dimensionless depth proxy (bigger = closer).
        wrist = P[WRIST]
        knuckle_vecs = P[_KNUCKLE_IDS] - wrist
        hand_scale_px = float(np.linalg.norm(knuckle_vecs, axis=1).mean()) + 1e-6
        hand_scale = hand_scale_px / w

        pinch_raw = float(np.linalg.norm(P[THUMB_TIP] - P[INDEX_TIP])) / hand_scale_px
        # Empirically pinch/hand-scale ratio runs ~0.1 (pinched) to ~1.3 (open hand).
        pinch_norm = float(np.clip((pinch_raw - 0.1) / (1.3 - 0.1), 0.0, 1.0))

        # In-plane wrist rotation: angle of the wrist -> mean-knuckle vector,
        # 0 when pointing straight up in the (already-mirrored) image,
        # positive = twisted clockwise. Image-plane only (2D), computed in
        # pixel space so it's not skewed by the frame's aspect ratio.
        axis = knuckle_vecs.mean(axis=0)
        rotation_rad = float(np.arctan2(axis[0], -axis[1]))

        # Palm orientation relative to the camera. The normal of the palm
        # plane (wrist, index knuckle, pinky knuckle) from MediaPipe's
        # *metric 3D* world landmarks; its component along the camera axis,
        # |n_z|, is 1 for a palm held flat to the camera and falls toward 0
        # as the hand turns edge-on - at which point the in-plane twist
        # angle, hand size and pinch are all unreliable (the old failure
        # mode: the wrist "twisting uncontrollably"). Which side faces the
        # camera comes from the sign of the *image-plane* winding of the
        # same three points: it flips when the hand turns over, whatever
        # the handedness label says, so callers just remember the sign seen
        # at engage and compare - no left/right-hand/mirroring assumptions.
        palm_facing = 1.0
        world = getattr(result, "hand_world_landmarks", None)
        if world and idx < len(world) and world[idx]:
            wl = world[idx]
            a = np.array([wl[INDEX_MCP].x - wl[WRIST].x, wl[INDEX_MCP].y - wl[WRIST].y, wl[INDEX_MCP].z - wl[WRIST].z])
            b = np.array([wl[PINKY_MCP].x - wl[WRIST].x, wl[PINKY_MCP].y - wl[WRIST].y, wl[PINKY_MCP].z - wl[WRIST].z])
            nrm = np.cross(a, b)
            nn = float(np.linalg.norm(nrm))
            if nn > 1e-9:
                palm_facing = float(abs(nrm[2]) / nn)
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
            pinch_norm=pinch_norm,
            rotation_rad=rotation_rad,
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
        self._detector.close()


def _finger_extension(P: np.ndarray, wrist_idx: int, tip_idx: int, pip_idx: int) -> float:
    """Ratio of (tip's distance from wrist) to (pip's distance from
    wrist), on pixel-space points P. An extended finger's tip sits well
    beyond its own pip joint; a curled finger folds its tip back toward the
    palm, so its tip ends up about as close to (or closer to) the wrist as
    its own pip. Purely distance-based, so - unlike comparing landmark
    y-coordinates - it doesn't care how the hand is rotated in-plane."""
    wrist = P[wrist_idx]
    return float(np.linalg.norm(P[tip_idx] - wrist) / (np.linalg.norm(P[pip_idx] - wrist) + 1e-6))


_ENGAGE_GUIDE_TEXT = "palm to camera - hold here"


def draw_engage_guide(
    frame_bgr: np.ndarray,
    center_px: tuple[int, int],
    radius_px: int,
    color: tuple[int, int, int],
    progress: float | None = None,
) -> None:
    """Draws the engage-zone guide: a target circle (optionally with a
    progress ring while the 3s hold is counting) plus "hold hand here to
    start" centered on it, in the given color. Plain instruction text
    rather than a hand-shaped icon: a specific finger pose there read as
    "match this exact gesture" to people trying it, when all the zone
    actually asks for is any part of the configured hand held still inside
    the circle - and text sidesteps having to mirror/redraw the icon for
    the left-hand vs. right-hand setting."""
    cx, cy = center_px
    cv2.circle(frame_bgr, (cx, cy), radius_px, color, 2, cv2.LINE_AA)
    if progress is not None:
        cv2.ellipse(
            frame_bgr, (cx, cy), (radius_px + 10, radius_px + 10), 0,
            -90, -90 + 360 * max(0.0, min(1.0, progress)),
            (0, 255, 255), 5, cv2.LINE_AA,
        )

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Sized off the circle's own radius (which already scales with
    # ui_scale via LOCK_ZONE_RADIUS * video height - see app.py's
    # _draw_gate_guide) rather than a fixed constant, so this stays
    # proportional to the zone circle at any window size.
    font_scale = max(0.35, min(0.75, radius_px / 190.0))
    thickness = max(1, round(font_scale * 2.2))
    (tw, th), _ = cv2.getTextSize(_ENGAGE_GUIDE_TEXT, font, font_scale, thickness)
    cv2.putText(
        frame_bgr, _ENGAGE_GUIDE_TEXT,
        (cx - tw // 2, cy + th // 2),
        font, font_scale, color, thickness, cv2.LINE_AA,
    )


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
