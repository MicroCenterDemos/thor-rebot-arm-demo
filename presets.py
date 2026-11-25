"""Named preset save/load overlay for app.py.

Opened via its own floppy-disk icon (left of the box-editor cube icon).
Up to NUM_SLOTS named slots, each capturing the current workspace-box
bounds + invert flags + gripper-open value (see CAPTURED_* below) as one
snapshot. Persisted to presets.json (next to this file) so they survive
between runs of the app - unlike everything else in settings_panel.py /
box_editor.py, which resets to mapping.py's defaults on every launch.

Click a slot's name to rename it (type, Enter to confirm, Esc to cancel -
app.py routes keystrokes here first while renaming, so 'q'/space don't
trigger quit/e-stop mid-name-entry). Save captures the *current* live
mapping.py values into that slot; Load applies a slot's saved values back.
Loading is safe to do mid-session: everything it touches is read live,
every frame, by the same step-clamped path (robot_control.update_arm_
target's MAX_STEP_M/MAX_ROT_STEP_RAD) that already prevents big jumps from
any other cause - a preset load can't bypass that.

All layout constants below are in BASE_W x BASE_H (app.py's design
baseline) pixel units; __init__ scales them by frame_w/frame_h (the *real*
capture resolution it's given) so this still looks right - not stretched
or tiny - at whatever resolution app.py actually negotiated with the
camera/display, same as settings_panel.py/box_editor.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

import mapping
from ui_layout import ICON_GAP, ICON_LABEL_H, ICON_SIZE, SAFE_MARGIN, draw_icon_label, draw_icon_tile

PRESETS_PATH = Path(__file__).parent / "presets.json"
NUM_SLOTS = 3
MAX_NAME_LEN = 18

# All pixel constants below are in BASE_W x BASE_H units, like
# settings_panel.py/box_editor.py - __init__ scales them by the *real*
# frame_w/frame_h it's given.
BASE_W, BASE_H = 960, 540

# SAFE_MARGIN (not a raw small margin): clears app.py's caution-tape border
# instead of rendering partly underneath it.
ICON_MARGIN = SAFE_MARGIN

PANEL_W = 320
ROW_H = 46
PANEL_TOP_PAD = 34
PANEL_BOTTOM_PAD = 12
# Clearance below the button row (app.py: SAFE_MARGIN top + 40px tall
# buttons), plus a gap - kept as its own constant rather than importing
# app.py's button geometry (would be a circular import; app.py imports this
# module already).
PANEL_TOP_Y = 90

# The exact mapping.py attributes a preset captures - deliberately just
# "motor bounds and inversions" (+ gripper range, which is the same kind of
# per-axis bound, just for the gripper instead of a box face) - not the
# hand selector or anything engage-gate related.
RANGE_ATTRS = ("BOX_X_RANGE", "BOX_Y_RANGE", "BOX_Z_RANGE")
FLAG_ATTRS = (
    "INVERT_LATERAL", "INVERT_HEIGHT", "INVERT_TILT", "INVERT_DEPTH",
    "INVERT_JOINT5", "INVERT_ROTATION",
)
SCALAR_ATTRS = ("GRIPPER_OPEN",)


def _default_slots() -> list[dict]:
    return [{"name": f"Preset {i + 1}", "data": None} for i in range(NUM_SLOTS)]


def _load_all() -> list[dict]:
    if PRESETS_PATH.exists():
        try:
            raw = json.loads(PRESETS_PATH.read_text())
            slots = raw.get("slots", [])
            # Pad/truncate defensively in case the file's stale or hand-edited.
            slots = (slots + _default_slots())[:NUM_SLOTS]
            for i, s in enumerate(slots):
                s.setdefault("name", f"Preset {i + 1}")
                s.setdefault("data", None)
            return slots
        except Exception:  # noqa: BLE001 - corrupt file shouldn't crash the app
            print(f"[presets] failed to read {PRESETS_PATH}, starting fresh")
    return _default_slots()


def _save_all(slots: list[dict]) -> None:
    try:
        PRESETS_PATH.write_text(json.dumps({"slots": slots}, indent=2))
    except Exception as e:  # noqa: BLE001
        print(f"[presets] failed to save: {e}")


def _point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


class PresetsPanel:
    def __init__(self, frame_w: int, frame_h: int, right_edge_x: int):
        """right_edge_x: the x-coordinate this panel's icon should sit just
        left of (pass the box-editor icon's left edge, so these two icons
        stay adjacent regardless of either one's own size)."""
        self.open = False
        self.slots = _load_all()
        self.renaming_slot: int | None = None
        self.rename_buffer = ""
        self.resize(frame_w, frame_h, right_edge_x)

    def resize(self, frame_w: int, frame_h: int, right_edge_x: int) -> None:
        """Recompute layout for a new render size - see SettingsPanel.resize
        for why this is separate from __init__ (called every frame the
        actual window size changes; must not disturb slots/rename state).
        right_edge_x must be recomputed by the caller first (it's the
        box-editor icon's left edge, which itself moves on resize)."""
        self.scale = min(frame_w / BASE_W, frame_h / BASE_H)

        def s(v: float) -> int:
            return max(1, int(round(v * self.scale)))

        self._s = s
        icon_size, icon_margin, icon_gap = s(ICON_SIZE), s(ICON_MARGIN), s(ICON_GAP)
        panel_w, row_h = s(PANEL_W), s(ROW_H)
        panel_top_pad, panel_bottom_pad = s(PANEL_TOP_PAD), s(PANEL_BOTTOM_PAD)

        ix1 = right_edge_x - icon_gap
        ix0 = ix1 - icon_size
        iy0 = icon_margin
        iy1 = iy0 + icon_size
        self.icon_box = (ix0, iy0, ix1, iy1)

        # Top-left, deliberately *not* anchored under its own icon (which
        # stays up in the top-right icon row with settings/box-editor) -
        # app.py also enforces only one of the three icon-panels being open
        # at a time now, so this and the other two no longer need to avoid
        # each other by position alone, but top-left is still clear of the
        # button row and the bottom-left HUD text, so it stays here.
        # SAFE_MARGIN clears the border on the left; PANEL_TOP_Y clears the
        # button row on top.
        px0 = s(SAFE_MARGIN)
        px1 = px0 + panel_w
        py0 = s(PANEL_TOP_Y)
        py1 = py0 + panel_top_pad + NUM_SLOTS * row_h + panel_bottom_pad
        self.panel_box = (px0, py0, px1, py1)

        self.name_boxes = []
        self.save_boxes = []
        self.load_boxes = []
        y = py0 + panel_top_pad
        for _ in range(NUM_SLOTS):
            self.name_boxes.append((px0 + s(10), y, px0 + s(170), y + row_h - s(10)))
            self.save_boxes.append((px0 + s(180), y, px0 + s(245), y + row_h - s(10)))
            self.load_boxes.append((px0 + s(255), y, px1 - s(10), y + row_h - s(10)))
            y += row_h

    # -- data capture/apply ------------------------------------------------
    def _capture_current(self) -> dict:
        data = {}
        for a in RANGE_ATTRS:
            data[a] = list(getattr(mapping, a))
        for a in FLAG_ATTRS:
            data[a] = bool(getattr(mapping, a))
        for a in SCALAR_ATTRS:
            data[a] = float(getattr(mapping, a))
        return data

    def _apply(self, data: dict) -> None:
        for a in RANGE_ATTRS:
            if a in data:
                setattr(mapping, a, tuple(data[a]))
        for a in FLAG_ATTRS:
            if a in data:
                setattr(mapping, a, data[a])
        for a in SCALAR_ATTRS:
            if a in data:
                setattr(mapping, a, data[a])

    def close(self) -> None:
        """Public close, for app.py to enforce only one of the three
        icon-panels (settings/box-editor/presets) being open at a time -
        see settings_panel.SettingsPanel.close for why. Commits any
        in-progress rename first, same as every other way of leaving the
        renaming state (see _commit_rename's docstring)."""
        self._commit_rename()
        self.open = False

    # -- mouse handling -----------------------------------------------------
    def handle_mouse(self, event, x, y) -> bool:
        if event == cv2.EVENT_LBUTTONDOWN:
            if _point_in_box(x, y, self.icon_box):
                self._commit_rename()
                self.open = not self.open
                return True
            if not self.open:
                return False
            if _point_in_box(x, y, self.panel_box):
                self._handle_click(x, y)
                return True
            self._commit_rename()
            self.open = False
            return True
        return False

    def _commit_rename(self) -> None:
        """Save whatever's currently typed, if a rename is in progress.
        Called on *any* click away from the name box being edited (icon,
        Save/Load, another slot, outside the panel) - Enter is documented
        as "confirm", but requiring it as the *only* way to commit was the
        actual bug: click anywhere else and the typed name was silently
        discarded, and the next launch would show the old name again since
        nothing had actually been saved to presets.json."""
        if self.renaming_slot is None:
            return
        typed = self.rename_buffer.strip()
        if typed:
            self.slots[self.renaming_slot]["name"] = typed[:MAX_NAME_LEN]
            _save_all(self.slots)
        self.renaming_slot = None

    def _handle_click(self, x, y) -> None:
        for i in range(NUM_SLOTS):
            if _point_in_box(x, y, self.name_boxes[i]):
                if self.renaming_slot == i:
                    return  # already editing this one - clicking it again is a no-op
                self._commit_rename()  # commit whatever slot was being edited, if any
                self.renaming_slot = i
                # Start blank rather than pre-filled - there's no "select
                # all" gesture available here, so pre-filling would just
                # mean backspacing through the old name before typing a new
                # one. Committing with an empty buffer keeps the old name,
                # so this doesn't cost you anything if you only meant to
                # look, not rename.
                self.rename_buffer = ""
                return
            if _point_in_box(x, y, self.save_boxes[i]):
                self._commit_rename()
                self.slots[i]["data"] = self._capture_current()
                _save_all(self.slots)
                return
            if _point_in_box(x, y, self.load_boxes[i]):
                self._commit_rename()
                if self.slots[i]["data"] is not None:
                    self._apply(self.slots[i]["data"])
                return
        self._commit_rename()  # clicked inside the panel but not on any control

    # -- keyboard handling (rename text entry) -------------------------------
    def handle_key(self, key: int) -> bool:
        """Call this before treating `key` as a global hotkey. Returns True
        if a rename is in progress and the key was consumed - the caller
        should not also act on it (e.g. 'q' shouldn't quit while typing a
        name that happens to contain a 'q')."""
        if self.renaming_slot is None:
            return False
        if key in (13, 10):  # Enter
            self._commit_rename()
        elif key == 27:  # Esc
            self.renaming_slot = None
        elif key in (8, 127):  # Backspace
            self.rename_buffer = self.rename_buffer[:-1]
        elif 32 <= key <= 126 and len(self.rename_buffer) < MAX_NAME_LEN:
            self.rename_buffer += chr(key)
        return True

    # -- drawing --------------------------------------------------------------
    def draw(self, frame) -> None:
        self._draw_icon(frame)
        if self.open:
            self._draw_panel(frame)

    def _draw_icon(self, frame) -> None:
        x0, y0, x1, y1 = self.icon_box
        s = self._s
        color = draw_icon_tile(frame, self.icon_box, self.open, s)
        # floppy-disk glyph: solid body, dark label area, shutter on top
        cv2.rectangle(frame, (x0 + s(10), y0 + s(9)), (x1 - s(10), y1 - s(9)), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0 + s(15), y0 + s(9)), (x1 - s(15), y0 + s(19)), (30, 30, 30), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x1 - s(22), y0 + s(11)), (x1 - s(18), y0 + s(17)), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0 + s(14), y1 - s(21)), (x1 - s(14), y1 - s(12)), (30, 30, 30), -1, cv2.LINE_AA)
        draw_icon_label(frame, self.icon_box, "PRESETS", self.open, self.scale)

    def _draw_panel(self, frame) -> None:
        x0, y0, x1, y1 = self.panel_box
        s = self._s
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), s(1))
        cv2.putText(frame, "Presets (bounds + inversions)", (x0 + s(10), y0 + s(22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * self.scale, (255, 255, 255), s(1), cv2.LINE_AA)

        for i in range(NUM_SLOTS):
            nb, sb, lb = self.name_boxes[i], self.save_boxes[i], self.load_boxes[i]

            if self.renaming_slot == i:
                label, ncolor, nfill = self.rename_buffer + "_", (0, 0, 0), (0, 220, 220)
            else:
                label, ncolor, nfill = self.slots[i]["name"], (255, 255, 255), (60, 60, 60)
            cv2.rectangle(frame, (nb[0], nb[1]), (nb[2], nb[3]), nfill, -1, cv2.LINE_AA)
            cv2.rectangle(frame, (nb[0], nb[1]), (nb[2], nb[3]), (255, 255, 255), s(1), cv2.LINE_AA)
            cv2.putText(frame, label[:16], (nb[0] + s(6), nb[3] - s(9)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * self.scale, ncolor, s(1), cv2.LINE_AA)

            cv2.rectangle(frame, (sb[0], sb[1]), (sb[2], sb[3]), (0, 140, 0), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (sb[0], sb[1]), (sb[2], sb[3]), (255, 255, 255), s(1), cv2.LINE_AA)
            cv2.putText(frame, "Save", (sb[0] + s(8), sb[3] - s(9)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * self.scale, (255, 255, 255), s(1), cv2.LINE_AA)

            has_data = self.slots[i]["data"] is not None
            lcolor = (0, 90, 170) if has_data else (55, 55, 55)
            cv2.rectangle(frame, (lb[0], lb[1]), (lb[2], lb[3]), lcolor, -1, cv2.LINE_AA)
            cv2.rectangle(frame, (lb[0], lb[1]), (lb[2], lb[3]), (255, 255, 255), s(1), cv2.LINE_AA)
            cv2.putText(frame, "Load", (lb[0] + s(8), lb[3] - s(9)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * self.scale, (255, 255, 255), s(1), cv2.LINE_AA)
