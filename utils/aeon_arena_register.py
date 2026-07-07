"""
aeon_arena_register.py
─────────────────────────────────────────────────────────────────
Interactive registration of arena objects (Shelter / Object) and
arena boundary from AEON video + timestamped CSV annotations.

Mirrors the click-callback paradigm in register.py but targets the
AEON/DataJoint context:
  - No dependency on behave_analysis or settings_process
  - Reads a CSV of timestamped annotations and lets the user pick
    which timestamps to annotate
  - First annotated frame: user draws the arena circle
  - All frames: user draws polygons around objects and labels them
    as 'Shelter' or 'Object'
  - Output: JSON file with arena boundary + per‑object polygon
    coordinates (plus bounding boxes), compatible with downstream
    SLEAP / Neuropixels analysis

Usage
─────
    python aeon_arena_register.py \
        --video /path/to/session.avi \
        --csv   /path/to/annotations.csv \
        --ts_col timestamp_s \            # CSV column holding seconds
        --output arena_registration.json

    # or import and call programmatically:
    from aeon_arena_register import AEONArenaRegister
    reg = AEONArenaRegister(video_path, csv_path, ts_col='timestamp_s')
    reg.run()
    reg.save('arena_registration.json')

Controls (printed at runtime)
─────────────────────────────
  Arena frame  : drag to draw circle (centre + radius)
  Object frames: click to add polygon vertices; [ENTER] finalise
  [ENTER]      : confirm current annotation and move to next timestamp
  [d]          : delete last vertex on current polygon
  [s]          : skip this timestamp
  [q]          : quit and save what has been collected so far
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class ArenaBoundary:
    cx: int
    cy: int
    radius: int
    frame_index: int
    _frame: int
    timestamp_s: float


@dataclass
class ObjectAnnotation:
    identity: str          # 'Shelter' | 'Object'
    label: str             # user-supplied name, e.g. 'Shelter A'
    x: int                 # top‑left x of bounding box (derived from polygon)
    y: int                 # top‑left y
    w: int                 # width
    h: int                 # height
    cx: int                # bbox centre x
    cy: int                # bbox centre y
    frame_index: int
    _frame: int
    timestamp_s: float
    polygon: list[tuple[int, int]] = field(default_factory=list)  # vertices in image coords


@dataclass
class AEONArenaRegistration:
    video_path: str
    csv_path: str
    arena_boundary: Optional[ArenaBoundary] = None
    objects: list[ObjectAnnotation] = field(default_factory=list)

    def to_dict(self):
        d = {
            'video_path': self.video_path,
            'csv_path': self.csv_path,
            'arena_boundary': asdict(self.arena_boundary) if self.arena_boundary else None,
            'objects': [asdict(o) for o in self.objects],
        }
        return d

    def save(self, path: str | Path):
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        print(f'\n[✓] Saved registration to {path}')


# ─── Drawing state ────────────────────────────────────────────────────────────

class _DrawState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.drawing = False
        self.start: tuple[int, int] = (0, 0)
        self.end:   tuple[int, int] = (0, 0)
        self.done   = False
        self.confirmed = False
        self.deleted = False
        self.skipped = False
        self.quit    = False
        self.points: list[tuple[int, int]] = []

        # Navigation state
        self.current_frame_idx = 0
        self.current_timestamp = 0.0
        self.base_frame_idx = 0
        self.base_timestamp = 0.0

        # polygon‑specific
        self.points: list[tuple[int, int]] = []


def _rect_callback(event, x, y, flags, state: _DrawState):
    if event == cv2.EVENT_LBUTTONDOWN:
        state.drawing = True
        state.done    = False
        state.start   = (x, y)
        state.end     = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state.drawing:
        state.end = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        state.drawing = False
        state.end     = (x, y)
        state.done    = True


def _circle_callback(event, x, y, flags, state: _DrawState):
    """Drag to define circle: start = one edge, end = opposite edge."""
    _rect_callback(event, x, y, flags, state)   # reuse drag logic


def _polygon_callback(event, x, y, flags, state: _DrawState):
    """Left‑click to add a vertex to the current polygon."""
    if event == cv2.EVENT_LBUTTONDOWN:
        state.points.append((x, y))
        state.done = False   # polygon is not yet finalised


# ─── Rendering helpers ────────────────────────────────────────────────────────

COLORS = {
    'Shelter': (60, 20, 220),   # Crimson red  (BGR)
    'Object':  (255, 218, 3),   # Sunflower Yellow
    'arena':   (34, 139, 34),   # Forest Green
    'preview': (200, 200, 200),
}

def _draw_annotations_on(img: np.ndarray,
                          arena: Optional[ArenaBoundary],
                          objects: list[ObjectAnnotation],
                          current_ts: float) -> np.ndarray:
    """Return a copy of img with all saved annotations overlaid."""
    out = img.copy()

    if arena is not None:
        cv2.circle(out, (arena.cx, arena.cy), arena.radius,
                   COLORS['arena'], 2, lineType=cv2.LINE_AA)
        cv2.putText(out, 'Arena boundary',
                    (arena.cx - arena.radius + 4, arena.cy - arena.radius + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS['arena'], 1, cv2.LINE_AA)

    for ann in objects:
        if ann.timestamp_s != current_ts:
            continue
        c = COLORS.get(ann.identity, (128, 128, 128))
        # Draw polygon if available, otherwise fall back to bbox (backward compatibility)
        if ann.polygon:
            pts = np.array(ann.polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], True, c, 2, lineType=cv2.LINE_AA)
            # Draw label near the top‑left corner of the bounding box
            label_x, label_y = ann.x, ann.y - 6
            if label_y < 0:
                label_y = ann.y + 12
            cv2.rectangle(out, (ann.x, ann.y), (ann.x + 6 * len(ann.label) + 4, ann.y + 16), c, -1)
            cv2.putText(out, ann.label, (ann.x + 2, ann.y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            # Legacy rectangle drawing
            cv2.rectangle(out, (ann.x, ann.y), (ann.x + ann.w, ann.y + ann.h), c, 2)
            label_bg_pt2 = (ann.x + 6 * len(ann.label) + 4, ann.y + 16)
            cv2.rectangle(out, (ann.x, ann.y), label_bg_pt2, c, -1)
            cv2.putText(out, ann.label, (ann.x + 2, ann.y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _overlay_help(img: np.ndarray, lines: list[str]) -> np.ndarray:
    out = img.copy()
    y = 18
    for line in lines:
        cv2.putText(out, line, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        y += 16
    return out


def _open_window(win: str, image: np.ndarray, callback, state: _DrawState) -> None:
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, image)
    cv2.waitKey(1)
    cv2.setMouseCallback(win, callback, state)


# ─── Main class ───────────────────────────────────────────────────────────────

class AEONArenaRegister:
    """
    Parameters
    ----------
    video_path : str | Path
    csv_path   : str | Path
    ts_col     : str
        Name of the column in the CSV that contains timestamps in seconds.
    identity_choices : list[str]
        Object identity options presented to the user.
    """

    IDENTITY_CHOICES = ['Shelter', 'Object']

    def __init__(self,
                 video_path: str | Path,
                 csv_path:   str | Path,
                 ts_col:     str = 'timestamp_s',
                 identity_choices: list[str] | None = None):

        self.video_path = Path(video_path)
        self.csv_path   = Path(csv_path)
        self.ts_col     = ts_col
        self.identity_choices = identity_choices or self.IDENTITY_CHOICES

        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 30.0

        self.registration = AEONArenaRegistration(
            video_path=str(self.video_path),
            csv_path=str(self.csv_path),
        )

    # ── public API ────────────────────────────────────────────────────────────

    def run(self) -> AEONArenaRegistration:
        """Step through every timestamp in the CSV and collect annotations."""
        timestamps = self._load_timestamps()
        if not timestamps:
            print('[!] No valid timestamps found in CSV. Exiting.')
            return self.registration

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise IOError(f'Cannot open video: {self.video_path}')
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0

        print(f'\n{"─"*60}')
        print(f'  AEON Arena Registration (Polygon mode)')
        print(f'  Video : {self.video_path.name}')
        print(f'  Frames: {int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))}  FPS: {self._fps:.1f}')
        print(f'  Timestamps to annotate: {len(timestamps)}')
        print(f'{"─"*60}\n')

        is_first = True
        for i, ts in enumerate(timestamps):
            print(f'\n[{i+1}/{len(timestamps)}] Timestamp {ts:.3f} s')
            frame = self._seek_frame(ts)
            if frame is None:
                print(f'  [!] Could not read frame at t={ts:.3f}s — skipping')
                continue

            if is_first:
                print('  → Draw ARENA BOUNDARY: drag to define the circle')
                cancelled = self._annotate_arena(frame, ts)
                if cancelled:
                    break
                is_first = False

            print('  → Draw OBJECTS: click to add polygon vertices. [ENTER]=finalise polygon, [d]=delete last vertex, [s]=skip frame, [q]=quit')
            cancelled = self._annotate_objects(frame, ts)
            if cancelled:
                break

        self._cap.release()
        cv2.destroyAllWindows()
        return self.registration

    def save(self, output_path: str | Path):
        self.registration.save(output_path)

    # ── internal: I/O ─────────────────────────────────────────────────────────

    def _load_timestamps(self) -> list[float]:
        df = pd.read_csv(self.csv_path)
        if self.ts_col not in df.columns:
            # try a fuzzy match
            candidates = [c for c in df.columns if 'Seconds' in c.lower() or 'ts' in c.lower()]
            if not candidates:
                raise ValueError(
                    f'Column "{self.ts_col}" not found in CSV. '
                    f'Available columns: {list(df.columns)}'
                )
            self.ts_col = candidates[0]
            print(f'[!] ts_col not found; using "{self.ts_col}" instead')
        return df[self.ts_col].dropna().sort_values().tolist()

    def _seek_frame(self, ts_s: float) -> np.ndarray | None:
        frame_idx = int(ts_s * self._fps)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cap.read()
        return frame if ret else None

    # ── internal: arena circle ────────────────────────────────────────────────

    def _annotate_arena(self, frame: np.ndarray, ts: float) -> bool:
        """Returns True if user quit without confirming."""
        state = _DrawState()
        win = 'AEON - Arena boundary (drag circle, ENTER to confirm, q to quit)'

        help_lines = [
            'Drag to draw arena boundary circle',
            '[ENTER] confirm   [r] redo   [q] quit',
        ]

        _open_window(win, frame, _circle_callback, state)

        while True:
            display = _draw_annotations_on(frame, self.registration.arena_boundary,
                                            self.registration.objects, ts)
            display = _overlay_help(display, help_lines)

            if state.drawing or state.done:
                # derive circle from bounding box of drag
                cx = (state.start[0] + state.end[0]) // 2
                cy = (state.start[1] + state.end[1]) // 2
                r  = int(np.hypot(state.end[0] - state.start[0],
                                  state.end[1] - state.start[1]) / 2)
                color = COLORS['arena'] if state.done else COLORS['preview']
                cv2.circle(display, (cx, cy), r, color, 2, cv2.LINE_AA)
                if state.done:
                    cv2.putText(display, f'cx={cx} cy={cy} r={r}',
                                (cx - r + 4, cy + r - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS['arena'], 1)

            cv2.imshow(win, display)
            key = cv2.waitKey(10) & 0xFF

            if key == ord('q'):
                cv2.destroyWindow(win)
                return True  # quit signal

            if key == 13 and state.done:  # ENTER
                cx = (state.start[0] + state.end[0]) // 2
                cy = (state.start[1] + state.end[1]) // 2
                r  = max(1, int(np.hypot(state.end[0] - state.start[0],
                                         state.end[1] - state.start[1]) / 2))
                frame_idx = int(ts * self._fps)
                self.registration.arena_boundary = ArenaBoundary(
                    cx=cx, cy=cy, radius=r,
                    frame_index=frame_idx, _frame=frame_idx, timestamp_s=ts,
                )
                print(f'  [✓] Arena boundary saved: cx={cx}, cy={cy}, r={r} px')
                cv2.destroyWindow(win)
                return False

            if key == ord('r'):
                state.reset()

    # ── internal: object polygons ──────────────────────────────────────────────

    def _annotate_objects(self, frame: np.ndarray, ts: float) -> bool:
        """
        Lets the user draw polygons on the frame.
        After each polygon (Enter) the terminal prompts for identity + label.
        Navigation: a/d (1 frame), A/D (5 frames).
        Returns True if user quit.
        """
        state = _DrawState()
        win = 'AEON - Objects (click vertices, ENTER finalise, a/d navigate, s skip, q quit)'

        # Initialise navigation state from the CSV timestamp
        base_frame_idx = int(ts * self._fps)
        state.current_frame_idx = base_frame_idx
        state.base_frame_idx = base_frame_idx
        state.current_timestamp = ts
        state.base_timestamp = ts

        help_lines = [
            'Click to add polygon vertices; ENTER to finalise',
            'a/d 1 frame   |   A/D 5 frames',
            '[d] delete last vertex   [s] skip frame   [q] quit'
        ]

        frame_objects: list[ObjectAnnotation] = []

        def get_frame(idx: int) -> np.ndarray | None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, f = self._cap.read()
            return f if ret else None

        # Set mouse callback once
        _open_window(win, frame, _polygon_callback, state)

        while True:
            # Load frame at current navigation position
            current_frame = get_frame(state.current_frame_idx)
            if current_frame is None:
                print(f'  [!] Cannot read frame {state.current_frame_idx}, staying')
                continue

            # Build display with all saved annotations + current polygon
            display = _draw_annotations_on(
                current_frame,
                self.registration.arena_boundary,
                self.registration.objects + frame_objects,
                state.current_timestamp
            )
            display = _overlay_help(display, help_lines)

            # Show current frame/timestamp on image
            cv2.putText(
                display,
                f'Frame {state.current_frame_idx}  t={state.current_timestamp:.3f}s  (base: {ts:.3f}s)',
                (8, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA
            )

            # Draw current polygon (vertices + lines)
            if len(state.points) > 0:
                pts = np.array(state.points, dtype=np.int32).reshape((-1, 1, 2))
                if len(state.points) > 1:
                    cv2.polylines(display, [pts], False, COLORS['preview'], 2, lineType=cv2.LINE_AA)
                for p in state.points:
                    cv2.circle(display, p, 3, COLORS['preview'], -1)

            cv2.imshow(win, display)
            key = cv2.waitKey(10) & 0xFF

            # --- Debug: print key code ---
            if key != 255:
                print(f'  [debug] key pressed: {key} (char: {chr(key) if 32 <= key <= 126 else "?"})')

            # --- Navigation: a/d for 1 frame, A/D for 5 frames ---
            step = 0
            if key == ord('a'):       # back 1
                step = -1
            elif key == ord('d'):     # forward 1
                step = 1
            elif key == ord('A'):     # back 5 (shift+a)
                step = -5
            elif key == ord('D'):     # forward 5 (shift+d)
                step = 5

            if step != 0:
                new_idx = state.current_frame_idx + step
                total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if 0 <= new_idx < total_frames:
                    state.current_frame_idx = new_idx
                    state.current_timestamp = new_idx / self._fps
                    state.points.clear()   # clear current polygon when navigating
                    print(f'  [↕] Navigated to frame {new_idx} (t={state.current_timestamp:.3f}s)')
                else:
                    print(f'  [!] Cannot go beyond frame range (0 – {total_frames-1})')
                continue   # re‑draw with new frame

            # --- Quit ---
            if key == ord('q'):
                self.registration.objects.extend(frame_objects)
                cv2.destroyWindow(win)
                return True

            # --- Skip frame (save whatever is drawn) ---
            if key == ord('s'):
                self.registration.objects.extend(frame_objects)
                print(f'  [–] Skipped (kept {len(frame_objects)} polygons from frame {state.current_frame_idx})')
                cv2.destroyWindow(win)
                return False

            # --- Delete last vertex of current polygon ---
            if key == ord('d') and not (key == ord('D')):  # avoid conflict with navigation
                if state.points:
                    removed = state.points.pop()
                    print(f'  [d] Deleted vertex {removed}')
                else:
                    print('  [d] No vertices to delete')

            # --- Finalise polygon (ENTER) ---
            if key == 13:  # ENTER
                if len(state.points) < 3:
                    print('  [!] Need at least 3 vertices for a polygon. Add more points.')
                    continue

                # Compute bounding box from polygon vertices
                xs = [p[0] for p in state.points]
                ys = [p[1] for p in state.points]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                w, h = x1 - x0, y1 - y0
                cx, cy = x0 + w // 2, y0 + h // 2

                identity = self._prompt_identity()
                label = self._prompt_label(identity)

                ann = ObjectAnnotation(
                    identity=identity,
                    label=label,
                    x=x0, y=y0, w=w, h=h,
                    cx=cx, cy=cy,
                    frame_index=state.current_frame_idx,          # use navigated frame
                    _frame=state.current_frame_idx,
                    timestamp_s=state.current_timestamp,          # use navigated timestamp
                    polygon=state.points.copy(),
                )
                frame_objects.append(ann)
                print(f'  [✓] {label} ({identity}) saved at frame {state.current_frame_idx} '
                    f'(t={state.current_timestamp:.3f}s) with {len(state.points)} vertices')
                state.points.clear()  # ready for next polygon
    # ── terminal prompts ──────────────────────────────────────────────────────

    def _prompt_identity(self) -> str:
        choices = self.identity_choices
        prompt = '  Identity [' + '/'.join(
            f'{i+1}={c}' for i, c in enumerate(choices)) + ']: '
        if sys.stdin is not None and sys.stdin.isatty():
            while True:
                raw = input(prompt).strip()
                if raw.isdigit() and 1 <= int(raw) <= len(choices):
                    return choices[int(raw) - 1]
                for c in choices:
                    if raw.lower() == c.lower():
                        return c
                print(f'  Please enter one of: {", ".join(choices)} or its number')

        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError as exc:
            raise RuntimeError(
                'Interactive stdin is unavailable and tkinter is not installed. '
                'Run from a terminal or install tkinter support.'
            ) from exc

        selection = {'value': choices[0]}
        dialog = tk.Tk()
        dialog.title('Select identity')
        dialog.geometry('320x140')
        dialog.resizable(False, False)

        tk.Label(dialog, text='Choose object identity:').pack(anchor='w', padx=12, pady=(12, 6))
        combo = ttk.Combobox(dialog, values=choices, state='readonly')
        combo.pack(fill='x', padx=12)
        combo.current(0)

        def accept() -> None:
            selection['value'] = combo.get() or choices[0]
            dialog.destroy()

        button_frame = tk.Frame(dialog)
        button_frame.pack(fill='x', padx=12, pady=12)
        tk.Button(button_frame, text='OK', command=accept).pack(side='right')
        tk.Button(button_frame, text='Cancel', command=dialog.destroy).pack(side='right', padx=(0, 8))

        dialog.bind('<Return>', lambda event: accept())
        dialog.mainloop()
        return selection['value']

    def _prompt_label(self, identity: str) -> str:
        prompt = f'  Label (default: {identity}): '
        if sys.stdin is not None and sys.stdin.isatty():
            raw = input(prompt).strip()
            return raw if raw else identity

        try:
            import tkinter as tk
        except ImportError as exc:
            raise RuntimeError(
                'Interactive stdin is unavailable and tkinter is not installed. '
                'Run from a terminal or install tkinter support.'
            ) from exc

        result = {'value': identity}
        dialog = tk.Tk()
        dialog.title('Enter label')
        dialog.geometry('360x150')
        dialog.resizable(False, False)

        tk.Label(dialog, text='Label for the selected object:').pack(anchor='w', padx=12, pady=(12, 6))
        entry = tk.Entry(dialog)
        entry.pack(fill='x', padx=12)
        entry.insert(0, identity)
        entry.select_range(0, tk.END)
        entry.focus_set()

        def accept() -> None:
            raw = entry.get().strip()
            result['value'] = raw if raw else identity
            dialog.destroy()

        button_frame = tk.Frame(dialog)
        button_frame.pack(fill='x', padx=12, pady=12)
        tk.Button(button_frame, text='OK', command=accept).pack(side='right')
        tk.Button(button_frame, text='Cancel', command=dialog.destroy).pack(side='right', padx=(0, 8))

        dialog.bind('<Return>', lambda event: accept())
        dialog.mainloop()
        return result['value']


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description='Interactive AEON arena object & boundary registration (polygon mode)'
    )
    p.add_argument('--video',   required=True, help='Path to video file')
    p.add_argument('--csv',     required=True, help='Path to timestamped annotations CSV')
    p.add_argument('--ts_col',  default='timestamp_s',
                   help='CSV column name containing timestamps in seconds (default: timestamp_s)')
    p.add_argument('--output',  default='aeon_arena_registration.json',
                   help='Output JSON path (default: aeon_arena_registration.json)')
    p.add_argument('--identities', nargs='+', default=['Shelter', 'Object'],
                   help='Object identity choices (default: Shelter Object)')
    return p.parse_args()


def main():
    args = _parse_args()
    reg = AEONArenaRegister(
        video_path=args.video,
        csv_path=args.csv,
        ts_col=args.ts_col,
        identity_choices=args.identities,
    )
    reg.run()
    reg.save(args.output)


if __name__ == '__main__':
    main()


# TODO: fix the indexing issue, it starts from the 0 the correct video now I believe!
# TODO: the wrong variable is noted into JSON for the annotated frame index.
# Change the logic of the annotation - currently the annotation starts with the message start but maybe it would be worth implementing to wait for the maintenance to end - would not work for this session. 
# TODO: Cross-check the the saved frame number with the actual frame number of the video.