from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, List
import argparse

import cv2
import numpy as np


@dataclass
class ArenaBoundary:
    cx: int
    cy: int
    radius: int
    frame_index: int
    _frame: int
    hw_timestamp: int
    hw_counter: int
    timestamp_s: float


@dataclass
class ObjectAnnotation:
    identity: str          # 'Shelter' | 'Object'
    label: str             # user-supplied name
    x: int
    y: int
    w: int
    h: int
    cx: int
    cy: int
    frame_index: int
    _frame: int
    hw_timestamp: int
    hw_counter: int
    timestamp_s: float
    polygon: list[tuple[int, int]] = field(default_factory=list)
    video_path: str = ""


@dataclass
class AEONArenaRegistration:
    video_path: str
    frames: List[int]           # list of frame indices annotated
    arena_boundary: Optional[ArenaBoundary] = None
    objects: list[ObjectAnnotation] = field(default_factory=list)

    def to_dict(self):
        return {
            'video_path': self.video_path,
            'frames': self.frames,
            'arena_boundary': asdict(self.arena_boundary) if self.arena_boundary else None,
            'objects': [asdict(o) for o in self.objects],
        }

    @classmethod
    def load(cls, path: str | Path) -> "AEONArenaRegistration":
        path = Path(path)
        data = json.loads(path.read_text())
        arena_boundary = data.get("arena_boundary")
        return cls(
            video_path=data["video_path"],
            frames=data.get("frames", []),
            arena_boundary=(
                ArenaBoundary(**arena_boundary) if arena_boundary else None
            ),
            objects=[ObjectAnnotation(**annotation) for annotation in data.get("objects", [])],
        )

    def save(self, path: str | Path):
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        print(f'\n[✓] Saved registration to {path}')


# --- Drawing state (unchanged except added navigation fields) ---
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
        # Navigation
        self.current_frame_idx = 0
        self.current_timestamp = 0.0
        self.base_frame_idx = 0
        self.base_timestamp = 0.0


# --- Callbacks (unchanged) ---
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
    _rect_callback(event, x, y, flags, state)


def _polygon_callback(event, x, y, flags, state: _DrawState):
    if event == cv2.EVENT_LBUTTONDOWN:
        state.points.append((x, y))
        state.done = False


# --- Rendering helpers (unchanged) ---
COLORS = {
    'Shelter': (60, 20, 220),
    'Object':  (255, 218, 3),
    'arena':   (34, 139, 34),
    'preview': (200, 200, 200),
}

def _draw_annotations_on(img: np.ndarray,
                          arena: Optional[ArenaBoundary],
                          objects: list[ObjectAnnotation],
                          current_ts: float) -> np.ndarray:
    out = img.copy()
    if arena is not None:
        cv2.circle(out, (arena.cx, arena.cy), arena.radius,
                   COLORS['arena'], 2, lineType=cv2.LINE_AA)
        cv2.putText(out, 'Arena boundary',
                    (arena.cx - arena.radius + 4, arena.cy - arena.radius + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS['arena'], 1, cv2.LINE_AA)
    for ann in objects:
        c = COLORS.get(ann.identity, (128, 128, 128))
        if ann.polygon:
            pts = np.array(ann.polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], True, c, 2, lineType=cv2.LINE_AA)
            cv2.rectangle(out, (ann.x, ann.y), (ann.x + 6 * len(ann.label) + 4, ann.y + 16), c, -1)
            cv2.putText(out, ann.label, (ann.x + 2, ann.y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        else:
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


# --- Main class (REWRITTEN) ---
class AEONArenaRegister:
    """
    Interactive registration of arena boundary and object polygons for a list of frames.

    Parameters
    ----------
    video_path : str | Path
        Path to the video file.
    frames : list[int]
        List of frame indices to annotate.
    identity_choices : list[str], optional
        Object identity options presented to the user.
    fps : float, optional
        Frames per second of the video.
    arena_boundary : ArenaBoundary, optional
        If provided, the arena boundary is considered already set and will not be drawn.
    annotation_info : str, optional
        Descriptive text (e.g., annotation index, timestamp, message) to display in window title.
    """

    IDENTITY_CHOICES = ['Shelter', 'Object']

    def __init__(self,
                 video_path: str | Path,
                 frames: List[int],
                 identity_choices: list[str] | None = None,
                 fps: float | None = None,
                 arena_boundary: Optional[ArenaBoundary] = None,
                 annotation_info: str = "",
                 hw_timestamp: int = 0,
                 hw_counter: int = 0):

        self.video_path = Path(video_path)
        self.frames = sorted(frames)
        self.identity_choices = identity_choices or self.IDENTITY_CHOICES
        self._provided_arena_boundary = arena_boundary
        self.annotation_info = annotation_info   # new
        self.hw_timestamp = hw_timestamp
        self.hw_counter = hw_counter

        self._cap: cv2.VideoCapture | None = None
        self._fps = fps if fps is not None else 30.0

        self.registration = AEONArenaRegistration(
            video_path=str(self.video_path),
            frames=self.frames,
            arena_boundary=arena_boundary,
        )

    # ── public API ────────────────────────────────────────────────────────────

    def run(self) -> AEONArenaRegistration:
        """Step through each frame and collect annotations."""
        if not self.frames:
            print('[!] No frames provided. Exiting.')
            return self.registration

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise IOError(f'Cannot open video: {self.video_path}')
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or self._fps or 30.0

        total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f'\n{"─"*60}')
        print(f'  AEON Arena Registration (Polygon mode, frame-based)')
        print(f'  Video : {self.video_path.name}')
        print(f'  Total frames: {total_frames}  FPS: {self._fps:.1f}')
        print(f'  Frames to annotate: {len(self.frames)}')
        if self.registration.arena_boundary is not None:
            print('  [i] Using provided arena boundary – skipping arena drawing')
        if self.annotation_info:
            print(f'  Info: {self.annotation_info}')
        print(f'{"─"*60}\n')

        arena_already_set = self.registration.arena_boundary is not None

        for i, frame_idx in enumerate(self.frames):
            if frame_idx < 0 or frame_idx >= total_frames:
                print(f'  [!] Frame {frame_idx} out of range — skipping')
                continue

            print(f'\n[{i+1}/{len(self.frames)}] Frame {frame_idx}')
            frame = self._seek_frame(frame_idx)
            if frame is None:
                print(f'  [!] Could not read frame {frame_idx} — skipping')
                continue

            if not arena_already_set:
                print('  → Draw ARENA BOUNDARY: drag to define the circle')
                cancelled = self._annotate_arena(frame, frame_idx)
                if cancelled:
                    break
                arena_already_set = True

            print('  → Draw OBJECTS: click polygon vertices, [ENTER] finalise, [a/d] navigate')
            cancelled = self._annotate_objects(frame, frame_idx)
            if cancelled:
                break

        self._cap.release()
        cv2.destroyAllWindows()
        return self.registration

    def _annotate_arena(self, frame: np.ndarray, frame_idx: int) -> bool:
        state = _DrawState()
        win = f'AEON - Arena boundary - {self.annotation_info}' if self.annotation_info else 'AEON - Arena boundary (drag circle)'
        # ... rest of method identical (uses `win` variable)

    def save(self, output_path: str | Path):
        self.registration.save(output_path)

    # ── internal helpers ─────────────────────────────────────────────────────

    def _seek_frame(self, frame_idx: int) -> np.ndarray | None:
        """Seek to the given frame index and return the image."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cap.read()
        return frame if ret else None

    def _get_timestamp(self, frame_idx: int) -> float:
        return frame_idx / self._fps

    # ── arena circle (unchanged except timestamp uses frame) ────────────────

    def _annotate_arena(self, frame: np.ndarray, frame_idx: int) -> bool:
        state = _DrawState()
        win = 'AEON - Arena boundary (drag circle, ENTER to confirm, q to quit)'

        help_lines = [
            'Drag to draw arena boundary circle',
            '[ENTER] confirm   [r] redo   [q] quit',
        ]

        _open_window(win, frame, _circle_callback, state)

        while True:
            display = _draw_annotations_on(frame, self.registration.arena_boundary,
                                            self.registration.objects, self._get_timestamp(frame_idx))
            display = _overlay_help(display, help_lines)

            if state.drawing or state.done:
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
                return True

            if key == 13 and state.done:  # ENTER
                cx = (state.start[0] + state.end[0]) // 2
                cy = (state.start[1] + state.end[1]) // 2
                r  = max(1, int(np.hypot(state.end[0] - state.start[0],
                                         state.end[1] - state.start[1]) / 2))
                self.registration.arena_boundary = ArenaBoundary(
                    cx=cx, cy=cy, radius=r,
                    frame_index=frame_idx, _frame=frame_idx,
                    hw_timestamp=self.hw_timestamp,
                    hw_counter=self.hw_counter,
                    timestamp_s=self._get_timestamp(frame_idx),
                )
                print(f'  [✓] Arena boundary saved: cx={cx}, cy={cy}, r={r} px')
                cv2.destroyWindow(win)
                return False

            if key == ord('r'):
                state.reset()

    # ── object polygons (with navigation, using frame indices) ─────────────

    def _annotate_objects(self, frame: np.ndarray, base_frame_idx: int) -> bool:
        state = _DrawState()
        win = f'AEON - Objects - {self.annotation_info}' if self.annotation_info else 'AEON - Objects (click vertices, ENTER finalise)'

        state.current_frame_idx = base_frame_idx
        state.base_frame_idx = base_frame_idx
        state.current_timestamp = self._get_timestamp(base_frame_idx)
        state.base_timestamp = state.current_timestamp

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

        _open_window(win, frame, _polygon_callback, state)

        while True:
            # Load frame at current navigation position
            current_frame = get_frame(state.current_frame_idx)
            if current_frame is None:
                print(f'  [!] Cannot read frame {state.current_frame_idx}, staying')
                continue

            # Build display
            display = _draw_annotations_on(
                current_frame,
                self.registration.arena_boundary,
                self.registration.objects + frame_objects,
                state.current_timestamp
            )
            display = _overlay_help(display, help_lines)

            # Show current frame/timestamp
            cv2.putText(
                display,
                f'Frame {state.current_frame_idx}  t={state.current_timestamp:.3f}s  (base: {base_frame_idx})',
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

            # --- Navigation ---
            step = 0
            if key == ord('a'):      step = -5
            elif key == ord('d'):    step = 5
            elif key == ord('A'):    step = -25
            elif key == ord('D'):    step = 25

            if step != 0:
                new_idx = state.current_frame_idx + step
                total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if 0 <= new_idx < total_frames:
                    state.current_frame_idx = new_idx
                    state.current_timestamp = self._get_timestamp(new_idx)
                    state.points.clear()
                    print(f'  [↕] Navigated to frame {new_idx} (t={state.current_timestamp:.3f}s)')
                else:
                    print(f'  [!] Cannot go beyond frame range (0 – {total_frames-1})')
                continue

            # --- Quit ---
            if key == ord('q'):
                self.registration.objects.extend(frame_objects)
                cv2.destroyWindow(win)
                return True

            # --- Skip ---
            if key == ord('s'):
                self.registration.objects.extend(frame_objects)
                print(f'  [–] Skipped (kept {len(frame_objects)} polygons from frame {state.current_frame_idx})')
                cv2.destroyWindow(win)
                return False

            # --- Delete last vertex ---
            if key == ord('d') and not (key == ord('D')):
                if state.points:
                    removed = state.points.pop()
                    print(f'  [d] Deleted vertex {removed}')
                else:
                    print('  [d] No vertices to delete')

            # --- Finalise polygon ---
            if key == 13:  # ENTER
                if len(state.points) < 3:
                    print('  [!] Need at least 3 vertices for a polygon. Add more points.')
                    continue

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
                    frame_index=state.current_frame_idx,
                    _frame=state.current_frame_idx,
                    hw_timestamp=self.hw_timestamp,
                    hw_counter=self.hw_counter,
                    timestamp_s=state.current_timestamp,
                    polygon=state.points.copy(),
                    video_path=str(self.video_path),
                )
                frame_objects.append(ann)
                print(f'  [✓] {label} ({identity}) saved at frame {state.current_frame_idx} '
                      f'(t={state.current_timestamp:.3f}s) with {len(state.points)} vertices')
                state.points.clear()

    # ── terminal prompts (unchanged) ────────────────────────────────────────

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
    p.add_argument('--frames',  nargs='+', required=True, help='Frame numbers to annotate')
    p.add_argument('--output',  default='aeon_arena_registration.json',
                   help='Output JSON path (default: aeon_arena_registration.json)')
    p.add_argument('--identities', nargs='+', default=['Shelter', 'Object'],
                   help='Object identity choices (default: Shelter Object)')
    return p.parse_args()


def main():
    args = _parse_args()
    reg = AEONArenaRegister(
        video_path=args.video,
        frames=[int(f) for f in args.frames],
        identity_choices=args.identities,
    )
    reg.run()
    reg.save(args.output)


if __name__ == '__main__':
    main()