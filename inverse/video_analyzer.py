"""
Read the clock's cells out of a video.

Grid, 6 columns x 10 rows, dark lines between the cells:

    ┌────────────────┬────────┐ 0
    │                │        │
    │       20       │   12   │
    │                │        │
    ├───────────┬────┤        │ 5
    │           │  1 ├────────┤ 6
    │    15     ├────┤    4   │
    │           │  2 │        │
    │           ├────┴────────┤ 8
    │           │      6      │
    └───────────┴─────────────┘ 10
    0           3    4        6

The clock is found by these lines rather than by its outline or colours, so page
background, colour scheme and orientation do not matter. Frames are streamed:
one pass over a few frames to find the clock, one over all to track and sample it.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from clock_inverse import CELL_VALUES
from decoder import fit_timeline

# cell -> (column, row, columns, rows)
CELL_LAYOUT = {
    20: (0, 0, 4, 5),
    12: (4, 0, 2, 6),
    15: (0, 5, 3, 5),
    1:  (3, 5, 1, 1),
    2:  (3, 6, 1, 2),
    4:  (4, 6, 2, 2),
    6:  (3, 8, 3, 2),
}

# Grid lines as (x0, y0, x1, y1) in grid units; the frame last
INNER_LINES = [(4, 0, 4, 5), (4, 5, 4, 8), (3, 5, 3, 10),
               (0, 5, 4, 5), (3, 6, 6, 6), (3, 8, 6, 8)]
OUTER_LINES = [(0, 0, 6, 0), (6, 0, 6, 10), (6, 10, 0, 10), (0, 10, 0, 0)]

UNIT = 40               # steps per grid unit when looking for lines
SEARCH = 14             # how far a line may have moved, in steps
GRID_CORNERS = np.float32([[0, 0], [6, 0], [6, 10], [0, 10]])

MAX_SIDE = 1920         # larger frames are scaled down
MAX_FRAMES = 1500       # longer clips are thinned out
MIN_GRID_SCORE = 0.45   # share of line samples found where they should be
MAX_TRACKS = 3


class ClockNotFoundError(Exception):
    """No clock grid in the video."""


@dataclass
class Analysis:
    readings: np.ndarray    # frames x 7, signed confidence per cell
    timeline: object        # decoder.Timeline or None
    seconds_per_frame: float  # nominal playback time between the sampled frames
    quads: list             # grid corners per sampled frame, in scaled pixels
    step: int               # every step-th frame of the file was sampled
    frame_count: int


# ---------------------------------------------------------------- frames

def scaled(frame):
    side = max(frame.shape[:2])
    if side <= MAX_SIDE:
        return frame
    f = MAX_SIDE / side
    return cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return cap


def video_info(path):
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return (fps if fps > 0 else 30.0), count


def frames_from(path, step=1):
    """Yield every step-th frame, scaled down, one at a time."""
    cap = open_video(path)
    try:
        n = 0
        while cap.grab():
            if n % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield scaled(frame)
            n += 1
    finally:
        cap.release()


# ---------------------------------------------------------------- grid lines

def _line_samples():
    """Points along the grid lines and their normals, in steps."""
    points, normals, inner = [], [], []
    for n, (x0, y0, x1, y1) in enumerate(INNER_LINES + OUTER_LINES):
        a, b = np.array([x0, y0], float), np.array([x1, y1], float)
        length = np.abs(b - a).sum()
        normal = np.array([0.0, 1.0]) if y0 == y1 else np.array([1.0, 0.0])
        # Stay clear of the junctions, where a line crosses the search
        for along in np.arange(0.3, length - 0.29, 0.2):
            points.append((a + (b - a) * along / length) * UNIT)
            normals.append(normal)
            inner.append(n < len(INNER_LINES))
    return np.array(points), np.array(normals), np.array(inner)


_POINTS, _NORMALS, _INNER = _line_samples()
_OFFSETS = np.arange(-SEARCH - 5, SEARCH + 6)
_PROBES = np.float32(_POINTS[:, None] + _NORMALS[:, None] * _OFFSETS[None, :, None])
_CORNERS = GRID_CORNERS * UNIT


def _cell_points():
    """An 8 x 8 lattice over the middle half of each cell, in steps."""
    spread = np.linspace(-0.25, 0.25, 8)
    return np.float32([[((col + cols * (0.5 + dx)) * UNIT, (row + rows * (0.5 + dy)) * UNIT)
                        for dx in spread for dy in spread]
                       for col, row, cols, rows in (CELL_LAYOUT[c] for c in CELL_VALUES)])


_CELL_POINTS = _cell_points()


def to_frame(quad):
    """Homography from steps to frame pixels."""
    return cv2.getPerspectiveTransform(_CORNERS, np.float32(quad))


def sample_at(image, quad, points):
    """Pixels of the frame under points (n x m x 2, in steps)."""
    where = cv2.perspectiveTransform(points, to_frame(quad))
    return cv2.remap(image, where, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_lines(value, quad):
    """
    Look across each expected grid line for a dark valley.
    Returns (offset from the expected place, found) per sample.
    """
    probe = sample_at(value, quad, _PROBES).astype(np.float32)
    core = probe[:, 5:-5]
    # Near the expected place wins a tie
    at = np.argmin(core + 0.4 * np.abs(_OFFSETS[5:-5]), axis=1) + 5
    row = np.arange(len(probe))
    low = probe[row, at]
    left = np.max([probe[row, at - d] for d in (3, 4, 5)], axis=0)
    right = np.max([probe[row, at + d] for d in (3, 4, 5)], axis=0)
    ordered = np.sort(probe[:, ::4], axis=None)
    contrast = max(12.0, 0.25 * (ordered[int(len(ordered) * 0.95)] - ordered[int(len(ordered) * 0.05)]))
    return _OFFSETS[at], np.minimum(left, right) - low > contrast


def grid_score(value, quad):
    """
    Share of grid line samples in place. The frame only helps: on a dark page it
    has no outer edge to see.
    """
    offset, found = find_lines(value, quad)
    good = found & (np.abs(offset) <= 3)
    inner = good[_INNER].mean()
    return float(max(inner * 0.9, 0.6 * inner + 0.4 * good[~_INNER].mean()))


def refine(value, quad, rounds=3):
    """Move the quad onto the grid lines. Returns (quad, score)."""
    best, best_score = np.float32(quad), grid_score(value, quad)
    current = best
    for _ in range(rounds):
        offset, found = find_lines(value, current)
        if found.sum() < 30:
            break
        seen = _POINTS[found] + _NORMALS[found] * offset[found, None]
        # Only the shift across a line is known; the point itself slides freely along it
        step, _ = cv2.findHomography(np.float32(_POINTS[found]), np.float32(seen), cv2.RANSAC, 2.5)
        if step is None:
            break
        corners = cv2.perspectiveTransform(_CORNERS[None], to_frame(current) @ step)[0]
        if not plausible(corners, value.shape):
            break
        current = np.float32(corners)
        score = grid_score(value, current)
        if score > best_score:
            best, best_score = current, score
        if np.abs(offset[found]).mean() < 0.7:
            break
    return best, best_score


def plausible(quad, shape):
    h, w = shape[:2]
    if not np.isfinite(quad).all() or not cv2.isContourConvex(np.float32(quad)):
        return False
    if np.min(quad) < -0.1 * max(h, w) or np.max(quad) > 1.1 * max(h, w):
        return False
    a, b, c, d = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    return min(a, b, c, d) > 30 and max(a, c) < 2 * min(a, c) and max(b, d) < 2 * min(b, d)


# ---------------------------------------------------------------- finding the clock

def _value(frame):
    """Brightest channel: every colour is bright in it, lines and black stay dark."""
    b, g, r = cv2.split(frame)
    return cv2.max(cv2.max(b, g), r)


def _quads(mask):
    """Four-sided hulls of the shapes in a mask."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if area < 0.004 * h * w or area > 0.98 * h * w:
            continue
        around = cv2.arcLength(hull, True)
        quad = None
        for eps in (0.02, 0.03, 0.05, 0.08):
            shape = cv2.approxPolyDP(hull, eps * around, True)
            if len(shape) == 4:
                quad = shape.reshape(4, 2).astype(np.float32)
                break
        if quad is None:
            quad = cv2.boxPoints(cv2.minAreaRect(hull))
        sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        a, b = sides[0] + sides[2], sides[1] + sides[3]
        if min(a, b) > 60 and 0.35 < min(a, b) / max(a, b) < 0.95:
            yield quad


def _masks(frame, spread=None):
    value = _value(frame)
    unit = max(3, int(max(value.shape) * 0.012)) | 1
    edges = cv2.Canny(cv2.GaussianBlur(value, (5, 5), 0), 30, 100)
    yield cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    level, _ = cv2.threshold(value, 0, 255, cv2.THRESH_OTSU)
    bright = [value > level, value > (level + value.max()) / 2]
    if spread is not None:
        # What changes between frames is the clock, whatever surrounds it
        level, _ = cv2.threshold(spread, 0, 255, cv2.THRESH_OTSU)
        bright.append(spread > level)
    for mask in bright:
        mask = mask.astype(np.uint8) * 255
        yield mask
        for size in (unit, 2 * unit + 1):  # bridge the grid lines between the cells
            yield cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))


def _turns(quad):
    """The quad read as an upright clock: both ways up, clockwise from top left."""
    area = cv2.contourArea(np.float32(quad), oriented=True)
    quad = quad if area > 0 else quad[::-1]
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    ratio = (sides[0] + sides[2]) / (sides[1] + sides[3])
    for turn in range(4):
        r = ratio if turn % 2 == 0 else 1 / ratio
        if r < 1.05:
            yield np.roll(quad, -turn, axis=0)


def find_grids(frame, spread=None, limit=4):
    """Clock grids in one frame, best first, as (score, quad)."""
    value = cv2.GaussianBlur(_value(frame), (3, 3), 0)
    tried, rough = [], []
    for mask in _masks(frame, spread):
        for quad in _quads(mask):
            size = np.sqrt(cv2.contourArea(quad))
            centre = quad.mean(0)
            if any(np.abs(centre - c).max() < 0.02 * size and abs(size - s) < 0.02 * size
                   for c, s in tried):
                continue
            tried.append((centre, size))
            rough += [(grid_score(value, q), n, q) for n, q in enumerate(_turns(quad))]
    rough.sort(key=lambda r: -r[0])
    grids = []
    for _, _, quad in rough[:30]:
        quad, score = refine(value, quad)
        if score < max(MIN_GRID_SCORE, 0.6 * max((g[0] for g in grids), default=0)):
            continue
        reach = 0.15 * np.sqrt(cv2.contourArea(quad))
        near = next((g for g in grids if np.abs(g[1] - quad).max() < reach), None)
        if near is None:
            grids.append((score, quad))
        elif score > near[0]:
            grids[[g is near for g in grids].index(True)] = (score, quad)
        if score > 0.95:
            break
    grids.sort(key=lambda g: -g[0])
    return [g for g in grids if g[0] >= 0.6 * grids[0][0]][:limit]


def locate(path, step, count, looks=8):
    """
    Grids in the first frame and in a few others over the clip.
    Returns {sampled frame number: [(score, quad), best first]}.
    """
    wanted = set(np.linspace(0, max(0, count - 1), looks).astype(int) // step)
    frames = {n: f for n, f in enumerate(frames_from(path, step)) if n in wanted}
    if not frames:
        raise ValueError("No frames in video")
    high = low = frames[0]
    for frame in frames.values():
        high, low = cv2.max(high, frame), cv2.min(low, frame)
    spread = _value(cv2.subtract(high, low))
    return {n: find_grids(frame, spread) for n, frame in frames.items()}


# ---------------------------------------------------------------- tracking and colours

def sample_cells(frame, quad):
    """Median colour of the middle of each cell."""
    patches = sample_at(frame, quad, _CELL_POINTS).astype(np.float32)
    return np.median(patches, axis=1)


class Track:
    """Follows one grid through the clip, from sampled frame number start on."""

    def __init__(self, quad, start=0):
        self.quad = quad
        self.usual = 0.0  # best score so far, slowly forgotten
        self.lost = 0
        self.quads = [quad] * start
        self.colours = [np.full((7, 3), np.nan, np.float32)] * start

    def add(self, frame, value):
        quad, score = refine(value, self.quad, rounds=2)
        if score >= max(MIN_GRID_SCORE, 0.75 * self.usual):
            self.quad, self.lost = quad, 0
        else:
            self.lost += 1
            # Look again at once, then every so often: something may be in the way
            if self.lost in (1, 3) or self.lost % 10 == 0:
                grids = find_grids(frame, limit=1)
                if grids and grids[0][0] > score:
                    (score, self.quad), self.lost = grids[0], 0
        self.usual = max(score, 0.98 * self.usual)
        self.quads.append(self.quad)
        self.colours.append(sample_cells(frame, self.quad))

    def near(self, quad):
        return np.abs(self.quad - quad).max() < 0.15 * np.sqrt(cv2.contourArea(quad))


def _two_colours(samples):
    """Split one cell's colours over time into two groups; returns the two centres."""
    centred = samples - np.median(samples, axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    along = centred @ axes[0]
    lo, hi = np.percentile(along, [10, 90])
    for _ in range(12):
        upper = along > (lo + hi) / 2
        if upper.all() or not upper.any():
            break
        lo, hi = np.median(along[~upper]), np.median(along[upper])
    upper = along > (lo + hi) / 2
    if upper.all() or not upper.any():
        middle = np.median(samples, axis=0)
        return middle, middle
    return np.median(samples[~upper], axis=0), np.median(samples[upper], axis=0)


def _ratio(dist):
    near = np.where(np.isfinite(dist), dist, 0)
    return (near[:, :, 0] - near[:, :, 1]) / np.maximum(near.sum(2), 1e-6)


def classify(colours):
    """
    Turn colours (frames x 7 x 3) into candidate readings.

    Each cell is judged only against its own two colours, so glare or tint on part
    of the clock stays local; a cell that never changes is unknown. Which of the two
    is "empty" is open (monochrome clocks), so yield each consistent choice.
    """
    seen = colours[~np.isnan(colours).any(axis=(1, 2))]
    centres = np.array([_two_colours(seen[:, c]) for c in range(7)])
    apart = np.linalg.norm(centres[:, 0] - centres[:, 1], axis=1)
    works = apart > max(12.0, 0.25 * np.median(apart))
    dist = np.linalg.norm(colours[:, :, None] - centres[None], axis=3)
    dist = np.nan_to_num(dist, nan=np.inf)
    # A colour that is neither of the two says nothing about the cell
    known = works[None] & (dist.min(2) < 0.45 * np.maximum(apart, 1)[None])
    lean = np.where(known, _ratio(dist), 0)

    done = set()
    for paper in centres[works].reshape(-1, 3):
        to_paper = np.linalg.norm(centres - paper, axis=2)
        empty = np.argmin(to_paper, axis=1)
        if tuple(empty[works]) in done:
            continue
        done.add(tuple(empty[works]))
        yield lean * np.where(empty == 0, 1, -1)


def analyze_video(path, verbose=False):
    """Find the clock and read its cells in every sampled frame. Returns Analysis."""
    fps, count = video_info(path)
    step = max(1, count // MAX_FRAMES)
    grids = locate(path, step, count)
    if verbose:
        print(f"{count} frames at {fps:.2f} fps, every {step}. used")
        for n, found in grids.items():
            print(f"  frame {n * step}: grid scores {[round(score, 2) for score, _ in found]}")
    first = next((found for found in grids.values() if found), None)
    if first is None:
        raise ClockNotFoundError("Could not find the clock in the video")

    # Something may cover the clock at first: then wait where it shows up later
    tracks = [Track(quad) for _, quad in first[:MAX_TRACKS]]
    for n, frame in enumerate(frames_from(path, step)):
        value = cv2.GaussianBlur(_value(frame), (3, 3), 0)
        for track in tracks:
            track.add(frame, value)
        for score, quad in grids.get(n, [])[:1]:
            if len(tracks) < 2 * MAX_TRACKS and not any(t.near(quad) for t in tracks):
                tracks.append(Track(quad, n + 1))

    # Real-time playback, or a time-lapse of 2, 1, 0.5 or 0.25 frames per second
    hints = [step / fps, step * 0.5, step * 1.0, step * 2.0, step * 4.0]
    best = None
    for wide in (False, True):
        for track in tracks:
            for readings in classify(np.array(track.colours)):
                timeline = fit_timeline(readings, hints, wide=wide)
                if timeline is None:
                    continue
                # Fewer known cells fit anything more easily, so weigh by what is known
                fit = timeline.hit_rate * np.abs(readings).mean()
                if best is None or fit > best[0]:
                    best = fit, readings, timeline, track
        if best and best[2].hit_rate >= 0.6:
            break
    if best is None:
        raise ClockNotFoundError("Found a grid, but its cells never change")

    _, readings, timeline, track = best
    if verbose:
        print(f"Timeline: starts at {timeline.phase:.2f} s, {timeline.rate:.4f} s per frame, "
              f"{timeline.hit_rate:.0%} of frames fit")
    return Analysis(readings, timeline, step / fps, track.quads, step, count)


def visualize(path, analysis, output_path):
    """Write a copy of the video with the tracked grid and the cells read as filled."""
    writer = None
    for n, frame in enumerate(frames_from(path, analysis.step)):
        if n >= len(analysis.quads):
            break
        H = to_frame(analysis.quads[n])
        cv2.polylines(frame, [analysis.quads[n].astype(np.int32)], True, (0, 255, 0), 2)
        for value, cell in zip(analysis.readings[n], CELL_VALUES):
            col, row, cols, rows = CELL_LAYOUT[cell]
            centre = cv2.perspectiveTransform(
                np.float32([[[(col + cols / 2) * UNIT, (row + rows / 2) * UNIT]]]), H)[0, 0]
            mark = f"{cell}{'+' if value > 0 else '-' if value < 0 else '?'}"
            for colour, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(frame, mark, tuple(int(v) for v in centre - (12, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, width)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     1 / analysis.seconds_per_frame, (w, h))
        writer.write(frame)
    if writer is not None:
        writer.release()
