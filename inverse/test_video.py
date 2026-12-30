#!/usr/bin/env python3
"""End-to-end tests on rendered videos: settings the real recordings do not cover."""

import contextlib
import io
import os
import re
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import cv2
import numpy as np

import main
from clock_inverse import get_all_cells_for_minute
from video_analyzer import CELL_LAYOUT

W, H = 360, 640
MINUTE = 29457295  # clock with origin 1970 UTC
ORIGIN = "1970-01-01 00:00:00"
COLOURS = {20: (0, 255, 255), 15: (0, 0, 255), 12: (255, 0, 0), 6: (255, 0, 0),
           4: (48, 48, 48), 2: (0, 255, 255), 1: (48, 48, 48)}


def draw(cells, page, red, unit=38, gap=6):
    """The web page: dark plate, cells with a gap between them."""
    image = np.zeros((H, W, 3), np.uint8)
    image[:] = page
    x0, y0 = (W - 6 * unit) // 2, (H - 10 * unit) // 2
    cv2.rectangle(image, (x0 - gap // 2, y0 - gap // 2),
                  (x0 + 6 * unit + gap // 2, y0 + 10 * unit + gap // 2), (30, 30, 30), -1)
    for cell, (col, row, cols, rows) in CELL_LAYOUT.items():
        colour = ((0, 0, 235) if red else COLOURS[cell]) if cell in cells else (255, 255, 255)
        cv2.rectangle(image, (x0 + col * unit + gap // 2 + 1, y0 + row * unit + gap // 2 + 1),
                      (x0 + (col + cols) * unit - gap // 2 - 1, y0 + (row + rows) * unit - gap // 2 - 1),
                      colour, -1)
    return image


def render(path, start=22, seconds=61, fps=2, playback=30, P=1, N=0, minute=MINUTE, page=(144, 144, 144),
           red=False, turn=0, scale=0.9, keystone=0, shake=0, gain=1.0, tint=(1, 1, 1), noise=4, blur=0,
           glare=False, covered=range(0)):
    rng = np.random.default_rng(1)
    noise_images = [rng.normal(0, noise, (H, W, 3)).astype(np.int16) for _ in range(5)]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), playback, (W, H))
    drift = np.zeros(2)
    for n in range(int(seconds * fps)):
        t = n / fps + 0.1
        ahead, second = divmod(int(start + t), 60)
        image = draw(get_all_cells_for_minute((minute + ahead) * P + N)[second], page, red)
        if glare:
            cv2.circle(image, (127, 220), 63, (250, 250, 250), -1)
        drift = 0.9 * drift + rng.normal(0, 1, 2) * shake
        M = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), turn + rng.normal() * shake / 8, scale), [0, 0, 1]])
        M[:2, 2] += drift
        if keystone:
            k = keystone
            M = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [W, 0], [W, H], [0, H]]),
                np.float32([[k * W, k * H / 2], [W, 0], [W, H], [k * W, H - k * H / 2]])) @ M
        image = cv2.warpPerspective(image, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        if int(t) in covered:
            image[165:535, 80:305] = (120, 150, 200)
        if blur:
            image = cv2.GaussianBlur(image, (blur, blur), 0)
        if gain != 1 or tint != (1, 1, 1):
            image = cv2.multiply(image, tuple(gain * v for v in tint) + (0,))
        writer.write(cv2.add(image, noise_images[n % len(noise_images)], dtype=cv2.CV_8U))
    writer.release()


def analyze(job):
    """Render and run the command line on it. Returns (exit code, output)."""
    args, options = job
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'clock.mp4')
        render(path, **options)
        stamp = datetime.fromtimestamp(MINUTE * 60 + options.get('start', 22) + 2, timezone.utc)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main.main([path, '-t', stamp.strftime('%Y-%m-%d %H:%M:%SZ'), *args])
    return code, out.getvalue()


SIGNED = dict(P=8191, N=1983)
YEARS_1000 = 1000 * 365 * 1440

# name: (expected origin or part of the error, expected P, arguments, rendering)
CASES = {
    'plain': (ORIGIN, 1, [], {}),
    'starts at second 0': (ORIGIN, 1, [], dict(start=0)),
    'tilted 15': (ORIGIN, 1, [], dict(turn=15)),
    'tilted 40': (ORIGIN, 1, [], dict(turn=40, scale=0.8)),
    'sideways': (ORIGIN, 1, [], dict(turn=90, scale=0.8)),
    'upside down': (ORIGIN, 1, [], dict(turn=180)),
    'from the side': (ORIGIN, 1, [], dict(keystone=0.2)),
    'far away': (ORIGIN, 1, [], dict(scale=0.4)),
    'dark page': (ORIGIN, 1, [], dict(page=(20, 20, 20))),
    'page like the plate': (ORIGIN, 1, [], dict(page=(30, 30, 30), turn=5)),
    'white page': (ORIGIN, 1, [], dict(page=(250, 250, 250))),
    'red monochrome': (ORIGIN, 1, [], dict(red=True)),
    'dim': (ORIGIN, 1, [], dict(gain=0.35)),
    'overexposed': (ORIGIN, 1, [], dict(gain=1.6)),
    'warm light': (ORIGIN, 1, [], dict(tint=(0.5, 0.8, 1))),
    'noisy': (ORIGIN, 1, [], dict(noise=25)),
    'blurred': (ORIGIN, 1, [], dict(blur=5)),
    'handheld': (ORIGIN, 1, [], dict(shake=2.5, turn=6)),
    'glare on one cell': (ORIGIN, 1, [], dict(glare=True)),
    'covered at first': (ORIGIN, 1, [], dict(seconds=70, covered=range(0, 3))),
    'real time': (ORIGIN, 1, [], dict(fps=10, playback=10)),
    'slow time-lapse': (ORIGIN, 1, [], dict(fps=1, seconds=130)),
    'a frame per second': (ORIGIN, 1, [], dict(fps=1)),
    'a frame per 1.4 seconds': ('Not enough data', None, [], dict(fps=0.7, seconds=130)),
    'second 0 empty': ("0970-08-31 00:00:00", 1, [], dict(minute=MINUTE + YEARS_1000)),
    'two minutes from 10': (ORIGIN, 1, [], dict(start=10, seconds=130)),
    'two minutes from 40': (ORIGIN, 1, [], dict(start=40, seconds=130)),
    'three minutes from 10': (ORIGIN, 1, [], dict(start=10, seconds=190)),
    'signed': (ORIGIN, 8191, [], dict(start=10, seconds=130, **SIGNED)),
    'signed, covered': (ORIGIN, 8191, [], dict(start=10, seconds=190, covered=range(20, 25), **SIGNED)),
    'signed, one minute, P given': (ORIGIN, 8191, ['-P', '8191'], SIGNED),
    'signed, one minute': ('most likely carries one', None, [], SIGNED),
    'too short': ('Not enough data', None, [], dict(seconds=45)),
    'covered': ('Not enough data', None, [], dict(covered=range(20, 25))),
}


class TestRenderedVideos(unittest.TestCase):
    def test_cases(self):
        jobs = [(args, options) for _, _, args, options in CASES.values()]
        with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
            for (name, (expected, P, _, _)), (code, output) in zip(CASES.items(), pool.map(analyze, jobs)):
                with self.subTest(name):
                    if P is None:
                        self.assertEqual(code, 1, output)
                        self.assertIn(expected, output)
                        self.assertNotIn('Clock origin', output)
                    else:
                        found = re.search(r'Clock origin \(UTC\):\n\s+(.+)', output)
                        self.assertEqual(found and found.group(1), expected, output)
                        self.assertEqual(int(re.search(r'\bP: (\d+)', output).group(1)), P)


if __name__ == "__main__":
    unittest.main()
