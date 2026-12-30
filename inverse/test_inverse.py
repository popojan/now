#!/usr/bin/env python3
"""Unit tests for the clock maths, the decoder and the dates. No video needed."""

import json
import os
import random
import unittest
from datetime import datetime, timedelta, timezone

from clock_inverse import (CELL_VALUES, MASKS_FOR_SECOND, ORDERING, PERIOD, cells_to_mask,
                           get_all_cells_for_minute, inverse_perm, mask_to_cells, perm)
from decoder import cells_to_reading, decode, mask_to_reading, split_signature
from main import format_minute, minute_shown
from metadata import parse_datetime


def record(k, start=0, seconds=61, P=1, fps=2, misread=(), covered=range(0)):
    """Readings of a clock showing minute k at the first frame."""
    rng = random.Random(1)
    wrong = {s: rng.choice(CELL_VALUES) for s in misread}
    readings = []
    for n in range(int(seconds * fps)):
        t = n / fps + 0.2
        minute, second = divmod(int(start + t), 60)
        cells = set(get_all_cells_for_minute(k + minute * P)[second])
        if int(t) in wrong:
            cells ^= {wrong[int(t)]}
        readings.append(cells_to_reading(None if int(t) in covered else cells))
    return readings


class TestClock(unittest.TestCase):
    def test_perm_roundtrip(self):
        for k in [0, 1, 12345, PERIOD // 2, PERIOD - 1]:
            self.assertEqual(inverse_perm(perm(k)), k)

    def test_cells_sum_to_second(self):
        for second, options in ORDERING.items():
            for cells in options:
                self.assertEqual(sum(cells) % 60, second)
                self.assertEqual(set(mask_to_cells(cells_to_mask(cells))), set(cells))

    def test_combinations_differ_in_three_cells(self):
        """What makes any single misread cell correctable."""
        for masks in MASKS_FOR_SECOND.values():
            for i, a in enumerate(masks):
                for b in masks[:i]:
                    self.assertGreaterEqual(bin(a ^ b).count('1'), 3)

    def test_matches_web_page(self):
        """vectors.json comes from the page itself: tools/make_vectors.js"""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vectors.json')
        with open(path) as f:
            vectors = json.load(f)
        for v in vectors:
            with self.subTest(query=v['query'], elapsed=v['elapsed']):
                P, N = int(v['P']), int(v['N'])
                k = (v['elapsed'] * P + N) % PERIOD
                self.assertEqual([cells_to_mask(c) for c in get_all_cells_for_minute(k)], v['masks'])
                result = decode([mask_to_reading(m) for m in v['masks'] for _ in range(2)], P=P)
                self.assertEqual((result.status, result.k), ('ok', k))
                self.assertEqual(split_signature(k, P, N), (v['elapsed'], N))


class TestDecoder(unittest.TestCase):
    KS = [1, 29457295, (1 << 29) + 1000, 36381401836815, PERIOD - 1]

    def check(self, k, P=1, **kwargs):
        result = decode(record(k, P=P, **kwargs), rate_hints=(1 / kwargs.get('fps', 2), 0.5, 1))
        self.assertEqual((result.status, result.k, result.P), ('ok', k, P))
        return result

    def test_one_minute(self):
        for k in self.KS:
            for start in (0, 1, 30, 59):
                with self.subTest(k=k, start=start):
                    self.assertEqual(self.check(k, start=start).start_second, start)

    def test_misread_cells(self):
        for k in self.KS:
            for misread in [(30,), (5, 12, 20, 33, 47), range(1, 60, 4)]:
                with self.subTest(k=k, misread=misread):
                    self.check(k, start=22, misread=misread)

    def test_frame_rates(self):
        for fps in (1, 3.7, 10, 30):
            with self.subTest(fps=fps):
                self.check(29457295, start=17, seconds=62, fps=fps)

    def test_sped_up_to_a_frame_per_second(self):
        for rate in (0.8, 1.0):
            for start in (0, 22, 47):
                with self.subTest(rate=rate, start=start):
                    self.check(29457295, start=start, seconds=62, fps=1 / rate)

    def test_frames_on_the_ticks_never_mislead(self):
        """At a frame per second, jitter repeats some seconds and skips others."""
        rng = random.Random(5)
        for _ in range(25):
            k = rng.randrange(PERIOD)
            readings = []
            for n in range(70):
                minute, second = divmod(int(30 + n + rng.uniform(-0.45, 0.45)), 60)
                readings.append(cells_to_reading(get_all_cells_for_minute(k + minute)[second]))
            result = decode(readings)
            if result.status == 'ok':
                self.assertEqual(result.k, k)

    def test_several_minutes(self):
        for start in (0, 10, 40):
            for P in (1, 7, 8191, 999999999989):
                with self.subTest(start=start, P=P):
                    self.assertTrue(self.check(29457295 * 5, start=start, seconds=130, P=P).P_known)

    def test_signature_with_misreads_and_cover(self):
        noisy = dict(start=10, P=8191, misread=(3, 40, 77, 101), covered=range(20, 25))
        self.check(29457295, seconds=190, **noisy)
        # In 130 s, seconds 30-34 are left with one reading: P stays open there
        self.assertEqual(decode(record(29457295, seconds=130, **noisy)).status, 'signature_unknown')

    def test_unseen_seconds_are_not_guessed(self):
        self.assertEqual(decode(record(29457295, seconds=45)).status, 'incomplete')
        result = decode(record(29457295, start=0, covered=range(20, 25)))
        self.assertEqual(result.status, 'incomplete')
        self.assertEqual(result.missing, [20, 21, 22, 23, 24])

    def test_single_minute_does_not_claim_P(self):
        self.assertFalse(decode(record(29457295, start=22)).P_known)

    def test_given_P(self):
        k = 29457295 * 8191 + 1983
        result = decode(record(k, start=22, P=8191), P=8191)
        self.assertEqual((result.status, result.k), ('ok', k))

    def test_noise_is_no_clock(self):
        rng = random.Random(2)
        noise = [mask_to_reading(rng.randrange(128)) for _ in range(130)]
        self.assertEqual(decode(noise).status, 'no_clock')

    def test_split_signature(self):
        self.assertEqual(split_signature(100 * 7 + 3, 7), (100, 3))
        P, N, minute = 999999999989, 12345, 29457295  # the product wraps
        self.assertEqual(split_signature((minute * P + N) % PERIOD, P, N), (minute, N))
        with self.assertRaises(ValueError):
            split_signature(13, 10, 2)


class TestDates(unittest.TestCase):
    def test_format_minute(self):
        epoch = datetime(1970, 1, 1)
        rng = random.Random(3)
        for _ in range(500):
            moment = datetime(1, 1, 1) + timedelta(minutes=rng.randrange(9998 * 525960))
            minutes = (moment - epoch) // timedelta(minutes=1)
            self.assertEqual(format_minute(minutes), moment.isoformat(' '))

    def test_before_year_one(self):
        year_1 = (datetime(1, 1, 1) - datetime(1970, 1, 1)).days * 1440
        self.assertEqual(format_minute(year_1 - 1), "0000-12-31 23:59:00")
        self.assertEqual(format_minute(year_1 - 366 * 1440), "0000-01-01 00:00:00")
        self.assertEqual(format_minute(year_1 - (366 + 365) * 1440), "-0001-01-01 00:00:00")
        self.assertEqual(format_minute(year_1 - 146097 * 1440 * 1000), "-399999-01-01 00:00:00")

    def test_minute_shown(self):
        minute = 29457295
        for phase in (0.2, 30.0, 59.7):
            for error in (-20, -0.4, 0, 3, 29):
                stamp = datetime.fromtimestamp(minute * 60 + phase + error, timezone.utc)
                found, off = minute_shown(stamp, phase)
                self.assertEqual(found, minute)
                self.assertAlmostEqual(off, -error, places=3)

    def test_timezones(self):
        noon = datetime(2026, 7, 1, 12, tzinfo=timezone.utc)
        for text in ["2026-07-01T12:00:00.000000Z", "2026-07-01T12:00:00Z", "2026-07-01T14:00:00+0200",
                     "2026:07:01 14:00:00+02:00", "2026-07-01 12:00:00Z"]:
            self.assertEqual(parse_datetime(text), noon, text)
        self.assertIsNotNone(parse_datetime("2026-07-01 12:00:00").tzinfo)
        self.assertIsNone(parse_datetime("yesterday"))


if __name__ == "__main__":
    unittest.main()
