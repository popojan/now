#!/usr/bin/env python3
"""
Clock Origin Detector - command line

Works out from a video of the Mondrian clock when the clock was started.
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone

from clock_inverse import PERIOD, get_all_cells_for_minute
from decoder import decode, split_signature
from metadata import format_timestamp, get_video_timestamp, parse_datetime
from video_analyzer import ClockNotFoundError, analyze_video, visualize

MINUTES_PER_YEAR = 365.2425 * 1440
# A clock said to run longer than this is far more likely a signed one read as P = 1
LONGEST_PLAUSIBLE_YEARS = 12000


def civil_from_days(days):
    """Days since 1970-01-01 -> (year, month, day), proleptic Gregorian, any year."""
    days += 719468  # to 0000-03-01, so that a leap day ends the year
    era, day_of_era = divmod(days, 146097)
    year_of_era = (day_of_era - day_of_era // 1460 + day_of_era // 36524 - day_of_era // 146096) // 365
    day_of_year = day_of_era - (365 * year_of_era + year_of_era // 4 - year_of_era // 100)
    shifted = (5 * day_of_year + 2) // 153
    month = shifted + 3 if shifted < 10 else shifted - 9
    year = year_of_era + era * 400 + (month <= 2)
    return year, month, day_of_year - (153 * shifted + 2) // 5 + 1


def format_minute(minutes):
    """Minutes since 1970 UTC -> ISO 8601, with year 0 = 1 BC and -0001 = 2 BC."""
    days, minute = divmod(minutes, 1440)
    year, month, day = civil_from_days(days)
    sign = "-" if year < 0 else ""
    return f"{sign}{abs(year):04d}-{month:02d}-{day:02d} {minute // 60:02d}:{minute % 60:02d}:00"


def minute_shown(video_timestamp, phase):
    """
    The minute (since 1970 UTC) that was on display at the first frame, given the
    clock second then, and by how many seconds the timestamp was off.
    Origins sit on whole minutes, so an error below 30 s is corrected.
    """
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    began = (video_timestamp - epoch).total_seconds() - phase
    minute = round(began / 60)
    return minute, minute * 60 - began


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Determine when the Mondrian clock was started from a video recording.")
    parser.add_argument("video_path", help="video of the clock, at least one full minute of clock time")
    parser.add_argument("--timestamp", "-t",
                        help='when the video starts, "YYYY-MM-DD HH:MM:SS", local time unless it '
                             'ends in Z or an offset such as +0200')
    parser.add_argument("--sig-period", "-P", type=int,
                        help="signature period P (otherwise measured, which takes about two minutes)")
    parser.add_argument("--sig-value", "-N", type=int,
                        help="signature value N (needs -P; only matters when P is very large)")
    parser.add_argument("--verbose", "-v", action="store_true", help="show detailed output")
    parser.add_argument("--visualize", action="store_true", help="write a debug video next to the input")
    args = parser.parse_args(argv)
    if args.sig_period is not None and not 0 < args.sig_period < PERIOD:
        parser.error("P must be between 1 and the clock period")
    if args.sig_value is not None and (args.sig_period is None or not 0 <= args.sig_value < args.sig_period):
        parser.error("N needs -P and must be between 0 and P - 1")
    return args


def fail(*lines):
    for line in lines:
        print(line, file=sys.stderr)
    return 1


def main(argv=None):
    args = parse_args(argv)

    if args.timestamp:
        video_timestamp, source = parse_datetime(args.timestamp), "command line"
        if video_timestamp is None:
            return fail(f"Error: Cannot parse timestamp: {args.timestamp}")
    else:
        video_timestamp, source = get_video_timestamp(args.video_path, verbose=args.verbose)
        if video_timestamp is None:
            return fail("Error: Could not determine when the video was taken.",
                        "Please provide it with --timestamp.")
    print(f"Video timestamp: {format_timestamp(video_timestamp)} (from {source})")
    if source == "filesystem":
        print("  WARNING: this is when the file was last written, not when recording began",
              file=sys.stderr)

    print("\nAnalyzing video...")
    try:
        analysis = analyze_video(args.video_path, verbose=args.verbose)
    except (ClockNotFoundError, ValueError) as e:
        return fail(f"\nError: {e}")
    if args.visualize:
        output_path = args.video_path.rsplit('.', 1)[0] + '_debug.mp4'
        visualize(args.video_path, analysis, output_path)
        print(f"Wrote {output_path}")

    result = decode(analysis.readings, P=args.sig_period, timeline=analysis.timeline)
    if result.status == 'no_clock':
        return fail("\nError: Found a grid, but its cells do not count seconds.",
                    "  Is it showing minutes or hours? Only the seconds view can be decoded.")
    if result.status == 'incomplete':
        lines = ["\nError: Not enough data to tell the minute; no origin given."]
        if result.missing:
            lines.append(f"  Seconds not read: {', '.join(map(str, result.missing))}")
        return fail(*lines, "  Record at least one full minute, better two, with the clock in clear view.")
    if result.status == 'signature_unknown':
        return fail("\nError: The clock carries a signature that this recording is too short to measure.",
                    "  Record two full minutes, or give the period with -P.")

    start, P = result.start_second, result.P
    elapsed, N = split_signature(result.k, P, args.sig_value)
    # Reported k belongs to the first second 0 in the video, unless it starts there
    reported_k = (result.k + (P if start > 0 else 0)) % PERIOD
    print(f"Found valid state! ({result.matched}/60 seconds matched)")
    print(f"  Video started at second: {start}")
    print(f"  Minute identifier (k): {reported_k}")
    if args.verbose:
        shown = get_all_cells_for_minute(result.k)
        print(f"  Margin over the next best answer: {result.margin:.1f} misread cells")
        print(f"  Cells at the start: {sorted(shown[start])}")

    if not result.P_known and elapsed > LONGEST_PLAUSIBLE_YEARS * MINUTES_PER_YEAR:
        return fail(f"\nError: Without a signature the clock would have run for "
                    f"{elapsed / MINUTES_PER_YEAR:,.0f} years, so it most likely carries one.",
                    "  One minute cannot tell. Record two full minutes, or give the period with -P",
                    "  (-P 1 if there is none).")

    minute, off = minute_shown(video_timestamp, result.timeline.phase)
    print(f"  Video timestamp corrected by {off * 1000:+.0f}ms")

    print(f"\n{'=' * 50}\nRESULT\n{'=' * 50}")
    print("\nElapsed time since clock started:")
    print(f"  {elapsed * 60 + start:,} seconds")
    print(f"  ({elapsed:,} minutes, {elapsed / 1440:,.1f} days, {elapsed / MINUTES_PER_YEAR:,.1f} years)")
    print("\nClock origin (UTC):")
    print(f"  {format_minute(minute - elapsed)}")
    print("\nSignature:")
    print(f"  P: {P}")
    print(f"  N: {N}")
    if not result.P_known:
        print("  (none assumed; it takes about two minutes of video to measure one)")
    wrap_years = PERIOD / P / MINUTES_PER_YEAR
    if args.sig_value is None and wrap_years < LONGEST_PLAUSIBLE_YEARS:
        print(f"\nNote: with this P the clock state wraps every {wrap_years:,.2f} years. The origin and N"
              "\n      hold only if it has run for less than that; otherwise give N with -N.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
