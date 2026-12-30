# Inverse Tool (Video Analyzer)

Python tool that analyzes a 60-second video recording of the web clock and determines when the clock was originally started.

## Installation

```bash
cd inverse
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py video.MOV
```

Record at least one full minute with the clock in clear view; two minutes if it may carry a signature (P, N). Time-lapse and real-time video both work.

Options:
- `--timestamp "YYYY-MM-DD HH:MM:SS"` - When the video starts, if the file does not say. Local time, unless it ends in `Z` or an offset such as `+0200`
- `-P`, `-N` - Signature period and value, if known
- `--verbose` - Show detailed output
- `--visualize` - Write a debug video with the tracked grid and the cells as read

The exit code is 1, and no origin is printed, when the recording does not settle the answer: seconds never seen, no clock found, or a signature too short to measure.

## Example Output

```
Video timestamp: 2026-01-03 11:55:00 (from ffprobe)

Analyzing video...
Found valid state! (60/60 seconds matched)
  Video started at second: 0
  Minute identifier (k): 29457295
  ...
Clock origin (UTC):
  1970-01-01 00:00:00

Signature:
  P: 1
  N: 0
  (none assumed; it takes about two minutes of video to measure one)
```

## How It Works

1. **Find the grid** (`video_analyzer.py`): by the dark lines between the cells, at any rotation, then follow it from frame to frame. Frames are streamed, so memory stays flat.
2. **Read the cells**: each cell is compared only with its own two colours over time. A cell that never changes, or shows a colour that is neither, is unknown.
3. **Place the frames in time** (`decoder.py`): cells shown at second S sum to S, which fixes the starting second and the clock time per frame.
4. **Correct errors**: two combinations for the same second differ in at least 3 cells, so one misread cell is always repaired.
5. **Solve for k and P**: an exact search digit by digit, carries included, over all minutes seen. It keeps the runner-up: if that is as good, the answer is reported as open.
6. **Origin** (`main.py`): video timestamp minus k minutes, or (k - N) / P with a signature.

One minute shows a single k, so it cannot tell a signature from a long-running clock. P = 1 is then assumed, unless the clock would be over 12,000 years old.

Only the seconds view can be decoded, not the minute and hour views.

## Tests

```bash
make test-unit      # maths, decoder, dates; vectors.json comes from the web page (make vectors)
make test-rendered  # rendered videos: tilt, glare, dark pages, real time, short clips
make test-video     # the recordings in ../test_videos
```

## Dependencies

Python 3, OpenCV, NumPy, ffprobe/exiftool
