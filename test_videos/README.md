# Test Videos for Clock Origin Detector

## Supported Format

These recordings are **iPhone time-lapse videos**.

Real-time video works too. The analyzer measures how much clock time passes per frame from the cells themselves (cells shown at second S always sum to S), so neither the frame rate nor the time-lapse ratio needs to be known.

## Clock Origin History

On 2026-01-03 at 11:51 CET, the web clock was changed from local time origin to UTC origin (commit 7edf77b). This affects the detected clock origin:

- **Before 11:51 CET**: Clock used local time origin (1970-01-01 00:00:00 CET = 1969-12-31 23:00:00 UTC)
- **After 11:51 CET**: Clock uses UTC origin (1970-01-01 00:00:00 UTC)

Videos recorded before this change will show the local time origin when analyzed.

## Video Files

### IMG_6703.MOV (Quality Video - Local Time Origin)
- **Characteristics**: High quality, static shot, clock fills most of frame
- **Recorded**: 2026-01-03 06:37:01 CET (before UTC change)
- **Clock Origin**: 1969-12-31 23:00:00 UTC (= 1970-01-01 00:00:00 CET, local time epoch)
- **Expected k**: 29,457,038 minutes
- **Expected Result**: 60/60 seconds matched
- **Notes**: Standard test case - axis-aligned clock, clean background

### IMG_6707.MOV (Local Time Origin)
- **Recorded**: 2026-01-03 10:41:31 CET (before UTC change)
- **Clock Origin**: 1969-12-31 23:00:00 UTC (local time epoch)
- **Expected k**: 29,457,282 minutes
- **Expected Result**: 60/60 seconds matched

### IMG_6709.MOV (Local Time Origin)
- **Recorded**: 2026-01-03 11:20:53 CET (before UTC change)
- **Clock Origin**: 1969-12-31 23:00:00 UTC (local time epoch)
- **Expected k**: 29,457,321 minutes
- **Expected Result**: 60/60 seconds matched

### IMG_6712.MOV (UTC Origin)
- **Recorded**: 2026-01-03 11:55:00 CET (just after UTC change)
- **Clock Origin**: 1970-01-01 00:00:00 UTC (Unix epoch)
- **Expected k**: 29,457,295 minutes
- **Expected Result**: 60/60 seconds matched

### IMG_6717.MOV (Y2K Clock - UTC Origin)
- **Recorded**: 2026-01-03 21:37:00 CET (after UTC change)
- **Clock Origin**: 2000-01-01 00:00:00 UTC (Y2K)
- **Expected k**: 13,679,798 minutes
- **Expected Result**: 60/60 seconds matched

### IMG_6719.MOV (Difficult Video - Y2K Clock)
- **Characteristics**: Filmed from distance, tilted clock, camera motion, cluttered background
- **Recorded**: 2026-01-03 22:26:27 CET (after UTC change)
- **Clock Origin**: 2000-01-01 00:00:00 UTC (Y2K)
- **Expected k**: 13,679,847 minutes
- **Expected Result**: 60/60 seconds matched
- **Notes**: Stress test - requires tracking the grid from frame to frame

### IMG_6743.MOV (Red Monochrome - UTC Origin)
- **Characteristics**: Monochrome red color scheme (filled=red, empty=white)
- **Recorded**: 2026-01-04 14:14:26 CET
- **Clock Origin**: 1970-01-01 00:00:00 UTC (Unix epoch)
- **Expected k**: 29,458,875 minutes
- **Expected Result**: 60/60 seconds matched
- **Notes**: Tests color-independent detection (simple approach works)

### IMG_6746.MOV (Year 0 Origin - Ancient Date)
- **Characteristics**: Tests ancient date handling (proleptic Gregorian calendar)
- **Recorded**: 2026-01-04 23:32:54 CET
- **Clock Origin**: 0000-01-01 00:00:00 UTC (Year 0 = 1 B.C. in ISO 8601)
- **Expected k**: 1,065,579,753 minutes
- **Expected Result**: 60/60 seconds matched
- **Notes**: Tests overflow handling for dates before year 1; origin uses ISO 8601 extended format

### IMG_6782.MOV (Multi-minute Signature Test)
- **Characteristics**: Multi-minute recording with signature encoding (P, N parameters)
- **Recorded**: Properly mounted (not handheld) for stable detection
- **Clock Origin**: 1970-01-01 00:00:00 UTC (Unix epoch)
- **Expected P**: 8191
- **Expected N**: 1983
- **Expected Result**: 60/60 seconds matched per minute, signature detected
- **Notes**: Tests multi-minute signature detection; requires 2+ minutes to detect P/N values

### IMG_6789.MOV (Monochrome Red with Signature)
- **Characteristics**: Monochrome red color scheme with signature encoding
- **Recorded**: 2026-01-11 14:16:42 CET
- **Clock Origin**: 1970-01-01 00:00:00 UTC (Unix epoch)
- **Expected k**: 36,381,401,836,815
- **Expected P**: 1234567
- **Expected N**: 196
- **Expected Result**: 60/60 seconds matched
- **Notes**: Tests time-flow based empty color detection for monochrome schemes where filled and empty cells have similar total area over time. The analyzer detects the correct "empty" color by checking which color assignment produces forward-flowing time (increasing cell sums).

### IMG_6791.MOV (Wallpaper Engine Recording)
- **Characteristics**: Screen recording from Wallpaper Engine with signature
- **Recorded**: 2026-01-11 19:22:39 CET
- **Clock Origin**: 1983-01-01 00:00:00 UTC
- **Expected k**: 248,953,580
- **Expected P**: 11
- **Expected N**: 7
- **Expected Result**: 60/60 seconds matched
- **Notes**: First test from Wallpaper Engine; validates the modernized wallpaper with signature support.

### IMG_7062.MOV (Standard Clock, March 2026)
- **Recorded**: 2026-03-17 20:50:21 CET
- **Clock Origin**: 1970-01-01 00:00:00 UTC (Unix epoch)
- **Expected k**: 29,562,951 minutes
- **Expected Result**: 60/60 seconds matched

## Running Tests

```bash
cd inverse
source venv/bin/activate

# Test individual video
python main.py ../test_videos/IMG_6703.MOV -v

# Run all video integration tests
./run_all_tests.sh
```

## Timestamp Correction

Origins sit on whole minutes, so the clock second read from the video corrects a timestamp that is off by less than 30 seconds:

```
Video timestamp corrected by +1420ms
```

## Validation Criteria

A run passes when k, the origin, P and N all match the values above.

Settings these recordings do not cover (rotation, dark pages, glare, real-time video, clips that are too short) are rendered and checked by `inverse/test_video.py`.
