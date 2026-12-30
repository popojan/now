# Towards a Live iPhone App

What of the analyzer carries over to an app with a live camera view, and what changes.

## Decoder: port as it is

`decoder.py` takes one reading per frame (7 signed confidences, 0 = unknown) and works with whatever has been seen so far, so a live app can call it again every second:

- `incomplete`: keep recording; `missing` lists the seconds still needed
- `signature_unknown`: k is open because P is; keep recording into the next minute
- `ok`: k is settled; `P_known` tells whether P was measured or assumed to be 1

There is no search over 60 starting seconds: the cells sum to the second. With camera timestamps the clock rate is known to be 1, so `fit_timeline` only has to find the phase; its input should then be the frame time instead of the frame number.

Numbers: k fits in `UInt64`. `minute * P + N` does not; use 128-bit arithmetic or reduce as you multiply.

`vectors.json` is generated from the web page and serves a Swift test as well as the Python one.

## How long it takes

40 of the 60 seconds carry data: 18 with two options, 16 with three, 6 with four, about 55.4 bits in all. The last of them is second 54, so a clock with P = 1 needs close to one minute. A signature needs each of the 40 seconds twice, about two minutes.

## Vision: rewrite

Keep the approach, not the code:

- Find rectangles with Vision (`VNDetectRectanglesRequest`), then check the grid lines inside, both ways up. The line test in `find_lines` works without a visible outline, for example on a dark page
- Follow the grid lines from frame to frame
- Compare each cell with its own two colours. They are known once every cell has changed, within about half a minute; until then store the colours and classify later
- Which colour is "empty" follows from time running forwards, so no calibration tap is needed
- 5 to 10 frames per second are plenty

## Interface

- Highlight the cells as read, on the camera picture
- Progress as the 40 data-carrying seconds filling up, with the missing ones marked
- Show the origin only once the decoder says `ok`
