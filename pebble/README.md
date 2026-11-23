# Now for Pebble

The Now clock as a Pebble watchface for **Pebble Time 2** (emery) and **Pebble Round 2**
(gabbro), written in Alloy (JavaScript on Moddable XS). With the default face it computes the
same minutes as `wallpaper/now/now.html` and hraj.si/now, so `inverse/` can decode it. Other
faces follow `web/custom.html` (`bits=`, `mod=`).

- `k = (cycle * P + N) mod period`, with cycles counted from `origin` (UTC) plus `offset` years;
  on the default face a cycle is a minute and the period 2^30 * 3^16
- the `face` setting takes any complete set of cell weights, e.g. the preset
  1, 2, 4, 6, 9, 12, 20, 30, 36 (S = 120, 10 × 12). The phone tiles and colours it for the
  display (`src/pkjs/face.js`, copied from `custom.html`); the watch draws square units with
  black margins
- `speed`, 1 or 2 states per second (2 wakes the watch twice a second, so it costs battery), and
  `mod`, a divisor of S: states per cycle. By default a full face is one minute when S is a
  multiple of 60 × speed, otherwise one cycle of S states. On the 120 face: speed 1 lights 2s at
  second s; speed 2 uses every sum, half a second each; speed 1 with `mod=120` uses every sum
  in a 2-minute cycle
- flick the wrist to cycle seconds → minutes in the hour → hours (PebbleOS gives watchfaces
  no touch or buttons);
  the last two show local time (phone timezone, DST included), like the Wallpaper Engine version
- the minute panel is the elapsed share of the hour, in steps of 1 h / S (whole minutes on the
  default face, half minutes on the 120 face)
- the hour panel follows the watch's 12/24h setting: a 12-hour dial (lit area = elapsed share
  of 12 hours, in steps of 12 h / S; 10:00 lights 50/60) or a 24-hour dial (share of the day,
  18:00 lights 3/4). The `hours` setting can fix either (`12`, `day`), or `24` brings back
  hour 0–23 as a sum of weights. A change of the watch's setting shows from the next minute
- reading hints for newcomers, set separately: numbers (the cell weights) on lit cells (default),
  on all cells or off, and a faint unit grid that shows each weight as a count of squares. Add up
  the lit numbers: that's the second (on the 120 face, twice the second)
- `readout`, off by default as a spoiler: the time as HH:MM (the watch's 12/24h style) in a blocky
  3×5 pixel font at the grid's top left, black on light cells and white on dark ones, so it inverts
  where it crosses a lit cell. The seconds are the face itself
- `size`: the grid as large as the display allows (default), or its unit at 14/15 or 13/15 of
  that for a wider black border (on Time 2 the 120 face goes 15 → 14 → 13 px, the last as on
  Round 2), e.g. for the ticks
- `hands`, off by default: `edge` shows the hour (yellow), minute (white) and, with `seconds`,
  second (red) as marks in the black band outside the grid's frame, where the hands would point from the
  grid's centre (no diagonals cross the grid). The angle ignores the dial's shape (6° a minute), so
  on a rectangle the marks and ticks spread towards the corners. `ticks` puts them at the `hours`
  or also at the `minutes`. The colours (`hourcol`, `mincol`, `seccol`, `tickcol`) are among the 64
  the watch shows. The second mark redraws only the grid and the two places it moves between
- the `mono` setting draws every cell in one of two colours, lit and unlit, picked from the
  64 the watch shows (previewed as the panel renders them), plus the line colour (the margins
  outside the grid stay black). Lines in a cell colour merge those cells: same as unlit leaves only
  the lit shapes. Presets fill the three colours, which stay editable: red on white (like `mono=1`
  on the web, the default), white on Mondrian black, ink on paper, silhouette, blueprint
- `face`, `mod`, `origin`, `offset`, `P`, `N`, `hours`, `mono`, `lit`, `unlit`, `line`, `labels`, `grid`, `readout`,
  `size`, `hands`, `ticks`, `seconds` and the mark colours are set from the phone, see [Settings](#settings)

## Settings

Open the watchface's settings in the Pebble phone app. The form (`src/pkjs/index.js`) takes the
cell weights (a preset or your own, at most 12 cells summing to at most 420) and `mod`, and lists
the divisors of S and the primes P should avoid. It sends the tiled face, `mod`, `origin`
(ISO 8601), `offset` (years), `P` and `N` (as on hraj.si/now: N ≥ P is taken mod P), the hour
panel (`auto`, `12`, `day` or `24`), the hands and the colours (Mondrian, or mono with its lit and unlit colour) to the watch,
which keeps them across restarts. Each colour is a row with its swatch; tapping it opens the 64-colour grid under it. In the emulator, `pebble emu-app-config
--emulator emery` opens the same form in the browser.

## Build and run

```sh
pebble build
pebble install --emulator emery     # or gabbro
pebble emu-tap --emulator emery     # switch mode
pebble install --phone <ip>         # Developer Connection in the Pebble app
```

On the phone, tick Settings → Use LAN developer connection, then open Devices, pick the
watch and tap Dev Connection; only then does the app listen. Keep it in the foreground (iOS).
On Android, `pebble install --adb` does this over USB.

## Notes

- XS on Pebble ships without BigInt (`Error: dead strip`). The core uses its own signed big
  integers (base-10^7 limbs); dividing cycle * P + N by each digit's radix in turn gives the
  digits of k mod period directly. P is limited to ~9·10^14, `offset` is not.
- The XS heap is small (`src/c/mdbl.c`: 32 KB of slots, 24 KB of chunks): the face tables are
  typed arrays.
- pkjs is bundled by webpack 1 (acorn 3): ES6 at most, no `**`, `??` or object spread.
- The default XS heaps are too small (`memory full`); `src/c/mdbl.c` passes a
  `ModdableCreationRecord`. Its stack, slot and chunk must all be non-zero
  ([pebbleos#1621](https://github.com/coredevices/pebbleos/issues/1621)).
- Colours look paler than their values on the reflective panel: pure yellow comes out cream.
  That's the panel; `pebble screenshot` reproduces it with a measured colour table.
- After a crash the emulator can keep showing "Alloy: Fatal Error"; `pebble kill` and reinstall.

## Tests

```sh
test/run.sh
```

Compares the core with `wallpaper/now/now.html` (all modes, several time zones and DST
switches) and with `inverse/clock_inverse.py` on the default face, and with `web/custom.html`
on others (every mode and divisor `mod`); checks that the edge marks stay in the band on both
displays; checks that `src/pkjs/face.js` is still a verbatim
copy of `custom.html`'s tiling and colouring.
