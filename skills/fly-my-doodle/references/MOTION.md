# Motion: how to make a flight that is alive

Read this before you write the `act`, `break` and `camera` parts of a plan.

The usual result of a careful machine is timid animation: everything drifts by
the same small amount, eases in, eases out and politely fades. Nothing is
broken, and nobody wants to see it twice. The numbers below come from measuring
one real reel frame by frame: the late drafts that worked against the early
ones that felt dead or frantic.

## What was measured

"Speed" is how far the quickest tenth of the picture moves, in frame widths per
second.

| film | calm moments | middle | rushes | rush : calm |
|---|---|---|---|---|
| finished reel | 0.11 | 0.93 | 2.64 | 17 : 1 |
| its fifteenth draft | 0.17 | 1.09 | 2.90 | 17 : 1 |
| a flight that felt timid | 0.36 | 0.58 | 1.09 | 5 : 1 |
| slow forest of points, loved | 0.05 | 0.14 | 0.20 | 4 : 1 |

Two lessons. Alive does not mean fast: the good reel has *calmer* calm moments
than the timid flight. And slow does not mean timid: the forest works because
near things pass much faster than far ones. **Timid is the even middle.**

## The three things that make it alive

1. **Contrast.** A slow look, then a rush, then a slow look. Aim for a rush at
   least three times faster than the calm (five and more is better).
2. **Weight.** A thing that moves gets ready first, gathers speed, goes a little
   too far and settles. All moves in this skill do that by themselves; do not
   weaken them with tiny amounts and long times.
3. **Events.** Something happens at least every two seconds: a near pass, a
   turn, a jump, a fall. It has to be seen: at least a twentieth of the frame.

## Beat sheet for a loop of 6 to 7 seconds

| time | what happens | camera `pace` |
|---|---|---|
| 0.0 to 0.6 | the drawing, already moving; depth opens up | 0.8 |
| 0.6 to 2.0 | first dive, one or two near passes | 1.5 to 2.5 |
| 2.0 to 3.2 | calm: one character does one clear thing | 0.6 to 0.9 |
| 3.2 to 4.8 | turn, second rush, closer than the first | 1.5 to 2.5 |
| 4.8 to 5.8 | the way opens: `break` | 0.6 to 0.8 |
| 5.8 to end | through, straight along its axis, the drawing again | 1.3 |

Longer tours (diagrams, maps) repeat the middle part: rush between the stops,
calm at each stop, one action per stop.

## Vocabulary

One layer can have several of them, one after another. Times are in seconds of
the film; a negative `t` counts from the end of a loop. Sizes are in widths of
the frame at the depth of the thing.

| `do` | what it says | options (default) |
|---|---|---|
| `hop` | joy, greeting, "I am alive" | `height` 0.22, `seconds` 0.62, `tilt` 9, `by` [x, y] in drawing pixels |
| `pop` | "look at me": jumps off the sheet to the viewer | `by` 0.16 of its distance, `tilt` [-10, 12, 0], `seconds` 0.4, `bounce` 0.22 |
| `shake` | was hit, is nervous | `angle` 7, `rate` 7, `seconds` 0.8, `side` where it is fixed ("bottom") |
| `spin` | pride, a coin, a star | `axis` [0, 1, 0], `turns` 1, `seconds` 0.7 |
| `drop` | comes loose, hangs on a corner, falls | `side`, `hang` 0.45, `gravity` 3.2, `swing` 38 |
| `topple` | falls over like a tree and bounces | `side` left/right/back/front, `angle` 88, `seconds` 0.9, `bounce` 0.3 |
| `launch` | draws back and shoots away | `to` [x, y, z] in frame widths, `spin` [x, y, z] degrees, `seconds` 0.6 |
| `slide` | moves over in one push | `by` [x, y] in drawing pixels, `closer` 0, `seconds` 0.5 |

All the time instead of once: `turn` (degrees per second, stones and stars),
`sway` (`angle`, `shift`, `period`: boats, clouds, lamps), `dodge` (degrees: steps
aside when the camera comes close: grass, flowers, people).

The way into the next copy, `break`: `shatter` (stone, glass, a star), `fall`
(a lid, a coin, a sun), `swing` (a door, a window, a sign).

## Rules

- The camera never stops. The calm is slow, not still.
- One effect at a time. While something falls, nothing else jumps.
- Things leave by doing something: they fall, shoot away, break, or pass the
  camera. Never fade a thing out.
- Go into an opening along its axis: put the last two camera points in line.
- One smooth arc with a lean into the turn (`bank`), no zigzag.
- Give a character at least one second in view before its action ends, or
  nobody can read it.
- Do not do the same effect twice in a row. Several alike things (flowers,
  apples, waves) go one after another, 0.05 to 0.12 s apart: a wave, not a row
  of soldiers.
- Things act according to what they are. Apples drop, a cat hops, a star spins,
  a door swings. If the action could belong to any object, choose another one.
- Nothing appears out of nowhere: no particles, sparks, glows or confetti. All
  material is in the drawing.
- Above about 7 widths per second nobody sees anything. A near pass is quick
  because the thing is near, not because the camera races.

## Tempo

`"tempo"` in the plan says what the flight wants to be; `look.py` measures the
plan and `check.py` the finished film against it.

| tempo | rush, widths/s | rush : calm | at most without an event | for |
|---|---|---|---|---|
| `calm` | up to 1.2 | any, but near things 1.5 times faster than the rest | 3.5 s | watercolours, landscapes, lullabies |
| `lively` | 1.4 to 7 | 3 | 2 s | most drawings |
| `wild` | 2.4 to 11 | 4 | 2 s | jokes, comics, music |

If the check says "timid", do not simply shorten the film. Fly closer to
something (`depth` just before a thing, `over` next to its edge), spread the
`pace` values further apart, or let a thing act where nothing happens.
