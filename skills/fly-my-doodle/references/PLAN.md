# The plan: every key

A plan is one JSON file next to the drawing. All places are pixels of the
drawing, `[x, y]` from its top left corner. Depths are distances from the
viewer: the frame of the film is 1 wide at depth 1, so something at depth 2 is
twice as far away. The scripts place every layer so that the first frame is
the drawing exactly as it was; depth only shows when the camera moves.

## Top level

| key | default | meaning |
|---|---|---|
| `image` | | file name of the drawing, relative to the plan |
| `idea` | | the flight in one sentence, for people |
| `style` | `"flat"` | `"flat"`: even colours, shapes are found by colour. `"paper"`: pencil, paint, photo, shapes are cut out with a lasso and keep every pixel |
| `tempo` | `"lively"` | `"calm"`, `"lively"` or `"wild"`, see MOTION.md |
| `seconds` | | length of the film |
| `loop` | `true` | the end runs into the beginning; needs one layer with `break` |
| `frame.size` | | `[1080, 1920]`, `[1920, 1080]`, `[1080, 1080]`, `[1080, 1350]` |
| `frame.fps`, `frame.shutter` | 60, 0.6 | shutter is the share of a frame that is exposed: motion blur |
| `frame.centre`, `frame.width` | | which part of the drawing the first frame shows, in pixels of the drawing. A 4:5 sheet in a 9:16 film: a smaller `width` cuts the sides off, the full width shows it all, and what is missing above and below is filled with what lies next to it |
| `sky` | `[2, 2]` | flat style: a point of the background colour. The flat style knows up to 48 colours |
| `paper` | found | paper style: a point of the empty sheet, if the script finds the wrong colour |
| `shadow` | 0 flat, 0.3 paper | how dark the shadows are that layers cast on what is behind them |
| `relief_seconds` | 1.6 | how long it takes until the side walls have grown to their full depth |
| `backdrop_depth` | far away | depth of the bare sheet; 1.0 for maps and diagrams that lie on a table |
| `seed` | 4 | another number breaks things into other pieces |
| `layers` | | from the nearest to the farthest, because nearer layers take their pixels first |
| `camera` | | the flight |

## Layers

Every layer has a `name`, a `depth` and a way to find it.

| key | default | meaning |
|---|---|---|
| `type` | `"shape"` | `"shape"`: a separate thing. `"ridge"`: mountains, waves, hills, everything below a line. `"floor"`: ground that is drawn in perspective |
| `pick` | | flat: points inside the shape, one for every colour that belongs to it |
| `lasso` | | paper: a rough polygon around the thing. Flat: optional, keeps `pick` inside |
| `line` | | ridge and floor in the paper style: points along the upper border from left to right. A ridge goes on below and beside the sheet as its mirror image; if that shows as odd patches in the ground right in front of the camera, make it a `floor` with `"beyond": "plain"` |
| `all` | `false` | take every piece that fits, not only the picked or the largest one (stars, windows, rays) |
| `holes` | as `all` | keep the holes of a shape open (a ring, a frame, a fence) |
| `cut` | automatic | paper: `"wrap"` shrinks the lasso to the ink inside it, on paper or on an evenly coloured card; `"line"` follows the drawn line the lasso runs along; `"edge"` looks for the border of a painted thing; `"exact"` cuts along the lasso itself |
| `slack` | 0.007 to 0.03 | how far from the lasso or line the border may be, as a share of the sheet |
| `gap` | 0.006 | `"wrap"`: gaps in the line that are closed |
| `ink` | 12 | how different from the paper a pixel has to be to count as drawn; lower for faint pencil |
| `depth` | | a number, or `[near, far]` for a ridge: its peaks are spread between the two |
| `thickness` | 0.05 to 0.1 | how deep the solid is, as a share of its depth. Paper things 0.01 to 0.03, stones and houses 0.1 to 0.35 |
| `relief` | 0.02 to 0.03 | flat: how far details stand out from the shape they lie on |
| `side` | a darker tone | a point of the drawing with the colour for the side walls |
| `extend` | `true` | carry a shape on that is cut off by the edge of the sheet |
| `horizon` | | floor: height of the horizon in pixels, above the `line` |
| `beyond` | `"mirror"` | floor: how the ground goes on below the sheet, or `"plain"` for one colour |
| `shadow` | 1 | multiplies the shadow of this layer; 0 for suns and lights |
| `with` | | name of another shape that carries this one: a sail on a boat, a wave on a card. Its own moves are added |
| `turn` | | degrees per second around `[x, y, z]`, all the time |
| `sway` | | `{"angle": [x, y, z], "shift": [x, y, z], "period": 2.4, "phase": 0}` |
| `dodge` | | degrees it leans aside when the camera comes close |
| `act` | | list of moves, `{"do": "hop", "t": 1.2, ...}`, see MOTION.md |
| `travel` | | list of `{"t", "to", "depth"}`: a trip through these places |
| `meet` | | `{"t", "lead", "distance"}`: comes to the path, so that the camera flies through it at `t` |
| `follow` | | name of a layer with `travel` or `meet` whose trip this one shares |
| `break` | | the way into the next copy, one layer only |

### `break`

`{"t": 4.3, "style": "shatter", "opening": 0.9, "tunnel": 0.07}`

- `style`: `"shatter"` with `pieces` 24, `power` 0.9, `spin` 160, `gravity` 0.5;
  `"fall"` with `hang` 0.3 and `gravity` 3.2; `"swing"` with `hinge` (left,
  right, top, bottom), `angle` 118, `seconds` 0.5. A negative `angle` opens the
  door away from the camera: safer when the camera is already close.
- `opening`: a share of the whole shape (0.9 leaves a rim), or a point inside
  the part that opens (flat), or a lasso around that part (paper, with its own
  `cut`): the door of a house, not the house.
- `tunnel`: thickness of the rim the camera flies through.

Arrive at least 0.3 s after `t`, or the leaf is still in the way.

## Camera

`through` is a list of points the camera passes, in order. The film starts at
the drawing by itself; with a loop the last point lies behind the `break`
layer, and the script joins the end to the beginning.

| key | default | meaning |
|---|---|---|
| `over` | | the pixel the camera is in front of |
| `depth` | | how deep it has flown: just before a thing for a near pass, more than its depth to be behind it |
| `pace` | 1 | speed there, relative to the other points |
| `tilt` | 0 | degrees the camera leans over the sheet, for maps and diagrams. 0 looks straight down |
| `at` | | instead of `over` where there is a `tilt`: the pixel in the middle of the frame |

For the whole flight: `start_pace` 1, `look_ahead` 0.6 (seconds it looks ahead
along the path), `follow` 0.8 (how much it turns its head into the direction of
flight; 1 with `tilt`), `bank` 0.6 (lean in turns), `most_bank` 24 degrees,
`settle` 1.1 (seconds in which it straightens up around the seam).

**Low over a map:** `tilt` 60 to 72, depth 0.88 to 0.93 with the sheet at 1,
`follow` 1: the camera rides along the line like a train.
**Over a diagram with words:** `tilt` 24 to 34, depth 0.58 to 0.68, `follow`
0.12: the words stay upright. Name the stops with `at`.
**Straight down through a hole:** two points `over` the same pixel, the first
above the hole with `tilt` 0, the second behind it.
