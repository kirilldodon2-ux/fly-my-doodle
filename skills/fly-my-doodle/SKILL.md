---
name: fly-my-doodle
description: Turn one flat drawing into a finished video in which the camera flies through it in 3D. Use when someone has a drawing, sketch, painting, illustration, map, poster, child's picture, or a photo of a diagram and wants it animated, brought to life, turned into a reel, loop, parallax or fly-through, or explained as a camera tour. Works from the original pixels with Python, OpenCV and ffmpeg. No generated images, no neural models. Not for photographs of real scenes, talking faces, or making a new picture from text.
license: PolyForm-Noncommercial-1.0.0
compatibility: Works with any coding agent that can run Python 3.9 or newer and look at images. Needs numpy, opencv-python and ffmpeg.
metadata:
  author: Kirill Dodon
  version: "1.0.0"
---

# Fly My Doodle

One flat picture in, one finished video out. You look at the drawing, decide
what is near and what is far, write a short plan, and four scripts do the rest:
cut the drawing into solid pieces, fly a camera between them, and check the
film. Every colour and line in the film comes from the drawing itself.

You need `python3` with `numpy` and `opencv-python`, and `ffmpeg` on the path.
Check with `python3 -c "import cv2, numpy"` and `ffmpeg -version`. If something
is missing, ask the person before you install it, and use a virtual environment.

`S` below is the [scripts](scripts) folder of this skill. Work in a new folder
of your own next to a copy of the drawing, never change the original.

## 1. Look

```bash
python3 S/look.py drawing.png grid.png
```

Open `grid.png`: it is the drawing with coordinates, its colours and a
suggested style. Look at the drawing itself as well.

- Is it a **photo of a sheet, a page or a whiteboard**? Straighten it first:
  `python3 S/flatten.py photo.jpg sheet.png`. If it cannot find the corners,
  read them off a grid and pass `--corners`.
- **Style**: evenly filled colours without grain are `flat`. Visible strokes,
  paper, gaps, shading are `paper`. The suggestion is a hint, your eyes decide.
- Is there somebody else's name, logo or face on it? Ask whether the person may
  use it before you make a film of it.

## 2. Find the idea

Write one sentence before any numbers: who are we, where do we fly, what
happens, how do we get out. "Become a train, ride the red line, drop through
the last station." A flight without such a sentence turns into a slow zoom.

- **The hero** is the thing people will talk about. It does something that suits
  it: the cat hops, apples fall, the door opens.
- **The way out** is a shape that can open: a sun, a moon, a door, a sign, a
  station. The camera flies through it into the same drawing, so the film loops.
  If nothing can open, set `"loop": false`.
- **Near things** make depth. There should be something to pass closely in the
  first two seconds. If the drawing has nothing in front, fly close to a part of
  it.

Then read [references/MOTION.md](references/MOTION.md). It has the beat sheet,
the vocabulary of moves and the rules that keep a film from being timid.

## 3. Write the plan

Copy the example that is closest and change it. All keys are in
[references/PLAN.md](references/PLAN.md).

| example | drawing | shows |
|---|---|---|
| [poster](examples/poster.json) | flat shapes, 9:16 | ridges, a boat that leaps, a sun that falls out |
| [map](examples/map.json) | line map, 16:9 | low flight with `tilt`, dropping through a station |
| [ink](examples/ink.json) | pen sketch, 1:1 | lasso cuts, a street as a floor, a moon that opens |
| [crayon](examples/crayon.json) | child's picture, 4:5 | actions, a door |
| [watercolour](examples/watercolour.json) | landscape, 16:9 | calm tempo, no loop |
| [diagram](examples/diagram.json) | photo of a diagram, 16:9 | a tour from card to card with readable words |

The drawings for them are made by code, not by hand:
`python3 examples/drawings.py folder`.

Order of work: `frame`, then `layers` from the nearest to the farthest, then
the `camera`, then `act` and `break`. Six to fifteen layers are enough.
Depth: near things 0.5 to 1.5, the middle 1.5 to 3, the way out 3 to 5. Leave
air between layers, and let the camera pass *beside* things, not through them.

## 4. Look again, until there is nothing to fix

```bash
python3 S/look.py plan.json sheet.png
```

It lists what the camera meets and when, whether every action can be seen,
where the flight is timid or too hurried, and what is wrong (while something is
to fix, the script ends with exit code 1; that is not a crash). Open `sheet.png`
and check that every outline sits on the right thing. Then make a quick preview
and look at the frames, not only at the numbers:

```bash
python3 S/render.py plan.json preview.mp4 --preview
python3 S/render.py plan.json stills.png --at 0 0.8 1.6 2.4 3.2 4 4.8 5.6
```

Ask yourself, honestly: is it clear what is going on? Does a letter, a face or a
house look torn? Is there a boring second? Would you watch it twice? Change the
plan and repeat. Three to six rounds are normal.

## 5. Render and check the film

```bash
python3 S/render.py plan.json flight.mp4
python3 S/check.py plan.json flight.mp4 sheet.png
```

The full render takes some minutes, so run it in the background if you can.
`check.py` reads the finished file: frozen, black or stray frames, jerks, the
seam of the loop, the rhythm, and whether the first frame still is the drawing.
Open the sheet. If something has to be fixed, fix the plan and render again;
never hand over a film that failed, and never relax a check to pass it.

Give the person the video, the plan, and one sentence about the idea.

## When something looks wrong

| you see | do |
|---|---|
| a thing is cut out with a piece of its neighbour | tighten the `lasso`, or list the neighbour before it |
| a shape has a bite taken out of it | it is a line drawing cut with `"edge"`: try `"wrap"` or `"line"` |
| a thing that stood behind another has lost a wall or a corner | give the lasso its whole shape, also where it is hidden, with `"cut": "line"` |
| "the camera flies through it" | a door swings through the lens: let it open away from the camera (`"angle": -110`), or open it earlier and slower |
| ghosts of letters where something jumped away | include the letters in the jumping layer or leave more room in its lasso |
| things look like thin cardboard | more `thickness`; pass them from the side, not from the front |
| the camera passes nothing | a near layer is missing: depth 0.5 to 1 |
| "misses the doorway" | last two points `over` the middle of the opening, the last one deeper than the layer |
| "timid" or "nothing happens" | fly closer, spread the `pace` values, give an action to that second |
| "comes into sight" | the camera looks past the end of a ridge: fly higher or closer to the middle, or lower `follow` |
| "nobody sees it" | the message says where the thing is: move the action to a moment when the camera looks there, or let the path look at it |
| "too fast to see" | lower the `pace` there or keep more distance |

## Limits

It moves what is in the picture; it does not invent the back of a house or the
other half of a face. Where something was hidden, neighbouring colours and
lines go on. Do not use it to distort the face of a real person. Say that a
drawing was made by somebody else if it was, and only publish it with their
consent.
