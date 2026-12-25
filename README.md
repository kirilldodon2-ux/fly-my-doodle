# Fly My Doodle

**Give it one flat drawing, get a video in which the camera flies through it.** A skill for Claude Code, Codex, Cursor, Antigravity, Copilot, Gemini CLI and other AI agents.

![A camera dives into a pen drawing of a town at night, passes a street lamp, rises over the roofs and flies through the moon back into the same drawing. A black cat jumps on the roof.](media/ink.webp)

Your agent looks at the picture, decides what is near and what is far, and writes a short plan. The scripts cut the drawing into solid pieces, fly a camera between them and check the finished film. Every line and colour comes from your drawing. No generated images, no models to download, nothing leaves your computer.

Free for personal use, study and teaching. For business or client work, [write to me](mailto:hello@dodon.one).

## Install

```sh
npx skills add kirilldodon2-ux/fly-my-doodle
```

It asks which of your agents should get the skill. You also need Python 3.9 or newer with `numpy` and `opencv-python`, and [ffmpeg](https://ffmpeg.org). Then give your agent a picture and say:

> Fly through this drawing and make a vertical loop for Stories.

> Turn this photo of a whiteboard diagram into a camera tour. Stop at every box.

> Bring my child's picture to life. The door should open at the end.

<details>
<summary>Install without npx: Claude Code plugin, by hand, local models</summary>

**Claude Code plugin**

```
/plugin marketplace add kirilldodon2-ux/fly-my-doodle
/plugin install fly-my-doodle@fly-my-doodle
```

**By hand.** Copy the [skills/fly-my-doodle](skills/fly-my-doodle) folder into your project:

| Agent | Where |
| --- | --- |
| Claude Code | `.claude/skills/fly-my-doodle/` |
| Codex | `.agents/skills/fly-my-doodle/` |
| Cursor | `.agents/skills/fly-my-doodle/` or `.cursor/skills/fly-my-doodle/` |
| Antigravity, GitHub Copilot, Gemini CLI, OpenCode, Windsurf | `.agents/skills/fly-my-doodle/` |
| Other agents with skills | the folder named in their documentation |
| Local models and anything else | anywhere, then say "Read fly-my-doodle/SKILL.md and follow it" |

The agent has to be able to run Python and to look at images.

</details>

## What it can fly through

Every clip starts as the flat drawing itself. All but the watercolour fly back into it and go round without a seam.

<table>
<tr>
<td align="center" valign="top" width="50%"><img src="media/ink.webp" width="220" alt="The pen town: past the street lamp, over the roofs, through the moon."><br><b>Pen sketch</b><br>down the street, over the roofs, out through the moon</td>
<td align="center" valign="top" width="50%"><img src="media/watercolour.webp" width="400" alt="A slow rise over four painted ridges."><br><b>Watercolour</b><br>a slow rise over four ridges at first light</td>
</tr>
<tr>
<td align="center" valign="top" width="50%"><img src="media/crayon.webp" width="272" alt="A child's crayon house: the tree shakes, the camera goes in through the front door."><br><b>Child's picture</b><br>the tree shakes, apples drop, in through the front door</td>
<td align="center" valign="top" width="50%"><img src="media/poster.webp" width="191" alt="A flat poster of the sea: a boat leaps over the waves, the camera dives through the sun."><br><b>Flat poster</b><br>skim the waves, the boat leaps, dive through the sun</td>
</tr>
<tr>
<td align="center" valign="top" width="50%"><img src="media/mountains.webp" width="240" alt="Flight between crystal mountains, through a falling star that bursts into pieces."><br><b>Paint art: mountains</b><br>between the peaks, past the crystals, through a bursting star</td>
<td align="center" valign="top" width="50%"><img src="media/sign.webp" width="240" alt="A road sign with a crossed-out brain: the bar comes loose, the brain flies out, the sign opens like a door."><br><b>Paint art: road sign</b><br>the bar comes loose, the brain breaks out, the sign opens like a door</td>
</tr>
<tr>
<td align="center" valign="top" width="50%"><img src="media/diagram.webp" width="400" alt="A tour over a diagram of the water cycle, from card to card."><br><b>Photo of a diagram</b><br>straightened, then a tour from card to card, words stay readable</td>
<td align="center" valign="top" width="50%"><img src="media/map.webp" width="400" alt="A ride along the red line of a metro map, down through a station."><br><b>Line map</b><br>ride the red line like a train, drop through the station</td>
</tr>
</table>

9:16, 16:9, 1:1 or any other size, 60 frames per second, real motion blur, loops without a seam.

## Not another slow zoom

Pictures brought to life usually drift. Everything moves a little, nothing happens. This skill grew out of a real reel that took twenty drafts. We measured those drafts frame by frame and set the limits by the ones that worked. The result is a small vocabulary of moves with weight in them, [a page of rules](skills/fly-my-doodle/references/MOTION.md), and a check that sends a timid film back.

The film is checked as well: frozen, black or stray frames, jerks, the seam of the loop, and whether the first frame still is your drawing.

## Use it without an agent

```sh
cd skills/fly-my-doodle
python3 examples/drawings.py work ink                          # a practice drawing and its plan
python3 scripts/look.py work/ink.json work/sheet.png           # what will happen, and what is wrong
python3 scripts/render.py work/ink.json work/ink.mp4 --preview # quick look
python3 scripts/render.py work/ink.json work/ink.mp4           # full quality, some minutes
python3 scripts/check.py work/ink.json work/ink.mp4 work/check.png
```

The plan is a short JSON file. [Every key is explained here](skills/fly-my-doodle/references/PLAN.md).

## Good to know

- It does not invent what is not there. Behind a thing that moved away, neighbouring colours and lines go on.
- It is for drawings, paintings, maps and diagrams, not for photos of rooms or faces.
- Fly only through pictures you may use, and name the artist.

## Checks

```sh
python3 -m unittest discover tests
```

## License

Free for personal use, study, teaching and noncommercial organizations: [PolyForm Noncommercial 1.0.0](LICENSE). It covers the code, the documentation and the practice drawings. Commercial use, for a business or for clients, needs a license from me: [hello@dodon.one](mailto:hello@dodon.one).

The two Paint drawings, the crystal mountains and the road sign with a brain, belong to Kirill Dodon. They are here only to show the skill, and the license above does not cover them: [details](media/README.md).

Grown out of a 2026 reel by [Kirill Dodon](https://dodon.one/). Also from the same place: [Roast My Business](https://github.com/kirilldodon2-ux/roast-my-business), [Unwrap My Year](https://github.com/kirilldodon2-ux/unwrap-my-year), [Chalk It](https://github.com/kirilldodon2-ux/chalk-it).
