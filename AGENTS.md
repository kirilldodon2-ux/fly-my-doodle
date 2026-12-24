# Fly My Doodle, notes for agents

**Using it:** read [skills/fly-my-doodle/SKILL.md](skills/fly-my-doodle/SKILL.md) and follow it. It is plain Markdown, so it works without skill or plugin support. Do not rewrite the scripts for one film: everything a film needs goes into its plan.

**Changing this repository:**

- `skills/fly-my-doodle/` is what people install. Keep it small, readable and self-contained: text files only, no links to files outside it, no network, no models to download.
- `media/` is only for this README. The drawings in it have their own terms, see [media/README.md](media/README.md).
- Python 3.9 or newer with numpy and OpenCV, and ffmpeg. No other dependencies and no build step.
- Run `python3 -m unittest discover tests` after every change, then render at least one example and look at it. Numbers do not see an ugly film.
- Never relax a limit in `look.py`, `check.py` or `rhythm.py` to let a film pass.
- The version lives in `SKILL.md`, `.claude-plugin/` and `.codex-plugin/`. Change all of them together.
