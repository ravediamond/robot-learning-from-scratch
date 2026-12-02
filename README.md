# Robot Learning From Scratch

Part 1: 9 weeks, 1 hour a day, Monday to Friday. Goal: write PyTorch yourself, understand
every piece of a VLA + world-model stack, spot when generated code is wrong, and
pass the coding and research rounds of a top robotics startup.

Part 2 (weeks 10–14 and growing, `ROADMAP.md`): reinforcement learning, reward models and simulation,
the evaluation harness behind a real-robot flagship (`flagship/`), robot data engineering, deployment on
the robot's computer, and timed live PyTorch rounds (`drills/live`). Applying for a data / evaluation /
deployment research-engineer role: follow `RE_TRACK.md`.

No GPU needed. Everything runs on a Mac (CPU or MPS) in under 5 minutes.

## Start here

1. Read **[`CHEATSHEET.md`](CHEATSHEET.md)** (25 min): the ideas and bugs that come back most often across the labs, on four pages. Keep it open at the desk.
2. Do the setup below (once).
3. Open **[`weeks/w1-pytorch-basics/README.md`](weeks/w1-pytorch-basics/README.md)**. It is the full lesson for week 1 and tells you
   what to open, in which order, every day. You need nothing outside that folder.
4. Each following week works the same way: one folder, one `README.md` that holds everything for the week.
   The list of weeks, in order: [`weeks/README.md`](weeks/README.md).

Everything else in this repo (`knowledge/`, `reference/`, `reading/`, `drills/`, `flagship/`) is optional depth or a
separate short slot. Each week page says when to open them. You never have to go looking.

## Setup (once)

```bash
uv sync                      # installs torch, numpy, pytest, matplotlib, mujoco, onnx, onnxruntime
uv run pytest weeks/w1-pytorch-basics/d1-tensors-shapes   # should FAIL: you have work to do
```

## A day (1 hour)

The protocol follows the 2025–2026 evidence on learning with AI around (`LEARNING.md`, read it first):
attempt before help, AI as a complement never a substitute, spaced retrieval, AI-off checks.

| Min | Step | File | What you do |
|---|---|---|---|
| 0–5 | Retrieve | `scripts/review.py` | Spaced retrieval: answer due cards out loud before seeing the model answer. Mondays: 10-min delayed recall instead (`LEARNING.md` rule 3). |
| 5–10 | Cold attempt | `predict.md` | Write your guesses BEFORE reading the README. Wrong guesses help (pretesting effect). |
| 10–18 | Read | the week page, `weeks/<week>/README.md`, section of the day | The full lesson for the day: concepts from zero, examples, traps. (The day folder's own `README.md` is its one-page summary.) |
| 18–20 | Check | `predict_run.py` | `uv run python predict_run.py` and compare. Every miss = something you did not understand. Write one line on why. |
| 20–45 | Build | `wXdY_*.py` | Fill the `TODO`s. Run `uv run pytest <lab dir> -k "not review"` until green. AI off; debug alone 10 min before any hint. |
| 45–53 | Review | `review_*.py` | Code that looks right and is wrong. Find the bug, fix it, write a one-line explanation at the top of the file. `uv run pytest <lab dir> -k review` turns green when fixed. |
| 53–60 | Explain | `questions.md` | Answer out loud, as in an interview, then `python scripts/review.py add <lab dir>`. Record yourself once a week. |

Plus **15 min LeetCode drill** (`drills/`), on any day you can. **Friday AI-off gate:** one drill, timer, AI fully off, logged in `PROGRESS.md`.

Plus, **once a week, 20 min reading slot** (`reading/`): one real file (LeRobot, your harness), read only,
10-line note. That is the skill you need to check Claude Code's work on the Orin.

On 2-hour days: delete your solution and redo the lab from a blank file, no notes.
Then read the knowledge primer for the week (`knowledge/`): interview questions with short answers, optional for the labs.

## Rules

1. **No AI in exercise files.** No Copilot, no Claude Code autocomplete, no pasting.
   The repo's `CLAUDE.md` puts Claude in tutor mode: hints and questions only.
   If you are stuck for 10 minutes, ask for a hint, not code.
2. **Predict before you run.** Always. This is the fastest way to build intuition.
3. **Shapes in comments.** Every tensor line gets a `# (B, T, D)` comment.
4. **Solutions are on the `solutions` branch.** Look only after the tests are green,
   or after 20 minutes truly stuck. `git diff master solutions -- <file>` shows one file.
5. **Tick `PROGRESS.md`** at the end of each session. Honest marks only.
6. **AI is a complement, never a substitute.** Ask it why, never for the code. If you used it to
   generate or debug an exercise, mark ❌ and rebuild from blank within 48 hours.
7. **Green tests today are not learning.** The Monday delayed recall and the Friday AI-off gate are.

## Map

- `LEARNING.md`: how to learn with this repo, from the 2025–2026 research on AI and skill formation
- `CURRICULUM.md`: every week, day by day
- `RE_TRACK.md`: the order of work for a data / evaluation / deployment research-engineer application
- `ROADMAP.md`: Part 2 tracks and their status
- `flagship/`: protocol, pre-registration, run sheets and analysis for the 4-policy SO-101 comparison
- `scripts/review.py`: spaced retrieval over every `questions.md` you finish
- `weeks/`: the course. One folder per week; each has a `README.md` with the full lesson for the week and one sub-folder per day with the lab. Index: `weeks/README.md`
- `drills/`: LeetCode-style problems, robotics-flavored, with tests
- `knowledge/`: dense primers (VLM, VLA, JEPA, world models, diffusion, eval) with
  interview questions. This is the research-discussion round. Not needed to do the labs.
- `reference/`: your own book, paper drafts and register (snapshot from `road-to-robotics`).
  Labs and primers link into it. The book's live-coding list (`exercises/coding/README.md`)
  is what these labs make runnable, with tests.
- `reading/`: the weekly read-only slot (protocol, template, one real file per week)
- `scripts/sync_reference.sh`: refresh `reference/` from your road-to-robotics clone
- `PROGRESS.md`: your tracker

## Why these three skills

| Skill | Interview round it trains | Daily-life use |
|---|---|---|
| Build | "Implement X in 45 minutes" | Write the code instead of delegating it |
| Predict | "What happens if…", whiteboard reasoning | Know what a result should look like before it arrives |
| Review | "This training script is broken, fix it" | Catch Claude Code when it is wrong |
