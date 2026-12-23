# For whoever builds in this film

First `saga/kit/BRIEF.md`: all of it holds, and above all its seven questions. Here is only what is different tonight.

**Read, in this order:** `saga/kit/BRIEF.md`; `saga/STYLE.md`; this film's `WORDS.md` (Ellie's; private); its `PAGE.md`, all of it once, your shots twice; its `clock.py`. Then only the code your message names. Reading is at most a quarter of an hour.

**The clock tonight (22 December, local time).** Blocks of ALL your shots by about **23:15**: crude but moving, right framing, right change of light. Then you go on by yourself, the weakest first, and block again after every real improvement. Notes from the director come while you work. **At 01:00 what is there gets rendered,** so at any moment what is in your folder must run. If you change something in a shot that is already good, keep the good one until the new one is better.

**The gate.** Ellie's desktop was once taken down by our jobs. Everything heavier than reading a file goes through `out/dock/slot`:

    out/dock/slot uv run python saga/kit/make.py saga/dock block K1 480 2          # crude and moving; 640 1 later, to measure flashing
    out/dock/slot uv run python saga/kit/make.py saga/dock strip K1                # what the shot says
    out/dock/slot uv run python saga/kit/make.py saga/dock run K1 ...              # how an event moves
    out/dock/slot uv run python saga/kit/make.py saga/dock still K1 2.4 1280       # one frame
    out/dock/slot .venv/bin/python my_own_test.py

It waits for a free place (six on the whole machine), then runs with 4 threads and 3 GB. **One job at a time each.** Never two in the background, never around the gate, never with more threads. No `pkill`, no `pgrep` loops; stop only what you started, by its pid. A shot at 1920 should cost less than 10 seconds a frame with 8 threads; tell me if one does not.

**Folders.** Yours is `saga/dock/<yours>/`, your shots are functions in its `film.py`. Shared parts go into `saga/dock/common/` under the name the page gives, with a docstring that says how to use them, and an empty file `NAME_READY` beside them as soon as others can use them, however crude; keep the interface after that. Test pictures: `out/dock/wip/<yours>/` only. Every `film.py` begins with `import crimson` and, for parts of the earlier films, `import old; old.use('alison/common', ...)` (read `common/old.py`: it says why). Copy from an old `film.py`, never import it. Change nothing in `saga/alison`, `saga/shift`, `saga/kit` or `saga/*.py`.

**Stand-ins.** If a shared part is not ready, use a crude stand-in of your own and swap it later. Do not wait.

**Clarity first.** The one complaint about the last film was that a scene could be followed only by somebody who knew the script. So: where are we, who is it, what do they do, why. Squint at 160 pixels. Big shapes. Her favourite pictures are always the same kind: *a coloured sky, a dark shape and one kept lamp.*

**Beauty second, and it matters.** This is an engraving. Lines follow the form; at least three steps on whatever is lit; blacks are large. If a shot is right and dull, change the camera, not the detail.

**No:** image generators, downloads, web, commits, pushes, changes to settings. The story goes nowhere outside this machine. No guessing in comments about what was found underground.

**Your last message:** at most 200 words: each shot, what works, what is weakest, seconds a frame at 1920, flashing on every frame (limit 25%), what others can import, what you did not check.
